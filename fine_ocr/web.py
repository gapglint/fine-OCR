"""Cross-platform Starlette + Uvicorn Drag & Drop Web Server for fine_ocr."""

from __future__ import annotations

import io
import json
import os
import shutil
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, HTMLResponse, JSONResponse, Response
from starlette.routing import Route

from .auditor import AuditItem, _make_diff_heatmap, write_audit_report
from .cli import _detect_table_columns
from .exporter import export_results
from .font_backend import HAS_WIN32, enumerate_system_fonts
from .font_detector import build_auto_decoder_for_grid
from .glyph_bank import GlyphBank, MultiFontBank
from .grid_detector import detect_tables
from .line_decoder import MultiFontDecoder, refine_with_document_glyphs
from .pdf_loader import PDFImageLoader

STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
DATA_DIR = os.path.abspath("data")


def _parse_page_spec(spec: str, total_pages: int, main_pages: Optional[List[int]] = None) -> List[int]:
    spec = (spec or "all").strip().lower()
    if not spec or spec == "all":
        return list(range(1, total_pages + 1))
    if spec == "main" and main_pages is not None:
        return list(main_pages)
    pages: List[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a_s, b_s = part.split("-", 1)
            a, b = max(1, int(a_s.strip())), min(total_pages, int(b_s.strip()))
            pages.extend(range(a, b + 1))
        else:
            p = int(part)
            if 1 <= p <= total_pages:
                pages.append(p)
    seen = set()
    return [p for p in pages if not (p in seen or seen.add(p))]


@dataclass
class WebTableData:
    page: int
    table_idx: int
    mode: str
    detected_font: str
    columns: List[str]
    rows: List[List[str]]
    verified: List[List[bool]]
    worst_char_ncc: List[List[float]]
    worst_char_mae: List[List[float]]
    reasons: List[List[List[str]]]
    elapsed_ms: float
    page_rgb: Optional[np.ndarray] = None
    cell_bboxes: Optional[List[List[Tuple[int, int, int, int]]]] = None
    obs_canvases: Dict[Tuple[int, int], np.ndarray] = field(default_factory=dict)
    recon_canvases: Dict[Tuple[int, int], np.ndarray] = field(default_factory=dict)
    grid: Any = None  # kept for the self-calibration re-check pass

    def audit_count(self) -> int:
        return sum(1 for r, vr in zip(self.rows, self.verified) for t, ok in zip(r, vr) if t and not ok)

    def nonempty_count(self) -> int:
        return sum(1 for r in self.rows for t in r if t)

    def to_summary_dict(self, global_idx: int) -> Dict[str, Any]:
        return {
            "idx": global_idx,
            "page": self.page,
            "table_idx": self.table_idx,
            "mode": self.mode,
            "detected_font": self.detected_font,
            "columns": self.columns,
            "num_rows": len(self.rows),
            "num_cols": len(self.columns),
            "nonempty": self.nonempty_count(),
            "audit_count": self.audit_count(),
            "elapsed_ms": round(self.elapsed_ms, 1),
            "has_image": self.page_rgb is not None,
            "cell_bboxes": self.cell_bboxes,
            "rows": self.rows,
            "verified": self.verified,
            "worst_char_ncc": [[round(x, 4) for x in r] for r in self.worst_char_ncc],
            "worst_char_mae": [[round(x, 4) for x in r] for r in self.worst_char_mae],
            "reasons": self.reasons,
        }

    def to_export_dict(self) -> Dict[str, Any]:
        return {
            "page": self.page,
            "table_idx": self.table_idx,
            "mode": self.mode,
            "detected_font": self.detected_font,
            "columns": self.columns,
            "num_rows": len(self.rows),
            "num_cols": len(self.columns),
            "elapsed_ms": round(self.elapsed_ms, 2),
            "rows": self.rows,
            "verified": self.verified,
            "worst_char_ncc": [[round(x, 4) for x in r] for r in self.worst_char_ncc],
            "worst_char_mae": [[round(x, 4) for x in r] for r in self.worst_char_mae],
        }


@dataclass
class ExtractionJob:
    job_id: str
    filename: str
    temp_dir: str
    file_path: str
    page_spec: str
    mode: str
    bank_path: Optional[str]
    status: str = "running"  # 'running', 'done', 'cancelled', 'error'
    message: str = "작업 시작 중..."
    done_pages: int = 0
    total_pages: int = 0
    error: str = ""
    tables: List[WebTableData] = field(default_factory=list)
    cancel_event: threading.Event = field(default_factory=threading.Event)
    created_at: float = field(default_factory=time.time)
    decoder: Any = None  # final decoder, for on-demand diff of verified cells


JOBS: Dict[str, ExtractionJob] = {}
JOBS_LOCK = threading.Lock()


def _cleanup_old_jobs(max_jobs: int = 12) -> None:
    with JOBS_LOCK:
        if len(JOBS) <= max_jobs:
            return
        oldest = sorted(JOBS.values(), key=lambda j: j.created_at)[:-max_jobs]
        for j in oldest:
            JOBS.pop(j.job_id, None)
            shutil.rmtree(j.temp_dir, ignore_errors=True)


def _list_available_banks() -> List[str]:
    if not os.path.isdir(DATA_DIR):
        return []
    return sorted(f for f in os.listdir(DATA_DIR) if f.endswith(".npz"))


def _recheck_with_document_glyphs(job: ExtractionJob, dec: MultiFontDecoder, line_log: list) -> None:
    """Pass 2: re-decode tables that still have review cells using glyphs learned from this document.

    Only cells that failed verification are replaced; cells already verified on pass 1 are kept."""
    pending = [t for t in job.tables if t.grid is not None and t.audit_count() > 0]
    if not pending:
        return
    job.message = "문서 글자 학습 후 검수 셀 재확인 중..."
    dec2 = refine_with_document_glyphs(dec, line_log)
    if dec2 is None:
        return
    job.decoder = dec2
    for i, tbl in enumerate(pending, 1):
        if job.cancel_event.is_set():
            return
        job.message = f"검수 셀 재확인 중... ({i}/{len(pending)})"
        todo = {
            (ri, ci)
            for ri, vrow in enumerate(tbl.verified)
            for ci, ok in enumerate(vrow)
            if not ok
        }
        rows, details = dec2.decode_table(tbl.grid, keep_audit_canvases=True, only_cells=todo)
        for ri, drow in enumerate(details):
            for ci, d in enumerate(drow):
                if d is None:
                    continue
                tbl.rows[ri][ci] = rows[ri][ci]
                tbl.verified[ri][ci] = d.verified
                tbl.worst_char_ncc[ri][ci] = d.worst_char_ncc
                tbl.worst_char_mae[ri][ci] = d.worst_char_mae
                tbl.reasons[ri][ci] = list(d.audit_reasons)
                tbl.obs_canvases.pop((ri, ci), None)
                tbl.recon_canvases.pop((ri, ci), None)
                if d.obs_canvas_rgb is not None:
                    tbl.obs_canvases[(ri, ci)] = d.obs_canvas_rgb
                if d.recon_canvas_rgb is not None:
                    tbl.recon_canvases[(ri, ci)] = d.recon_canvas_rgb


def _run_job_thread(job: ExtractionJob) -> None:
    try:
        primary_bank: Optional[GlyphBank] = None
        if job.mode == "bank" and job.bank_path and os.path.exists(job.bank_path):
            primary_bank = MultiFontBank.load(job.bank_path).primary
            job.message = f"캘리브레이션 뱅크 로드됨: {primary_bank.profile_name}"

        cached_decoder: Optional[MultiFontDecoder] = None
        cached_prof_name = ""
        # auto mode only: lines seen on pass 1, used to learn this document's glyph pixels
        line_log: Optional[list] = [] if primary_bank is None else None

        with PDFImageLoader(job.file_path) as loader:
            main_pages = loader.list_main_table_pages() if job.page_spec.lower() == "main" else None
            page_nums = _parse_page_spec(job.page_spec, loader.num_pages, main_pages)
            job.total_pages = len(page_nums)
            if not page_nums:
                job.status = "error"
                job.error = "지정한 페이지 범위에 유효한 페이지가 없습니다."
                return

            for step_i, pnum in enumerate(page_nums, 1):
                if job.cancel_event.is_set():
                    job.status = "cancelled"
                    job.message = f"사용자에 의해 중지됨 ({step_i - 1}/{job.total_pages})"
                    return

                job.message = f"페이지 {pnum} 테이블 분석 중... ({step_i}/{job.total_pages})"
                t0 = time.perf_counter()
                content = loader.get_page_content(pnum)

                if content.mode == "vector_tables":
                    for tidx, vt in enumerate(content.vector_tables):
                        elapsed = (time.perf_counter() - t0) * 1000.0
                        cols = vt.rows[0] if len(vt.rows) > 1 else [f"Col_{i+1}" for i in range(len(vt.rows[0]))]
                        body = vt.rows[1:] if len(vt.rows) > 1 else vt.rows
                        job.tables.append(
                            WebTableData(
                                page=pnum,
                                table_idx=tidx,
                                mode="vector",
                                detected_font="PDF_VECTOR_TEXT",
                                columns=cols,
                                rows=body,
                                verified=[[True] * len(r) for r in body],
                                worst_char_ncc=[[1.0] * len(r) for r in body],
                                worst_char_mae=[[0.0] * len(r) for r in body],
                                reasons=[[[] for _ in r] for r in body],
                                elapsed_ms=elapsed,
                            )
                        )
                    job.done_pages = step_i
                    continue

                if content.mode != "raster" or content.image is None:
                    job.done_pages = step_i
                    continue

                try:
                    grids = detect_tables(content.image.rgb)
                except ValueError:
                    job.done_pages = step_i
                    continue

                for tidx, grid in enumerate(grids):
                    if job.cancel_event.is_set():
                        job.status = "cancelled"
                        job.message = "사용자에 의해 중지됨"
                        return
                    t_tbl0 = time.perf_counter()
                    if cached_decoder is None:
                        job.message = f"페이지 {pnum} 표 {tidx+1} 폰트·한글 자동 탐지 중..."
                        cached_decoder, prof = build_auto_decoder_for_grid(grid, primary_bank=primary_bank)
                        cached_prof_name = (
                            f"{prof.font_face} {'Bold' if prof.weight >= 600 else 'Regular'} "
                            f"({abs(prof.font_height)}px){' +KR' if prof.has_hangul else ''}"
                        )

                    col_headers = _detect_table_columns(grid, cached_decoder, content.image.rgb)
                    rows, details = cached_decoder.decode_table(grid, keep_audit_canvases=True, line_log=line_log)
                    elapsed = (time.perf_counter() - t_tbl0) * 1000.0

                    obs_map: Dict[Tuple[int, int], np.ndarray] = {}
                    rec_map: Dict[Tuple[int, int], np.ndarray] = {}
                    for ri, drow in enumerate(details):
                        for ci, d in enumerate(drow):
                            if d.obs_canvas_rgb is not None:
                                obs_map[(ri, ci)] = d.obs_canvas_rgb
                            if d.recon_canvas_rgb is not None:
                                rec_map[(ri, ci)] = d.recon_canvas_rgb

                    bboxes = [[(c.x0, c.y0, c.x1, c.y1) for c in r] for r in grid.rows]
                    job.tables.append(
                        WebTableData(
                            page=pnum,
                            table_idx=tidx,
                            mode="raster_font_rgb",
                            detected_font=cached_prof_name,
                            columns=col_headers,
                            rows=rows,
                            verified=[[d.verified for d in dr] for dr in details],
                            worst_char_ncc=[[d.worst_char_ncc for d in dr] for dr in details],
                            worst_char_mae=[[d.worst_char_mae for d in dr] for dr in details],
                            reasons=[[list(d.audit_reasons) for d in dr] for dr in details],
                            elapsed_ms=elapsed,
                            page_rgb=content.image.rgb,
                            cell_bboxes=bboxes,
                            obs_canvases=obs_map,
                            recon_canvases=rec_map,
                            grid=grid,
                        )
                    )

                job.done_pages = step_i

        job.decoder = cached_decoder
        if line_log and cached_decoder is not None:
            _recheck_with_document_glyphs(job, cached_decoder, line_log)

        total_ne = sum(t.nonempty_count() for t in job.tables)
        total_aud = sum(t.audit_count() for t in job.tables)
        ver_pct = 100.0 * (total_ne - total_aud) / max(1, total_ne)
        job.status = "done"
        job.message = f"완료 — {len(job.tables)}개 표, {total_ne}셀 (VERIFIED {ver_pct:.2f}%, 검수 필요 {total_aud}셀)"
    except Exception as e:
        job.status = "error"
        job.error = str(e)
        job.message = f"오류 발생: {e}"


# ------------------------------------------------------------------ Routes
async def homepage(request: Request) -> Response:
    index_path = os.path.join(STATIC_DIR, "index.html")
    return FileResponse(index_path, media_type="text/html; charset=utf-8")


async def api_info(request: Request) -> JSONResponse:
    fonts = enumerate_system_fonts()
    return JSONResponse(
        {
            "backend": "Windows GDI ClearType RGB" if HAS_WIN32 else "Linux FreeType RGB (Cross-Platform)",
            "installed_fonts_count": len(fonts),
            "banks": _list_available_banks(),
            "default_bank": "glyph_bank_v2.npz" if os.path.exists(os.path.join(DATA_DIR, "glyph_bank_v2.npz")) else "",
        }
    )


async def api_extract(request: Request) -> JSONResponse:
    form = await request.form()
    upload = form.get("file")
    if upload is None or not hasattr(upload, "filename"):
        return JSONResponse({"error": "파일이 업로드되지 않았습니다."}, status_code=400)

    filename = os.path.basename(upload.filename or "upload.pdf")
    page_spec = str(form.get("pages", "all")).strip() or "all"
    mode = str(form.get("mode", "auto")).strip() or "auto"
    bank_name = str(form.get("bank_name", "")).strip()

    bank_path = None
    if mode == "bank" and bank_name:
        cand = os.path.join(DATA_DIR, os.path.basename(bank_name))
        if os.path.exists(cand):
            bank_path = cand

    temp_dir = tempfile.mkdtemp(prefix="fine_ocr_web_")
    file_path = os.path.join(temp_dir, filename)
    content_bytes = await upload.read()
    with open(file_path, "wb") as f:
        f.write(content_bytes)

    job_id = uuid.uuid4().hex[:12]
    job = ExtractionJob(
        job_id=job_id,
        filename=filename,
        temp_dir=temp_dir,
        file_path=file_path,
        page_spec=page_spec,
        mode=mode,
        bank_path=bank_path,
    )
    with JOBS_LOCK:
        JOBS[job_id] = job
    _cleanup_old_jobs()

    threading.Thread(target=_run_job_thread, args=(job,), daemon=True).start()
    return JSONResponse({"job_id": job_id, "filename": filename})


async def api_job_status(request: Request) -> JSONResponse:
    job_id = request.path_params["job_id"]
    job = JOBS.get(job_id)
    if job is None:
        return JSONResponse({"error": "Job not found"}, status_code=404)
    total_ne = sum(t.nonempty_count() for t in job.tables)
    total_aud = sum(t.audit_count() for t in job.tables)
    return JSONResponse(
        {
            "job_id": job.job_id,
            "filename": job.filename,
            "status": job.status,
            "message": job.message,
            "error": job.error,
            "done_pages": job.done_pages,
            "total_pages": job.total_pages,
            "total_nonempty": total_ne,
            "total_audit": total_aud,
            "tables": [t.to_summary_dict(i) for i, t in enumerate(job.tables)],
        }
    )


async def api_job_cancel(request: Request) -> JSONResponse:
    job_id = request.path_params["job_id"]
    job = JOBS.get(job_id)
    if job is None:
        return JSONResponse({"error": "Job not found"}, status_code=404)
    job.cancel_event.set()
    return JSONResponse({"ok": True})


async def api_page_image(request: Request) -> Response:
    job_id = request.path_params["job_id"]
    tidx = int(request.path_params["tidx"])
    job = JOBS.get(job_id)
    if job is None or not (0 <= tidx < len(job.tables)):
        return Response(status_code=404)
    tbl = job.tables[tidx]
    if tbl.page_rgb is None:
        return Response(status_code=404)

    im = Image.fromarray(tbl.page_rgb).copy()
    draw = ImageDraw.Draw(im)

    show_grid = request.query_params.get("grid", "1") == "1"
    if show_grid and tbl.cell_bboxes is not None:
        for ri, brow in enumerate(tbl.cell_bboxes):
            for ci, (x0, y0, x1, y1) in enumerate(brow):
                if ri < len(tbl.verified) and ci < len(tbl.verified[ri]):
                    if tbl.rows[ri][ci] and not tbl.verified[ri][ci]:
                        draw.rectangle([x0 + 1, y0 + 1, x1 - 1, y1 - 1], outline=(234, 88, 12), width=2)

    hl = request.query_params.get("highlight", "")
    if hl and "," in hl and tbl.cell_bboxes is not None:
        try:
            r_s, c_s = hl.split(",", 1)
            ri, ci = int(r_s), int(c_s)
            if 0 <= ri < len(tbl.cell_bboxes) and 0 <= ci < len(tbl.cell_bboxes[ri]):
                x0, y0, x1, y1 = tbl.cell_bboxes[ri][ci]
                draw.rectangle([x0, y0, x1, y1], outline=(220, 38, 38), width=4)
        except Exception:
            pass

    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return Response(buf.getvalue(), media_type="image/png")


async def api_cell_zoom(request: Request) -> Response:
    job_id = request.path_params["job_id"]
    tidx = int(request.path_params["tidx"])
    ri = int(request.path_params["row"])
    ci = int(request.path_params["col"])
    kind = request.query_params.get("kind", "orig")

    job = JOBS.get(job_id)
    if job is None or not (0 <= tidx < len(job.tables)):
        return Response(status_code=404)
    tbl = job.tables[tidx]

    if kind == "diff":
        obs = tbl.obs_canvases.get((ri, ci))
        rec = tbl.recon_canvases.get((ri, ci))
        if (obs is None or rec is None) and job.decoder is not None and tbl.grid is not None:
            # verified cells keep no canvases (memory): redo the comparison for this one cell on request
            try:
                cell = tbl.grid.rows[ri][ci]
            except IndexError:
                return Response(status_code=404)
            line_res = [job.decoder.decode_line_rgb(st.ink_rgb, keep_canvases=True)[0] for st in cell.lines]
            line_res = [r for r in line_res if r.obs_canvas_rgb is not None]
            if line_res:
                worst = min(line_res, key=lambda r: r.worst_char_ncc - r.worst_char_mae)
                obs, rec = worst.obs_canvas_rgb, worst.recon_canvas_rgb
        if obs is None or rec is None:
            return Response(status_code=404)
        arr = _make_diff_heatmap(obs, rec)
        im = Image.fromarray(arr)
        im = im.resize((im.width * 3, im.height * 3), Image.NEAREST)
    else:
        if tbl.page_rgb is None or tbl.cell_bboxes is None:
            return Response(status_code=404)
        if not (0 <= ri < len(tbl.cell_bboxes) and 0 <= ci < len(tbl.cell_bboxes[ri])):
            return Response(status_code=404)
        x0, y0, x1, y1 = tbl.cell_bboxes[ri][ci]
        crop = tbl.page_rgb[y0:y1, x0:x1]
        # tight crop to the text (cell background = median colour) so the glyphs, not the padding, fill the view
        if crop.shape[0] > 8 and crop.shape[1] > 8:
            inner = crop[3:-3, 3:-3]  # skip the table's own border lines
            bg = np.median(inner.reshape(-1, 3), axis=0)
            ink = np.abs(inner.astype(np.int16) - bg).sum(axis=2) > 60
            ys, xs = np.where(ink)
            if len(xs):
                crop = inner[max(0, ys.min() - 4) : ys.max() + 5, max(0, xs.min() - 4) : xs.max() + 5]
        im = Image.fromarray(np.ascontiguousarray(crop))
        # fixed integer 3x nearest-neighbour: the UI shows it 1:1 on device pixels, no resampling anywhere
        im = im.resize((im.width * 3, im.height * 3), Image.NEAREST)

    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return Response(buf.getvalue(), media_type="image/png")


async def api_edit_cell(request: Request) -> JSONResponse:
    job_id = request.path_params["job_id"]
    job = JOBS.get(job_id)
    if job is None:
        return JSONResponse({"error": "Job not found"}, status_code=404)
    body = await request.json()
    tidx = int(body["table_idx"])
    ri = int(body["row"])
    ci = int(body["col"])
    text = str(body["text"])
    if not (0 <= tidx < len(job.tables)):
        return JSONResponse({"error": "Invalid table index"}, status_code=400)
    tbl = job.tables[tidx]
    if not (0 <= ri < len(tbl.rows) and 0 <= ci < len(tbl.rows[ri])):
        return JSONResponse({"error": "Invalid cell index"}, status_code=400)
    tbl.rows[ri][ci] = text
    tbl.verified[ri][ci] = True
    tbl.reasons[ri][ci] = []
    return JSONResponse({"ok": True, "audit_count": tbl.audit_count()})


async def api_export(request: Request) -> Response:
    job_id = request.path_params["job_id"]
    fmt = request.path_params["fmt"].lower()
    job = JOBS.get(job_id)
    if job is None or not job.tables:
        return JSONResponse({"error": "내보낼 테이블이 없습니다."}, status_code=404)

    out_dir = os.path.join(job.temp_dir, "exports")
    base = os.path.splitext(job.filename)[0]
    prefix = f"{base}_tables"

    if fmt == "audit_html":
        items: List[AuditItem] = []
        total_ne = 0
        for tbl in job.tables:
            for ri in range(len(tbl.rows)):
                for ci in range(len(tbl.rows[ri])):
                    txt = tbl.rows[ri][ci]
                    if txt:
                        total_ne += 1
                        if not tbl.verified[ri][ci]:
                            orig_crop = None
                            if tbl.page_rgb is not None and tbl.cell_bboxes is not None and ri < len(tbl.cell_bboxes) and ci < len(tbl.cell_bboxes[ri]):
                                x0, y0, x1, y1 = tbl.cell_bboxes[ri][ci]
                                orig_crop = tbl.page_rgb[y0:y1, x0:x1]
                            items.append(
                                AuditItem(
                                    page=tbl.page,
                                    table_idx=tbl.table_idx,
                                    row=ri + 1,
                                    col=ci + 1,
                                    decoded_text=txt,
                                    font_profile=tbl.detected_font,
                                    worst_char_ncc=tbl.worst_char_ncc[ri][ci],
                                    worst_char_mae=tbl.worst_char_mae[ri][ci],
                                    max_unexplained_ink=0.0,
                                    reasons=tbl.reasons[ri][ci],
                                    orig_cell_rgb=orig_crop,
                                    obs_canvas_rgb=tbl.obs_canvases.get((ri, ci)),
                                    recon_canvas_rgb=tbl.recon_canvases.get((ri, ci)),
                                )
                            )
        ap = write_audit_report(items, total_ne, out_dir, prefix=f"{prefix}_audit")
        return FileResponse(ap["html"], media_type="text/html; charset=utf-8")

    payload = [t.to_export_dict() for t in job.tables]
    paths = export_results(payload, out_dir, prefix=prefix)
    if fmt not in paths:
        return JSONResponse({"error": f"지원하지 않는 포맷: {fmt}"}, status_code=400)

    media_map = {
        "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        "csv": "text/csv; charset=utf-8",
        "md": "text/markdown; charset=utf-8",
        "json": "application/json; charset=utf-8",
    }
    return FileResponse(
        paths[fmt],
        media_type=media_map.get(fmt, "application/octet-stream"),
        filename=os.path.basename(paths[fmt]),
    )


app = Starlette(
    routes=[
        Route("/", homepage),
        Route("/api/info", api_info),
        Route("/api/extract", api_extract, methods=["POST"]),
        Route("/api/jobs/{job_id}", api_job_status),
        Route("/api/jobs/{job_id}/cancel", api_job_cancel, methods=["POST"]),
        Route("/api/jobs/{job_id}/page_image/{tidx:int}", api_page_image),
        Route("/api/jobs/{job_id}/cell_zoom/{tidx:int}/{row:int}/{col:int}", api_cell_zoom),
        Route("/api/jobs/{job_id}/cell", api_edit_cell, methods=["PATCH"]),
        Route("/api/jobs/{job_id}/export/{fmt}", api_export),
    ]
)


def main() -> None:
    import uvicorn

    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "7860"))
    print(f"fine_ocr Web UI running at http://localhost:{port} (binding {host}:{port})")
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()
