"""Cross-platform Starlette + Uvicorn Drag & Drop Web Server for fine_ocr."""

from __future__ import annotations

import io
import json
import os
import shutil
import tempfile
import threading
import time
import traceback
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
from .exporter import _write_docx, export_results
from .font_backend import HAS_WIN32, enumerate_system_fonts, render_line_exact
from .font_detector import (_measure_font_height_for_target, build_auto_decoder_for_grid, estimate_font_heights_and_script,
                            screen_font_absent)
from .glyph_bank import GlyphBank, MultiFontBank
from .grid_detector import CellBox, TableGrid, TextLineStrip, detect_tables, split_cell_lines
from . import browser_check
from .line_decoder import DecodeResult, LineDecoder, MultiFontDecoder, _merge_line_results, refine_with_document_glyphs
from .page_text import SHAPE_NCC as SHAPE_NCC_TEXT, raster_blocks
from .structure import region_lines, table_regions
from .pdf_loader import PDFImageLoader, list_pdf_fonts, unmapped_text_reason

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
    decoder: Any = None  # font decoder used for this table (re-check, on-demand diff)
    font_fit: float = 1.0  # share of cells whose glyph shapes matched the chosen font
    layout: Any = None  # original structure: {"rows", "cols", "cells": [{r, c, rs, cs, text, verified, header}]}
    pos: tuple = (0.0, 0.0, 1.0, 0.0)  # (x0, top, x1, bottom) as page shares: where the Word rebuild puts it
    redrawn: set = field(default_factory=set)  # (row, col) cells a browser re-draw reproduced
    lossy: int = 0  # the page image is JPEG: the browser re-draw's luma tolerance for its quality (0: lossless)
    no_screen_font: bool = False  # fingerprint gate: no font draws these glyph boxes (a picture scaled into a document)

    def audit_count(self) -> int:
        # every unverified cell, also ones with no text (ink no font could reproduce)
        return sum(1 for vr in self.verified for ok in vr if not ok)

    def nonempty_count(self) -> int:
        return sum(1 for r in self.rows for t in r if t)

    def cell_count(self) -> int:
        # cells that carry content: text, or ink that went to review unread
        return sum(1 for r, vr in zip(self.rows, self.verified) for t, ok in zip(r, vr) if t or not ok)

    def table_box(self) -> Optional[List[int]]:
        """Page pixels of the whole table: data cells plus the header rows above them, with a small margin."""
        if self.page_rgb is None or not self.cell_bboxes:
            return None
        bs = [b for row in self.cell_bboxes for b in row]
        top = min(b[1] for b in bs)
        if self.grid is not None and getattr(self.grid, "h_lines", None):
            top = min(top, int(self.grid.h_lines[0]))
        h, w = self.page_rgb.shape[:2]
        m = 6
        return [max(0, min(b[0] for b in bs) - m), max(0, top - m), min(w, max(b[2] for b in bs) + m), min(h, max(b[3] for b in bs) + m)]

    def to_summary_dict(self, global_idx: int) -> Dict[str, Any]:
        self.sync_layout()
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
            "table_box": self.table_box(),
            "font_fit": round(self.font_fit, 3),
            "layout": self.layout,
            "rows": self.rows,
            "verified": self.verified,
            "worst_char_ncc": [[round(x, 4) for x in r] for r in self.worst_char_ncc],
            "worst_char_mae": [[round(x, 4) for x in r] for r in self.worst_char_mae],
            "reasons": self.reasons,
        }

    def sync_layout(self) -> None:
        """Data cells of the recovered layout take their text / verified state from rows (where edits land)."""
        for cell in (self.layout or {}).get("cells", []):
            drs = cell.get("drs")
            if drs and drs[0] < len(self.rows) and cell["c"] < len(self.rows[drs[0]]):
                cell["text"] = self.rows[drs[0]][cell["c"]]
                cell["verified"] = bool(self.verified[drs[0]][cell["c"]])

    def split_merged(self, ri: int, ci: int, texts: List[str]) -> bool:
        """칸 나누기: the merged data cell anchored at (ri, ci) becomes its grid cells again, with the user's texts."""
        cells = (self.layout or {}).get("cells", [])
        for k, cell in enumerate(cells):
            drs = cell.get("drs") or []
            if drs[:1] == [ri] and cell["c"] == ci and cell.get("boxes") and (cell["rs"] > 1 or cell["cs"] > 1):
                n = len(drs) * cell["cs"]
                if len(texts) != n or len(cell["boxes"]) != n:
                    return False
                parts = []
                for i, di in enumerate(drs):
                    for j in range(cell["cs"]):
                        t, b = texts[i * cell["cs"] + j], cell["boxes"][i * cell["cs"] + j]
                        self.rows[di][ci + j], self.verified[di][ci + j], self.reasons[di][ci + j] = t, True, []
                        if self.cell_bboxes:
                            self.cell_bboxes[di][ci + j] = list(b)
                        parts.append({"r": cell["r"] + i, "c": ci + j, "rs": 1, "cs": 1, "text": t, "verified": True,
                                      "header": False, "drs": [di]})
                cells[k:k + 1] = parts
                return True
        return False

    def to_export_dict(self) -> Dict[str, Any]:
        self.sync_layout()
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
            "layout": self.layout,
            "pos": self.pos,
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
    pdf_fonts: List[str] = field(default_factory=list)  # font names the PDF declares (font-finder hint)
    page_blocks: Dict[int, list] = field(default_factory=dict)  # text and pictures outside tables (page_text)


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


def _new_decoder(grid, primary_bank: Optional[GlyphBank], full_search: bool = True) -> Tuple[MultiFontDecoder, str]:
    dec, prof = build_auto_decoder_for_grid(grid, primary_bank=primary_bank, enable_tier2=full_search)
    name = (
        f"{prof.font_face} {'Bold' if prof.weight >= 600 else 'Regular'} "
        f"({abs(prof.font_height)}px){ {5: ' ClearType', 4: ' Grayscale'}.get(prof.quality, '') }{' +KR' if prof.has_hangul else ''}"
    )
    return dec, name


def _decode_with(dec: MultiFontDecoder, grid) -> tuple:
    log: list = []
    rows, details = dec.decode_table(grid, keep_audit_canvases=True, line_log=log)
    return rows, details, log


def _verified_count(details) -> int:
    return sum(1 for dr in details for d in dr if d.verified and d.num_chars)


MAX_FONT_DETECTIONS = 6  # per job: font detection is the slow step (several seconds per table)
TEXT_FONT_DETECTIONS = 3  # per job, for titles outside tables (quick search only)
TEXT_BUDGET_S = 60.0  # per job, reading text outside tables; later lines are kept as pictures


def _font_fits(d) -> bool:
    # the right font captured on another PC fails on brightness (MAE) only; a wrong font fails on shape
    return d.verified or all(r.startswith("worst_char_mae") for r in d.audit_reasons)


def _fit_ratio(details) -> float:
    cells = [d for dr in details for d in dr if d.num_chars or not d.verified]
    return 1.0 if len(cells) < 3 else sum(_font_fits(d) for d in cells) / len(cells)


def _mostly_verified(details) -> bool:
    # 0.9, not 0.5: a look-alike family (Malgun Gothic's Latin vs Segoe UI) fits about half a table
    # and would otherwise never be challenged. Below this, only fonts already found are retried (cheap).
    return _fit_ratio(details) >= 0.9


FRESH_DETECTION_BELOW = 0.6  # a full font search takes minutes: only when the table clearly is another font
LOSSY_FORMATS = {"jpeg", "jpg", "mpo", "jpeg2000"}  # PIL format names of lossy page images
NO_FONT_BELOW = 0.1  # best candidate fits < 10% of the sample: no usable font (scan, print, missing font)
SAMPLE_CELLS = 16


def _sample_cells(grid) -> set:
    """Up to SAMPLE_CELLS non-empty cells spread over the table, for scoring font candidates cheaply."""
    cells = [(ri, ci) for ri, row in enumerate(grid.rows) for ci, c in enumerate(row) if c.lines and not c.is_empty]
    if len(cells) <= SAMPLE_CELLS:
        return set(cells)
    step = len(cells) / SAMPLE_CELLS
    return {cells[int(k * step)] for k in range(SAMPLE_CELLS)}


def _sample_fit(dec: MultiFontDecoder, grid, sample: set) -> float:
    if getattr(dec, "no_screen_font", False):
        return 0.0  # the fingerprint gate already found no font: reading with a stand-in took ~1 minute per picture
    if not sample:
        return 1.0
    _, det = dec.decode_table(grid, only_cells=sample)
    got = [d for dr in det for d in dr if d is not None]
    return sum(_font_fits(d) for d in got) / max(1, len(got))


def _no_font_result(grid) -> tuple:
    """Every cell with ink goes to review, text left empty: no font in reach reproduces these glyphs."""
    rows, details = [], []
    for row in grid.rows:
        rows.append([""] * len(row))
        details.append([
            DecodeResult(text="", residual_mae=1.0, confidence=0.0, num_chars=0, worst_char_ncc=0.0,
                         worst_char_mae=1.0, verified=False, audit_reasons=["no_matching_font"])
            if (c.lines and not c.is_empty) else
            DecodeResult(text="", residual_mae=0.0, confidence=1.0, num_chars=0, verified=True)
            for c in row
        ])
    return rows, details, []


def _apply_layout(tbl: WebTableData) -> None:
    """Recover header levels and merged cells; merged regions are read again as one cell each."""
    ys, xs, regions = table_regions(tbl.page_rgb, tbl.grid)
    data_row_at = {row[0].y0: i for i, row in enumerate(tbl.grid.rows) if row}
    cells = []
    plan = []
    for g in regions:
        rows_here = [data_row_at[y] for y in ys[g.r0 : g.r1] if y in data_row_at] if not g.is_header else []
        reuse = rows_here and g.r1 - g.r0 == 1 and g.c1 - g.c0 == 1
        plan.append((g, rows_here, None if reuse else region_lines(tbl.page_rgb, g)))
    # every line to read again, in one batch over the worker processes
    flat = [st.ink_rgb for _, _, lines in plan if lines for st in lines]
    read = iter(tbl.decoder.decode_lines(flat) if flat else [])
    for g, rows_here, lines in plan:
        boxes = None
        if lines is None:
            text, ok = tbl.rows[rows_here[0]][g.c0], tbl.verified[rows_here[0]][g.c0]
        else:
            res = [next(read) for _ in lines]
            merged = _merge_line_results([r for r in res if r.text or not r.verified], "")
            text, ok = merged.text, merged.verified
            if rows_here:  # merged data cell: the top-left grid cell carries it, the covered ones are empty
                if tbl.cell_bboxes and (len(rows_here) > 1 or g.c1 - g.c0 > 1):
                    # the anchor's box spans the merged region: review zoom and page highlight show all its text
                    boxes = [tbl.cell_bboxes[di][c] for di in rows_here for c in range(g.c0, g.c1)]
                    tbl.cell_bboxes[rows_here[0]][g.c0] = [min(b[0] for b in boxes), min(b[1] for b in boxes),
                                                          max(b[2] for b in boxes), max(b[3] for b in boxes)]
                for di in rows_here:
                    for c in range(g.c0, g.c1):
                        first = di == rows_here[0] and c == g.c0
                        tbl.rows[di][c] = text if first else ""
                        tbl.verified[di][c] = ok if first else True
                        tbl.reasons[di][c] = list(merged.audit_reasons) if first else []
        cell = {"r": g.r0, "c": g.c0, "rs": g.r1 - g.r0, "cs": g.c1 - g.c0,
                "text": text, "verified": bool(ok), "header": g.is_header}
        if rows_here:  # data rows under this cell: edits to tbl.rows reach the export through them (_sync_layout)
            cell["drs"] = rows_here
            if boxes:
                cell["boxes"] = boxes  # the grid cells' own boxes, row-major: 칸 나누기 restores them
        cells.append(cell)
    tbl.layout = {"rows": len(ys) - 1, "cols": len(xs) - 1, "cells": cells,
                  "col_px": [xs[i + 1] - xs[i] for i in range(len(xs) - 1)]}
    _column_names(tbl)


def _headers_over(tbl: WebTableData, c: int) -> list:
    """Header cells of the layout covering column c, top to bottom."""
    heads = [x for x in (tbl.layout or {}).get("cells", []) if x["header"]]
    return sorted((x for x in heads if x["c"] <= c < x["c"] + x["cs"]), key=lambda x: x["r"])


def _column_names(tbl: WebTableData) -> None:
    """Column name = header texts over that column, top to bottom; ' [?]' while any of them is unproven."""
    if not any(x["header"] for x in tbl.layout["cells"]):
        return
    names = []
    for c in range(tbl.layout["cols"]):
        over = _headers_over(tbl, c)
        name = " / ".join(x["text"].replace("\n", " ") for x in over if x["text"]) or f"Col_{c + 1}"
        names.append(name if all(x["verified"] for x in over) else f"{name} [?]")
    tbl.columns = names


def _recheck_with_document_glyphs(job: ExtractionJob, line_log: list) -> None:
    """Pass 2: re-decode tables that still have review cells using glyphs learned from this document.

    Each font decoder learns from its own lines. Only cells that failed verification are replaced;
    cells already verified on pass 1 (or confirmed by the user meanwhile) are kept."""
    pending = [
        t for t in job.tables
        if t.grid is not None and t.decoder is not None and t.audit_count() > 0 and t.font_fit >= NO_FONT_BELOW
        and any(ok and txt for row, vr in zip(t.rows, t.verified) for txt, ok in zip(row, vr))
    ]  # no-font tables, and tables whose font proved no text cell: learning from a wrong font's lines cannot help
    if not pending:
        return
    job.message = "문서 글자 학습 후 검수 셀 재확인 중..."
    refined: Dict[int, Optional[MultiFontDecoder]] = {}
    for i, tbl in enumerate(pending, 1):
        if job.cancel_event.is_set():
            return
        key = id(tbl.decoder)
        if key not in refined:
            refined[key] = refine_with_document_glyphs(tbl.decoder, line_log)
        dec2 = refined[key]
        if dec2 is None:
            continue
        tbl.decoder = dec2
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
                if d is None or tbl.verified[ri][ci]:
                    continue  # also skips a cell the user confirmed while this pass was running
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


def _raster_pos(content, grid) -> tuple:
    """Table box as page shares; the OCR'd image is assumed to span the page width."""
    ih, iw = content.image.rgb.shape[:2]
    y = lambda py: content.image_y0 + content.image_hfrac * py / ih
    return (grid.v_lines[0] / iw, y(grid.h_lines[0]), grid.v_lines[-1] / iw, y(grid.h_lines[-1]))


def _read_page_text(job: ExtractionJob, raster_pages: Dict[int, np.ndarray], decs: List[MultiFontDecoder]) -> None:
    """Text and figures outside the tables of screenshot pages, for the Word page rebuild. Titles are usually
    another size: a line no known font draws gets a quick font search (own cap, after the tables)."""
    decs = list(decs)
    found = [0]
    tried: set = set()  # (face, height, weight) already tried on a title line
    t_end = time.perf_counter() + TEXT_BUDGET_S

    def decode(strip: np.ndarray):
        if time.perf_counter() > t_end:  # scans: no font fits and every line would try them all
            return "", False, 0.0  # kept as a picture
        best = None
        for d in decs:
            r = d.decode_line_rgb(strip)[0]
            if r.verified:
                return r.text, True, r.worst_char_ncc
            if best is None or r.worst_char_ncc > best.worst_char_ncc:
                best = r
        h, w = strip.shape[:2]
        line = TextLineStrip(0, h, (255 * (1 - strip)).astype(np.uint8), strip, strip.mean(axis=2))
        if best is None or best.worst_char_ncc < SHAPE_NCC_TEXT:
            # a title is usually the document's own font at another size: try that first (glyph sets build in ms)
            obs_h = estimate_font_heights_and_script([line])[2]
            for face in dict.fromkeys(d.primary.bank.font_face for d in decs):
                for weight in (700, 400):
                    # one line's ink height misleads (ascenders, descenders, digits only): sweep outwards
                    est = _measure_font_height_for_target(face, weight, obs_h, False)[0]
                    for fh in sorted(range(-int(obs_h), -int(obs_h * 1.5) - 1, -1), key=lambda f: abs(f - est)):
                        if (face, fh, weight) in tried:
                            continue
                        tried.add((face, fh, weight))
                        dec = MultiFontDecoder(LineDecoder(GlyphBank.from_windows_gdi(font_face=face, font_height=fh, weight=weight)))
                        r = dec.decode_line_rgb(strip)[0]
                        if r.verified or r.worst_char_ncc >= SHAPE_NCC_TEXT:
                            decs.append(dec)
                        if best is None or r.verified or r.worst_char_ncc > best.worst_char_ncc:
                            best = r
                        if r.verified:
                            return r.text, True, r.worst_char_ncc
        if (best is None or best.worst_char_ncc < SHAPE_NCC_TEXT) and found[0] < TEXT_FONT_DETECTIONS:
            found[0] += 1
            cell = CellBox(0, 0, 0, 0, w, h, False, False, line.rgb, lines=[line])
            dec, _ = _new_decoder(TableGrid([0, h], [0, w], 0, 1, 1, h, [[cell]]), None, full_search=False)
            decs.append(dec)
            r = dec.decode_line_rgb(strip)[0]
            if best is None or r.verified or r.worst_char_ncc > best.worst_char_ncc:
                best = r
        return (best.text, best.verified, best.worst_char_ncc) if best else ("", False, 0.0)

    for pn, rgb in raster_pages.items():
        if job.cancel_event.is_set():
            return
        rects = [(t.grid.v_lines[0], t.grid.h_lines[0], t.grid.v_lines[-1], t.grid.h_lines[-1])
                 for t in job.tables if t.page == pn and t.grid is not None]
        try:
            job.page_blocks[pn] = raster_blocks(rgb, rects, decode)
        except Exception:  # the Word page text is extra: never fail the job over it
            job.page_blocks[pn] = []


def _continued_sentences(rows: List[List[str]]) -> bool:
    """Second-column lines that run on into the next ('... peak current of' / 'several amperes'): wrapped body
    text, not one value per row (a value starts its row, 'Pull EN high ...')."""
    t = [r[-1].strip() for r in rows if r and r[-1].strip()]
    runs_on = sum(a[-1] not in ".!?:;)" and b[0].islower() for a, b in zip(t, t[1:]))
    return len(t) >= 3 and 2 * runs_on >= len(t) - 1


GDI_EXACT_MAE = 0.01
EDGE_SAMPLE_PHASES = (0, 21, 43)  # three samples per glyph: add_document_phases needs >= 3


def _edge_learned_decoder(browser: str, dec: MultiFontDecoder, fonts, colours) -> Optional[MultiFontDecoder]:
    """The table's decoders with every glyph also drawn by Edge in the fitted fonts (learned like the document's
    own pixels; the drawn text is known, so I l | are learned too - twins stay ambiguous and Edge finds both). GDI templates misread browser text ('4.5' -> '4.6'); only the search improves,
    a reading it finds is confirmed by the Edge re-draw alone."""
    rebuilt, learned = [], False
    for d in [dec.primary] + dec.fallbacks:
        bank = d.bank
        mine = [f for f in fonts if f[0] == bank.font_face and (f[1] >= 600) == (bank.font_weight >= 600)]
        chars = sorted(c for c in bank.templates if c.isprintable() and not c.isspace() and ord(c) < 0x1100)
        if mine and chars:
            lines = [" ".join(chars[i : i + 12]) for i in range(0, len(chars), 12)]
            drawn = browser_check.render_all(browser, [(t, mine[0], colours) for t in lines], EDGE_SAMPLE_PHASES)
            pairs = []
            for t, row in zip(lines, drawn):
                for crop in row:
                    strips, _ = split_cell_lines(np.clip(crop, 0, 255).astype(np.uint8))
                    if len(strips) == 1:
                        pairs.append((strips[0].ink_rgb, t, ""))
            got = bank.add_document_phases(pairs, exclude="", min_match_ncc=0.72) if pairs else {}
            if got:
                learned = True
                d = LineDecoder(bank, hangul_bank=d.hangul_bank, require_calibrated=d.require_calibrated)
        rebuilt.append(d)
    return MultiFontDecoder(rebuilt[0], fallbacks=rebuilt[1:]) if learned else None


def _gdi_unique(crop: np.ndarray, line: str, banks) -> Optional[str]:
    """The one reading among `line` and its look-alikes that GDI draws pixel for pixel like `crop`, else None.
    The table font whose drawing of the reading comes closest in size is used; a line no font draws to within a
    few pixels of its size is not this font's (skipped: most review cells of a GDI document). Single look-alike
    swaps only: the glyph decoder misreads GDI text by one letter at most."""
    bg, fg = browser_check.background(crop), browser_check.text_colour(crop)
    a = browser_check._ink_box(crop, bg)
    if a is None:
        return None
    size_off = []
    for b in banks:
        d = render_line_exact(line, b.font_face, b.font_weight, b.font_height, getattr(b, "quality", 6), bg, fg)
        bx = browser_check._ink_box(d, bg) if d is not None else None
        if bx is not None:
            size_off.append((abs((bx[1] - bx[0]) - (a[1] - a[0])) + abs((bx[3] - bx[2]) - (a[3] - a[2])), id(b), b))
    if not size_off or min(size_off)[0] > 4:
        return None
    b = min(size_off, key=lambda t: t[0])[2]
    hits = set()
    q = getattr(b, "quality", 6)
    # both ClearType modes: the font search can pick natural (6) where Excel drew classic (5) (Korean Malgun table)
    for qq in (q, 11 - q) if q in (5, 6) else (q,):
        for cand in [line] + browser_check.look_alikes(line):
            drawn = render_line_exact(cand, b.font_face, b.font_weight, b.font_height, qq, bg, fg)
            if drawn is not None and browser_check.match_error(crop, bg, drawn) is not None:
                hits.add(cand)
                if len(hits) > 1:
                    return None  # twins (I l in some fonts): nothing to choose by
        if hits:
            break
    return hits.pop() if hits else None


def _recheck_with_gdi_redraw(job: ExtractionJob) -> None:
    """Review cells drawn again by GDI as whole lines in the table's fonts. The glyph-by-glyph match fails where a
    program draws letters touching (ClearType bleed, kerning: Excel's wrapped Arial); a whole line that GDI
    reproduces pixel for pixel, and no look-alike reading does, is proven."""
    for tbl in job.tables:
        if tbl.grid is None or tbl.decoder is None or tbl.font_fit < NO_FONT_BELOW or job.cancel_event.is_set():
            continue
        banks = [d.bank for d in [tbl.decoder.primary] + tbl.decoder.fallbacks]
        for ri, row in enumerate(tbl.rows):
            for ci, text in enumerate(row):
                # verified cells too when _demote_close_twins would send them back (I l | matched only closely)
                twin = tbl.worst_char_mae[ri][ci] > GDI_EXACT_MAE and any(c in text for c in TWIN_STROKES)
                if (tbl.verified[ri][ci] and not twin) or not text.strip() or "[?]" in text:
                    continue
                cell = tbl.grid.rows[ri][ci]
                lines = text.split("\n")
                if len(lines) != len(cell.lines) or any(not ln.strip() or len(ln) > 80 for ln in lines):
                    continue
                proven = []
                for strip, ln in zip(cell.lines, lines):
                    crop = strip.rgb.astype(np.int16)
                    xs = np.where((np.abs(crop - np.asarray(browser_check.background(crop), np.int16)).sum(axis=2) > browser_check.INK).any(axis=0))[0]
                    if not len(xs):
                        break
                    got = _gdi_unique(crop[:, max(0, xs[0] - 3) : xs[-1] + 4], ln.strip(), banks)
                    if got is None:
                        break
                    proven.append(got)
                else:
                    tbl.rows[ri][ci] = "\n".join(proven)
                    tbl.verified[ri][ci] = True
                    tbl.worst_char_ncc[ri][ci] = 1.0
                    tbl.worst_char_mae[ri][ci] = 0.0  # pixel exact: the Edge re-check leaves it
                    tbl.reasons[ri][ci] = []
                    tbl.obs_canvases.pop((ri, ci), None)
                    tbl.recon_canvases.pop((ri, ci), None)


# faces drawn from the same design: GDI scores them alike on a noisy page (a JPEG Verdana table read as MS Reference
# Sans Serif: 0 of 24 re-drawn), so the browser fit tries both
DESIGN_TWINS = {"verdana": ("MS Reference Sans Serif",), "ms reference sans serif": ("Verdana",)}


def _browser_cell(text: str) -> bool:
    return bool(text.strip()) and "\n" not in text and "[?]" not in text and len(text) <= 60


def _recheck_with_browser(job: ExtractionJob) -> None:
    """Pass 3: cells of screen captures are drawn again by this PC's Edge / Chrome (see browser_check).

    The browser size and display scale are first fitted per detected font on a few of its cells (verified ones
    first); fonts no drawing reproduces (GDI captures, other PCs) are dropped. In a table drawn by the browser the
    GDI templates are only close, so every cell is checked: a review cell the browser reproduces is confirmed, a
    verified cell it does not reproduce goes back to review. All tables share the launches."""
    browser = browser_check.find_browser()
    if browser is None:
        return
    raster = [t for t in job.tables if t.grid is not None]
    if not raster:
        return
    # every document with raster tables, even when the GDI fonts seem to fit (~8 s on a GDI document): an Edge capture
    # with few review cells can still hold GDI-verified I/l swaps (Segoe UI 'IQ' read 'lQ'), only the re-draw catches them
    plan = []  # (table, font key, review cells)
    groups: Dict[tuple, tuple] = {}
    for tbl in job.tables:
        # a JPEG page: its noise fails GDI's strict gates, so a low fit says little (13 px Arial: 0.08); Edge decides
        if tbl.grid is None or tbl.decoder is None or (tbl.font_fit < NO_FONT_BELOW and not tbl.lossy):
            continue
        cand = [(ri, ci) for ri, row in enumerate(tbl.rows) for ci, t in enumerate(row) if _browser_cell(t)]
        todo = cand  # verified cells too: they may be confirmed wrongly on browser text
        if not todo:
            continue
        banks = [d.bank for d in [tbl.decoder.primary] + tbl.decoder.fallbacks]
        keys = list(dict.fromkeys((b.font_face, b.font_weight, abs(b.font_height)) for b in banks))[:3]
        key = keys[0] + (("lossy",) if tbl.lossy else ())  # a JPEG page never fits the font of a lossless one
        plan.append((tbl, key, todo))
        ranked = sorted(cand, key=lambda rc: (not tbl.verified[rc[0]][rc[1]], -len(tbl.rows[rc[0]][rc[1]])))
        calib = []  # one cell per row first, the top row among them: a bold header fits only the bold font
        for rc in [rc for rc in ranked if rc[0] == min(r for r, _ in cand)][:1] + ranked + ranked:
            if len(calib) < (8 if tbl.lossy else 4) and rc not in calib and (rc[0] not in {r for r, _ in calib} or len(calib) >= len({r for r, _ in cand})):
                calib.append(rc)
        if key not in groups:
            groups[key] = (
                # the other weight too: a bold header the GDI search read with the regular font
                list(dict.fromkeys(f for k in keys + [(keys[0][0], 1100 - keys[0][1], keys[0][2])]
                                   for face in (k[0], *DESIGN_TWINS.get(k[0].lower(), ())) for f in browser_check.font_candidates(face, *k[1:]))),
                [(c.astype(np.int16), tbl.rows[ri][ci].strip(), tbl.lossy) for ri, ci in calib if (c := _text_crop(tbl, ri, ci)) is not None],
            )
    if not plan or job.cancel_event.is_set():
        return
    job.message = "브라우저 화면 글자 재확인 중..."
    try:
        fitted = browser_check.fit_fonts(browser, groups)
        # a JPEG page reads more cells wrong (13 px Arial: 13 of 24) and the fit drops a font its first cell misses:
        # each further calibration cell leads once, in shared launches; the earliest that fits wins
        retry = {(k, n): (groups[k][0], [groups[k][1][n]] + [c for i, c in enumerate(groups[k][1]) if i != n])
                 for k in groups if not fitted[k] and k[-1] == "lossy" for n in range(1, len(groups[k][1]))}
        if retry:
            got = browser_check.fit_fonts(browser, retry)
            for k, n in sorted(retry, key=lambda t: t[1]):
                if got[(k, n)] and not fitted[k]:
                    fitted[k] = got[(k, n)]
        # no fit, and GDI matched few readable cells exactly (GDI captures 0.55 - 1, browser text 0 - 0.05; a share of
        # the verified cells alone read 1.0 when one exact cell was all that passed): browser text from another PC
        def exact_share(k):
            v = [tbl.verified[r][c] and tbl.worst_char_mae[r][c] <= GDI_EXACT_MAE for tbl, key, _ in plan if key == k
                 for r in range(len(tbl.rows)) for c in range(len(tbl.rows[r]))
                 if len(tbl.rows[r][c].strip()) >= 3]  # a '-' or 'V' can match exactly anyway
            return sum(v) / len(v) if v else 0.0

        # PDF pages too: a capture pasted into a PDF keeps its pixels (another PC's capture: 1 -> 14 of 16 confirmed)
        other_pc = {k: groups[k] for k in groups if not fitted[k] and exact_share(k) < 0.3}
        if other_pc and not job.cancel_event.is_set():
            # GDI scores sibling families alike ('Segoe UI Historic' for Segoe UI): the installed shorter names too
            installed = set(enumerate_system_fonts())
            for k, (fonts, cells) in list(other_pc.items()):
                words = k[0].split()
                sib = [" ".join(words[:n]) for n in range(len(words) - 1, 0, -1) if " ".join(words[:n]) in installed]
                extra = [f for fam in sib for w in (k[1], 1100 - k[1]) for f in browser_check.font_candidates(fam, w, k[2])]
                other_pc[k] = (list(dict.fromkeys(fonts + extra)), cells)
            fitted.update({k: v for k, v in browser_check.fit_looks(browser, other_pc).items() if v})
        learned: Dict[int, Optional[MultiFontDecoder]] = {}
        for tbl, key, todo in plan:
            review = {(ri, ci) for ri, ci in todo if not tbl.verified[ri][ci]}
            if not fitted[key] or not review or job.cancel_event.is_set():
                continue
            if id(tbl.decoder) not in learned:
                ref = next((c for rc in todo if (c := _text_crop(tbl, *rc)) is not None), None)
                colours = (browser_check.background(ref.astype(np.int16)), browser_check.text_colour(ref.astype(np.int16)))
                learned[id(tbl.decoder)] = _edge_learned_decoder(browser, tbl.decoder, fitted[key], colours)
            dec2 = learned[id(tbl.decoder)]
            if dec2 is None:
                continue
            rows2, details2 = dec2.decode_table(tbl.grid, keep_audit_canvases=False, only_cells=review)
            for ri, ci in review:
                d = details2[ri][ci]
                if d is not None and rows2[ri][ci].strip() and not tbl.verified[ri][ci]:
                    tbl.rows[ri][ci] = rows2[ri][ci]  # a reading to re-draw; stays in review unless Edge reproduces it
        cells, where = [], []
        for tbl, key, todo in plan:
            for ri, ci in todo:
                crop = _text_crop(tbl, ri, ci)
                if crop is not None and fitted[key]:
                    cells.append((crop.astype(np.int16), tbl.rows[ri][ci].strip(), fitted[key], tbl.lossy))
                    where.append((tbl, ri, ci, tbl.rows[ri][ci], tbl.verified[ri][ci]))
        res = browser_check.verify(browser, cells) if cells and not job.cancel_event.is_set() else []
    except Exception:  # browser missing, blocked by policy or timed out: the cells simply stay in review
        traceback.print_exc()  # never silent: a bug here once dropped every other-PC fit unnoticed
        return
    for (tbl, ri, ci, text, was_ok), r in zip(where, res):
        if r is None or tbl.rows[ri][ci] != text or tbl.verified[ri][ci] != was_ok:
            continue  # not checkable, or the user changed / confirmed the cell meanwhile
        if r is False:
            # the GDI match was only close (Edge text: worst glyph MAE 0.04-0.11): a wrong reading can pass it.
            # A pixel-exact GDI match (GDI captures: <= 0.002) is its own proof and stays.
            if was_ok and tbl.worst_char_mae[ri][ci] > GDI_EXACT_MAE:
                tbl.verified[ri][ci] = False
                tbl.reasons[ri][ci] = ["browser_redraw_mismatch"]
            continue
        tbl.rows[ri][ci] = r[0]
        tbl.verified[ri][ci] = True
        tbl.redrawn.add((ri, ci))
        tbl.worst_char_ncc[ri][ci] = 1.0
        tbl.worst_char_mae[ri][ci] = r[1] / 255.0
        tbl.reasons[ri][ci] = []
        tbl.obs_canvases.pop((ri, ci), None)
        tbl.recon_canvases.pop((ri, ci), None)


GRAY_KEYS = 3  # GDI-ranked fonts read with Edge-drawn glyphs (~15 s each)
GRAY_PROBE = 6  # cells a font must redraw at least one of before the whole table is redrawn with it
# a table whose font search (all GRAY_KEYS candidates: a grayscale 13 px Arial capture ranks Calibri first) finds
# no Edge font stops the pass; the rest stay in review (a manual's scaled pictures took 9 minutes)
GRAY_MISSES = 1


def _recheck_gray_with_browser(job: ExtractionJob) -> None:
    """Pass 3b: a screenshot of grayscale text (no colour fringe) that no GDI font fits: GDI's grayscale glyphs
    are not Edge's (small Arial is drawn without anti-aliasing), so the GDI decoder reads nothing. The GDI ClearType
    score still ranks the right font first: the top fonts are each drawn by Edge in grayscale, their glyphs read the
    cells, and a reading is confirmed by the Edge re-draw alone (the usual unique-match rule). The font that
    confirms most cells is kept. Hangul too: syllables are read with GDI's."""
    # scaled pictures (fingerprint gate) are left out: Edge cannot draw them either, and each one cost minutes
    tables = [t for t in job.tables if t.grid is not None and t.font_fit < NO_FONT_BELOW and t.cell_bboxes is not None
              and not t.no_screen_font]
    browser = browser_check.find_browser() if tables else None
    if browser is None:
        return
    from .font_detector import TIER1_KOREAN_FONTS, TIER1_LATIN_FONTS, _pick_sample_strips, _score_font_candidate_zero_shot
    from .hangul_bank import HangulBank
    installed = set(enumerate_system_fonts())
    # per text height: the font a table of this document confirmed with (later pages start there, without the
    # ranking and size fit), or None when none did (a resampled page: later ones at that height are skipped)
    memo: Dict[tuple, Optional[tuple]] = {}
    misses = 0  # fresh font searches in a row that confirmed nothing
    for tbl in tables:
        if job.cancel_event.is_set() or misses >= GRAY_MISSES:
            return  # not a grayscale screenshot document: the rest stay in review (each search cost ~1 minute)
        cells = [(ri, ci, c) for ri, row in enumerate(tbl.grid.rows) for ci, _ in enumerate(row)
                 if (c := _text_crop(tbl, ri, ci)) is not None and c.shape[0] > 8 and c.shape[1] > 8]
        strips = [st for row in tbl.grid.rows for c in row for st in c.lines]
        if not cells or not strips or not browser_check.no_fringe([c for _, _, c in cells]):
            continue
        job.message = "흑백 글자 캡처: 브라우저 글자로 다시 읽는 중..."
        heights, has_hangul, _ = estimate_font_heights_and_script(strips)
        # Hangul: GDI ClearType syllables read Edge grayscale ones close enough for a first reading (13 px Malgun
        # Gothic: 19 of 24 cells), and the Edge re-draw proves it (no grayscale twins outside look_alikes, 10-15 px)
        hkey = (has_hangul, tbl.lossy) + tuple(sorted(h for h in heights if h < 0))
        if hkey in memo and memo[hkey] is None:
            continue
        if hkey in memo:
            tops = [(None,) + memo[hkey][:3]]
        else:
            samples = _pick_sample_strips(tbl.grid, max_samples=4)
            ranked = []

            def rank(face, w, fhs):
                for fh in fhs:
                    sc = _score_font_candidate_zero_shot(samples, face, w, fh, use_hangul=has_hangul)
                    if sc is not None:
                        ranked.append((sc[0], face, w, fh))
            sized = sorted({h for h in heights if h < 0})
            for face in dict.fromkeys(f for f in (TIER1_KOREAN_FONTS if has_hangul else TIER1_LATIN_FONTS) if f in installed):
                for w in (400, 700):
                    rank(face, w, sized)
            # sizes a pixel off only for the leading fonts (half the ranking time; ~45 s per table before)
            for face, w in list(dict.fromkeys((f, w) for _, f, w, _ in sorted(ranked, reverse=True)))[:2 * GRAY_KEYS]:
                rank(face, w, sorted({h + d for h in sized for d in (-1, 1)} - set(sized)))
            tops = sorted(ranked, reverse=True)[:GRAY_KEYS]
        best = None
        for _, face, w, fh in tops:
            if job.cancel_event.is_set():
                return
            font = (face, w, float(abs(fh)), 1.0, "gray")
            try:
                dec = MultiFontDecoder(LineDecoder(GlyphBank.from_windows_gdi(font_face=face, font_height=fh, weight=w),
                                                   hangul_bank=HangulBank.get_or_build(face, fh, w) if has_hangul else None))
                crop0 = cells[0][2].astype(np.int16)
                dec2 = _edge_learned_decoder(browser, dec, [font], (browser_check.background(crop0), browser_check.text_colour(crop0)))
                if dec2 is None:
                    continue
                rows, _ = dec2.decode_table(tbl.grid, keep_audit_canvases=False)
                # the first reading is close enough to fit the browser size and display scale (125 %: GDI em 16 for
                # CSS 13 px); then read again with the fitted font's glyphs
                calib = sorted(((c.astype(np.int16), rows[ri][ci].strip(), tbl.lossy) for ri, ci, c in cells if rows[ri][ci].strip()),
                               key=lambda cr: -len(cr[1]))[:4]
                cands = [f + ("gray",) for f in browser_check.font_candidates(face, w, float(abs(fh)))]
                if hkey in memo:
                    fonts = memo[hkey][3]
                else:
                    fonts = browser_check.fit_fonts(browser, {0: (cands, calib)})[0] if calib else []
                if fonts and fonts[0] != font:
                    dec3 = _edge_learned_decoder(browser, dec, fonts[:1], (browser_check.background(crop0), browser_check.text_colour(crop0)))
                    if dec3 is not None:
                        rows, _ = dec3.decode_table(tbl.grid, keep_audit_canvases=False)
                fonts = fonts or [font]
                todo = [(ri, ci, c) for ri, ci, c in cells if rows[ri][ci].strip()]
                items = [(c.astype(np.int16), rows[ri][ci].strip(), fonts, tbl.lossy) for ri, ci, c in todo]
                # the longest readings first: a font that redraws none of them is not this table's (~30 s saved each)
                head = sorted(range(len(items)), key=lambda k: -len(items[k][1]))[:GRAY_PROBE]
                probe = browser_check.verify(browser, [items[k] for k in head], first_round=True) if len(items) > GRAY_PROBE else None
                if probe is not None and not any(probe):
                    res = [None] * len(items)
                else:
                    res = browser_check.verify(browser, items)
            except Exception:  # browser missing / blocked / timed out: the cells stay in review
                traceback.print_exc()
                return
            got = {(ri, ci): r for (ri, ci, _), r in zip(todo, res) if r}
            if best is None or len(got) > len(best[0]):
                best = (got, rows, f"{face} {'Bold' if w >= 600 else 'Regular'} ({abs(fh)}px) Edge grayscale x{fonts[0][3]:g}",
                        (face, w, fh, fonts))
        if hkey not in memo:
            memo[hkey] = best[3] if best and best[0] else None
            misses = 0 if memo[hkey] else misses + 1
        if not best or not best[0]:
            continue
        got, rows, name, _ = best
        for ri, row in enumerate(rows):
            for ci, text in enumerate(row):
                if (ri, ci) in got:
                    tbl.rows[ri][ci], err = got[(ri, ci)]
                    tbl.verified[ri][ci] = True
                    tbl.redrawn.add((ri, ci))
                    tbl.worst_char_ncc[ri][ci], tbl.worst_char_mae[ri][ci] = 1.0, err / 255.0
                    tbl.reasons[ri][ci] = []
                elif text.strip() and not tbl.rows[ri][ci].strip():
                    tbl.rows[ri][ci] = text  # unconfirmed reading, kept for the reviewer
                    tbl.reasons[ri][ci] = ["browser_redraw_mismatch"]
        tbl.detected_font = name


TWIN_STROKES = "Il|"


def _demote_close_twins(job: ExtractionJob) -> None:
    """A glyph match that is only close (worst MAE above a pixel-exact GDI match: text drawn by a browser, or by
    another PC with other ClearType settings) cannot tell I from l: 'IQ' passed as 'lQ' on a capture whose
    ClearType contrast differed and that this PC's Edge therefore could not re-draw. Such cells with I, l or |
    are proven only by a re-draw (GDI exact or browser); otherwise they go to review. Every raster page, a PDF's
    too: a capture pasted into a PDF keeps its pixels ('lQ' passed there while the same PNG was safe)."""
    for tbl in job.tables:
        if tbl.grid is None:
            continue
        for ri, row in enumerate(tbl.rows):
            for ci, text in enumerate(row):
                if (tbl.verified[ri][ci] and tbl.worst_char_mae[ri][ci] > GDI_EXACT_MAE
                        and (ri, ci) not in tbl.redrawn and any(c in text for c in TWIN_STROKES)):
                    tbl.verified[ri][ci] = False
                    tbl.reasons[ri][ci] = ["lookalike_not_redrawn"]


def _run_job_thread(job: ExtractionJob) -> None:
    try:
        primary_bank: Optional[GlyphBank] = None
        if job.mode == "bank" and job.bank_path and os.path.exists(job.bank_path):
            primary_bank = MultiFontBank.load(job.bank_path).primary
            job.message = f"캘리브레이션 뱅크 로드됨: {primary_bank.profile_name}"

        decoders: List[Tuple[MultiFontDecoder, str]] = []  # every font met so far in this job
        cur_dec = 0
        fresh_detections = 0
        no_fit_search = False
        # decoders that fitted < NO_FONT_BELOW of the very table they were found on: the best of a hopeless search
        # (an unrelated font). Trying them on later tables found nothing and cost ~1 minute per picture.
        failed: set = set()  # a full font search found nothing that draws these pixels: more searches would repeat it
        quick_confirmed: set = set()  # decoder indices a quick detection already re-confirmed
        good_decoders: set = set()  # decoder indices that fitted a whole table (tried first, full decode)
        low_fit_tables = 0  # tables no available font matches (font likely missing on this PC)
        # auto mode only: lines seen on pass 1, used to learn this document's glyph pixels
        line_log: Optional[list] = [] if primary_bank is None else None
        raster_pages: Dict[int, np.ndarray] = {}

        with PDFImageLoader(job.file_path) as loader:
            main_pages = loader.list_main_table_pages() if job.page_spec.lower() == "main" else None
            page_nums = _parse_page_spec(job.page_spec, loader.num_pages, main_pages)
            job.total_pages = len(page_nums)
            if not loader.is_image_file:
                job.pdf_fonts = list_pdf_fonts(job.file_path)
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

                if content.vector_tables:
                    for tidx, vt in enumerate(content.vector_tables):
                        elapsed = (time.perf_counter() - t0) * 1000.0
                        cols = vt.rows[0] if len(vt.rows) > 1 else [f"Col_{i+1}" for i in range(len(vt.rows[0]))]
                        body = vt.rows[1:] if len(vt.rows) > 1 else vt.rows
                        issues = [[unmapped_text_reason(c) for c in r] for r in body]
                        job.tables.append(
                            WebTableData(
                                page=pnum,
                                table_idx=tidx,
                                mode="vector",
                                detected_font="PDF_VECTOR_TEXT",
                                columns=cols,
                                rows=body,
                                verified=[[i is None for i in r] for r in issues],
                                worst_char_ncc=[[1.0] * len(r) for r in body],
                                worst_char_mae=[[0.0] * len(r) for r in body],
                                reasons=[[[i] if i else [] for i in r] for r in issues],
                                elapsed_ms=elapsed,
                                pos=vt.pos,
                            )
                        )
                n_vec = len(content.vector_tables)  # raster tables on the same page are numbered after these
                try:
                    job.page_blocks[pnum] = loader.page_blocks(pnum, content)
                except Exception:  # the Word page text is extra: never lose the tables over it
                    job.page_blocks[pnum] = []
                if content.image is not None and len(content.embedded_text) < 40:
                    raster_pages[pnum] = content.image.rgb  # screenshot page: its free text is OCR'd at the end

                if content.image is None:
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
                    seeded = not decoders
                    if seeded:
                        job.message = f"페이지 {pnum} 표 {tidx+1} 폰트·한글 자동 탐지 중..."
                        decoders.append(_new_decoder(grid, primary_bank))
                        gated = getattr(decoders[0][0], "no_screen_font", False)
                        fresh_detections += primary_bank is None and not gated  # the seed is a full search too
                        if gated:
                            failed.add(0)

                    # Font choice. A font that already fitted a table is tried on the whole table first. Any other
                    # candidate (known fonts, then a fresh detection) is scored on a ~16-cell sample, and only the
                    # winner decodes the full table: on scans or missing fonts nothing fits and full decodes of
                    # every candidate took minutes per page.
                    full_res = None
                    # same gate as the font search, before any known font is tried: no font can draw this table
                    gated = primary_bank is None and not seeded and screen_font_absent(grid)
                    if gated:
                        full_res = _no_font_result(grid)
                    elif cur_dec in good_decoders:
                        full_res = _decode_with(decoders[cur_dec][0], grid)
                    if gated or (full_res is not None and _mostly_verified(full_res[1])):
                        chosen = cur_dec
                    else:
                        sample = _sample_cells(grid)
                        scores: Dict[int, float] = {}
                        order = [i for i in [cur_dec] + list(range(len(decoders))) if i not in failed]
                        for i in dict.fromkeys(order):
                            scores[i] = _sample_fit(decoders[i][0], grid, sample)
                            if scores[i] >= 0.9:
                                break
                        else:
                            best_fit = max(scores.values(), default=0.0)
                            if seeded and best_fit < NO_FONT_BELOW and 0 not in failed:
                                no_fit_search = True  # a real search (not the quick gate) found nothing
                                failed.add(0)
                            # 60-90% fit: quick search over common fonts (seconds); below 60%: search every
                            # installed font (up to a minute), capped per job
                            full = best_fit < FRESH_DETECTION_BELOW
                            allowed = fresh_detections < MAX_FONT_DETECTIONS if full else cur_dec not in quick_confirmed
                            # the seed search just ran on this very table (same input, same answer); and after a
                            # search that found no font at all, more full searches only repeat minutes of failure
                            allowed = allowed and not seeded and not (full and no_fit_search)
                            if primary_bank is None and allowed:
                                fresh_detections += full
                                job.message = f"페이지 {pnum} 표 {tidx+1} 새 폰트 감지 중..."
                                cand = _new_decoder(grid, None, full_search=full)
                                gated = getattr(cand[0], "no_screen_font", False)
                                if gated:
                                    fresh_detections -= full  # the gate answered in a moment: no search spent
                                known = [i for i, (_, n) in enumerate(decoders) if n == cand[1]]
                                if gated:
                                    pass  # a stand-in font: neither a match nor a new candidate
                                elif known:
                                    quick_confirmed.update(known)  # detection agrees with a font we have
                                else:
                                    decoders.append(cand)
                                    scores[len(decoders) - 1] = _sample_fit(cand[0], grid, sample)
                                    if scores[len(decoders) - 1] < NO_FONT_BELOW:
                                        failed.add(len(decoders) - 1)
                                if full and max(scores.values(), default=0.0) < NO_FONT_BELOW and not gated:
                                    no_fit_search = True
                        chosen = max(scores, key=scores.get) if scores else cur_dec
                        # a JPEG ClearType capture fails GDI's strict gates on its noise alone: read it anyway, the
                        # Edge re-draw (luma, guard band) decides (grayscale ones go to the grayscale pass)
                        lossy_ct = content.image.ext in LOSSY_FORMATS and not browser_check.no_fringe(
                            [st.ink_rgb for r in grid.rows for c in r for st in c.lines][:40])
                        no_font = not scores or getattr(decoders[chosen][0], "no_screen_font", False)
                        if scores.get(chosen, 0.0) < NO_FONT_BELOW and (not lossy_ct or no_font):
                            full_res = _no_font_result(grid)  # nothing fits: review, font finder, no full decode
                        elif full_res is None or chosen != cur_dec:
                            full_res = _decode_with(decoders[chosen][0], grid)
                    cur_dec = chosen
                    rows, details, tbl_log = full_res
                    if not gated and cur_dec not in good_decoders and not _verified_count(details):
                        failed.add(cur_dec)  # read a whole table and proved nothing: not tried on later tables
                    if grid.two_col_borderless and _continued_sentences(rows):
                        continue  # body text beside a menu, not a table: left to the page text
                    if _mostly_verified(details):
                        good_decoders.add(cur_dec)
                    if _fit_ratio(details) < FRESH_DETECTION_BELOW:
                        low_fit_tables += 1
                    if line_log is not None:
                        line_log.extend(tbl_log)
                    dec_used, prof_name = decoders[cur_dec]
                    # header names are read once at the end (layout step), after the document's glyphs are learned
                    col_headers = [f"Col_{i + 1}" for i in range(grid.num_cols)]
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
                            table_idx=n_vec + tidx,
                            mode="raster_font_rgb",
                            detected_font=prof_name,
                            columns=col_headers,
                            rows=rows,
                            verified=[[d.verified for d in dr] for dr in details],
                            worst_char_ncc=[[d.worst_char_ncc for d in dr] for dr in details],
                            worst_char_mae=[[d.worst_char_mae for d in dr] for dr in details],
                            reasons=[[list(d.audit_reasons) for d in dr] for dr in details],
                            elapsed_ms=elapsed,
                            page_rgb=content.image.rgb,
                            lossy=browser_check.lossy_tol(content.image.jpeg_quality) if content.image.ext in LOSSY_FORMATS else 0,
                            cell_bboxes=bboxes,
                            obs_canvases=obs_map,
                            recon_canvases=rec_map,
                            grid=grid,
                            decoder=dec_used,
                            font_fit=_fit_ratio(details),
                            no_screen_font=gated or getattr(decoders[cur_dec][0], "no_screen_font", False),
                            pos=_raster_pos(content, grid),
                        )
                    )

                job.done_pages = step_i

        if line_log:
            _recheck_with_document_glyphs(job, line_log)
        _recheck_with_gdi_redraw(job)
        _recheck_with_browser(job)
        _recheck_gray_with_browser(job)
        _demote_close_twins(job)
        for tbl in job.tables:
            for (ri, ci), why in (tbl.grid.review.items() if tbl.grid is not None else ()):
                tbl.verified[ri][ci] = False  # the text may be proven, where it belongs is not
                tbl.reasons[ri][ci] = sorted(set(tbl.reasons[ri][ci]) | {why})
            if tbl.grid is not None and tbl.page_rgb is not None and tbl.decoder is not None and tbl.font_fit >= NO_FONT_BELOW:
                _apply_layout(tbl)
            if tbl.grid is not None and tbl.decoder is not None and tbl.font_fit >= NO_FONT_BELOW and tbl.columns[:1] == ["Col_1"]:
                tbl.columns = _detect_table_columns(tbl.grid, tbl.decoder, None)  # no header found by the layout
        if raster_pages and not job.cancel_event.is_set():
            job.message = "표 바깥 글자 읽는 중..."
            _read_page_text(job, raster_pages, [d for d, _ in decoders])

        total_ne = sum(t.cell_count() for t in job.tables)
        total_aud = sum(t.audit_count() for t in job.tables)
        ver_pct = 100.0 * (total_ne - total_aud) / max(1, total_ne)
        job.status = "done"
        job.message = f"완료 - {len(job.tables)}개 표, {total_ne}셀 (검증 완료 {ver_pct:.1f}%, 검수 필요 {total_aud}셀)"
        if low_fit_tables:
            job.message += (
                f" · 표 {low_fit_tables}개는 맞는 폰트를 찾지 못함 - 문서 폰트가 이 PC에 없으면"
                " '폰트 폴더'에 폰트 파일을 넣고 다시 추출하세요"
            )
    except Exception as e:
        job.status = "error"
        job.error = str(e)
        job.message = f"오류 발생: {e}"


# ------------------------------------------------------------------ Routes
async def homepage(request: Request) -> Response:
    """Small window: drop / paste, progress, Excel로 열기 · 저장."""
    return FileResponse(os.path.join(STATIC_DIR, "simple.html"), media_type="text/html; charset=utf-8")


async def editor_page(request: Request) -> Response:
    """Full editor (cell review, other formats); /editor?job=<id> opens a job started in the small window."""
    return FileResponse(os.path.join(STATIC_DIR, "index.html"), media_type="text/html; charset=utf-8")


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

    temp_dir = tempfile.mkdtemp(prefix=f"fine_ocr_web_{os.getpid()}_")  # pid: see remove_stale_temp_dirs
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
            "pdf_fonts": job.pdf_fonts,
            "has_text": any(job.page_blocks.values()),
            # tables no font could read (pictures scaled into a document, or skipped by a re-check): told, not hidden
            "unread_tables": sum(1 for t in job.tables if t.grid is not None and t.font_fit < NO_FONT_BELOW
                                 and not any(ok and x for r, v in zip(t.rows, t.verified) for x, ok in zip(r, v))),  # text outside tables: Word export works without any table
            "tables": [t.to_summary_dict(i) for i, t in enumerate(job.tables)],
        }
    )


async def api_font_sample(request: Request) -> Response:
    """A few text crops of one table stacked at 2x: for identifying a font this PC lacks (e.g. WhatTheFont)."""
    job = JOBS.get(request.path_params["job_id"])
    tidx = int(request.path_params["tidx"])
    if job is None or not (0 <= tidx < len(job.tables)) or job.tables[tidx].page_rgb is None:
        return Response(status_code=404)
    tbl = job.tables[tidx]
    # one cell per distinct text, longest first: shows the most different glyphs
    first: Dict[str, Tuple[int, int]] = {}
    for ri, r in enumerate(tbl.rows):
        for ci, t in enumerate(r):
            if t and t not in first:
                first[t] = (ri, ci)
    cells = [first[t] for t in sorted(first, key=len, reverse=True)]
    if not cells and tbl.grid is not None:  # no font matched, so no text: take cells that have ink
        cells = [(ri, ci) for ri, row in enumerate(tbl.grid.rows) for ci, c in enumerate(row) if c.lines][:8]
    crops = [c for c in (_text_crop(tbl, ri, ci) for ri, ci in cells[:8]) if c is not None]
    if not crops:
        return Response(status_code=404)
    w = max(c.shape[1] for c in crops)
    bg = np.full((10, w, 3), 255, np.uint8)
    rows = []
    for c in crops:
        pad = np.full((c.shape[0], w - c.shape[1], 3), 255, np.uint8)
        rows += [np.concatenate([c, pad], axis=1), bg]
    im = Image.fromarray(np.concatenate(rows, axis=0))
    im = im.resize((im.width * 2, im.height * 2), Image.NEAREST)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return Response(buf.getvalue(), media_type="image/png")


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

    box = tbl.table_box() if request.query_params.get("crop") == "1" else None
    if box:  # the table only (small window's side panel)
        im = im.crop(tuple(box))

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
        if (obs is None or rec is None) and tbl.decoder is not None and tbl.grid is not None:
            # verified cells keep no canvases (memory): redo the comparison for this one cell on request
            try:
                cell = tbl.grid.rows[ri][ci]
            except IndexError:
                return Response(status_code=404)
            line_res = [tbl.decoder.decode_line_rgb(st.ink_rgb, keep_canvases=True)[0] for st in cell.lines]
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
        # tight crop to the text so the glyphs, not the padding, fill the view
        crop = _text_crop(tbl, ri, ci)
        if crop is None:
            crop = tbl.page_rgb[y0:y1, x0:x1]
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

    # same pixels = same characters: apply the human decision to every pixel-identical review cell
    applied = 0
    sig = _cell_signature(tbl, ri, ci)
    if sig is not None:
        for other in job.tables:
            for r2, vrow in enumerate(other.verified):
                for c2, ok in enumerate(vrow):
                    if not ok and _cell_signature(other, r2, c2) == sig:
                        other.rows[r2][c2] = text
                        other.verified[r2][c2] = True
                        other.reasons[r2][c2] = []
                        applied += 1
    return JSONResponse({"ok": True, "audit_count": tbl.audit_count(), "applied_identical": applied})


async def api_edit_header(request: Request) -> JSONResponse:
    """Column name checked by the user: {table_idx, col, text}. 'A / B' gives each header level its own text
    when the level count matches; otherwise the whole text goes to the lowest header cell."""
    job = JOBS.get(request.path_params["job_id"])
    if job is None:
        return JSONResponse({"error": "Job not found"}, status_code=404)
    body = await request.json()
    tidx, c, text = int(body["table_idx"]), int(body["col"]), str(body["text"])
    if not (0 <= tidx < len(job.tables)):
        return JSONResponse({"error": "Invalid table index"}, status_code=400)
    tbl = job.tables[tidx]
    over = _headers_over(tbl, c)
    if not over:
        return JSONResponse({"error": "머리글이 없는 열"}, status_code=400)
    named = [x for x in over if x["text"]]
    parts = [t.strip() for t in text.split(" / ")]
    if len(over) > 1 and len(parts) == len(named):
        for x, t in zip(named, parts):
            x["text"] = t
    else:
        over[-1]["text"] = text
    for x in over:
        x["verified"] = True
    _column_names(tbl)
    return JSONResponse({"ok": True, "columns": tbl.columns})


async def api_split_cell(request: Request) -> JSONResponse:
    """칸 나누기: {table_idx, row, col, texts: [one per grid cell, row-major]} for a merged data cell."""
    job = JOBS.get(request.path_params["job_id"])
    if job is None:
        return JSONResponse({"error": "Job not found"}, status_code=404)
    body = await request.json()
    tidx = int(body["table_idx"])
    if not (0 <= tidx < len(job.tables)):
        return JSONResponse({"error": "Invalid table index"}, status_code=400)
    tbl = job.tables[tidx]
    if not tbl.split_merged(int(body["row"]), int(body["col"]), [str(t) for t in body["texts"]]):
        return JSONResponse({"error": "병합 셀이 아니거나 칸 수가 맞지 않음"}, status_code=400)
    return JSONResponse({"ok": True, "audit_count": tbl.audit_count()})


def _text_crop(tbl: WebTableData, ri: int, ci: int) -> Optional[np.ndarray]:
    """Cell pixels trimmed to the text (border lines skipped, background = median colour)."""
    if tbl.page_rgb is None or tbl.cell_bboxes is None:
        return None
    try:
        x0, y0, x1, y1 = tbl.cell_bboxes[ri][ci]
    except IndexError:
        return None
    crop = tbl.page_rgb[y0:y1, x0:x1]
    if crop.shape[0] <= 8 or crop.shape[1] <= 8:
        return crop
    inner = crop[3:-3, 3:-3]  # skip the table's own border lines
    bg = np.median(inner.reshape(-1, 3), axis=0)
    ys, xs = np.where(np.abs(inner.astype(np.int16) - bg).sum(axis=2) > 60)
    if not len(xs):
        return None
    return inner[max(0, ys.min() - 4) : ys.max() + 5, max(0, xs.min() - 4) : xs.max() + 5]


def _cell_signature(tbl: WebTableData, ri: int, ci: int) -> Optional[Tuple[Tuple[int, ...], bytes]]:
    crop = _text_crop(tbl, ri, ci)
    if crop is None:
        return None
    return crop.shape, np.ascontiguousarray(crop).tobytes()


async def api_export(request: Request) -> Response:
    job_id = request.path_params["job_id"]
    fmt = request.path_params["fmt"].lower()
    job = JOBS.get(job_id)
    if job is not None and not job.tables and fmt == "docx" and any(job.page_blocks.values()):
        # no table at all (manual, report): the body text and pictures as Word
        out_dir = os.path.join(job.temp_dir, "exports")
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, f"{os.path.splitext(job.filename)[0]}_text.docx")
        _write_docx(path, [], dict(job.page_blocks))
        return FileResponse(path, media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                            filename=os.path.basename(path))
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
    paths = export_results(payload, out_dir, prefix=prefix, page_blocks=job.page_blocks)
    if fmt not in paths:
        return JSONResponse({"error": f"지원하지 않는 포맷: {fmt}"}, status_code=400)

    media_map = {
        "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "csv": "text/csv; charset=utf-8",
        "csv_excel": "text/csv; charset=utf-8",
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
        Route("/editor", editor_page),
        Route("/api/info", api_info),
        Route("/api/extract", api_extract, methods=["POST"]),
        Route("/api/jobs/{job_id}", api_job_status),
        Route("/api/jobs/{job_id}/cancel", api_job_cancel, methods=["POST"]),
        Route("/api/jobs/{job_id}/page_image/{tidx:int}", api_page_image),
        Route("/api/jobs/{job_id}/cell_zoom/{tidx:int}/{row:int}/{col:int}", api_cell_zoom),
        Route("/api/jobs/{job_id}/cell", api_edit_cell, methods=["PATCH"]),
        Route("/api/jobs/{job_id}/split", api_split_cell, methods=["POST"]),
        Route("/api/jobs/{job_id}/header", api_edit_header, methods=["PATCH"]),
        Route("/api/jobs/{job_id}/font_sample/{tidx:int}", api_font_sample),
        Route("/api/jobs/{job_id}/export/{fmt}", api_export),
    ]
)


def _pid_alive(pid: int) -> bool:
    if os.name != "nt":
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False
    import ctypes

    k32 = ctypes.windll.kernel32
    h = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not h:
        return False
    code = ctypes.c_ulong()
    ok = k32.GetExitCodeProcess(h, ctypes.byref(code))
    k32.CloseHandle(h)
    return bool(ok) and code.value == 259  # STILL_ACTIVE


def remove_stale_temp_dirs() -> int:
    """Uploaded file copies and decoder files (document glyphs) of an app run that was killed or crashed: its own
    clean-up never ran. Folders carry the owner's pid; those whose owner is gone (or older unnamed ones) go."""
    import re

    n = 0
    tmp = tempfile.gettempdir()
    for name in os.listdir(tmp):
        m = re.match(r"fine_ocr_(web|dec)_(?:(\d+)_)?", name)
        if not m or not os.path.isdir(os.path.join(tmp, name)):
            continue
        pid = int(m.group(2)) if m.group(2) else None
        if pid is not None and (pid == os.getpid() or _pid_alive(pid)):
            continue
        shutil.rmtree(os.path.join(tmp, name), ignore_errors=True)
        n += 1
    return n


def main() -> None:
    import uvicorn

    remove_stale_temp_dirs()

    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "7860"))
    print(f"fine_ocr Web UI running at http://localhost:{port} (binding {host}:{port})")
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()
