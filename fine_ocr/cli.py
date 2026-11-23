"""Zero-Config CLI for non-AI, multi-font, Korean+English, Zero-Error table extraction."""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple

from .auditor import AuditItem, write_audit_report
from .exporter import export_results
from .font_detector import auto_detect_font, build_auto_decoder_for_grid
from .glyph_bank import GlyphBank, MultiFontBank
from .grid_detector import detect_table, detect_tables
from .line_decoder import LineDecoder, MultiFontDecoder
from .pdf_loader import PDFImageLoader, unmapped_text_reason


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[-1]


def cmd_calibrate(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    with open(args.gt, "r", encoding="utf-8") as f:
        gt_data = json.load(f)

    font_face = args.font
    font_height = args.font_height
    weight = args.weight

    # Auto-detect font/size/weight from GT if not explicitly specified!
    if font_face is None or font_height is None:
        with PDFImageLoader(args.pdf) as loader:
            p0 = gt_data["pages"][0]
            pimg = loader.get_page_image(int(p0["page"]))
            assert pimg is not None
            grid0 = detect_table(pimg.rgb)
            gt_pairs = []
            for row_cells, row_gt in zip(grid0.rows, p0["rows"]):
                for cell, gtxt in zip(row_cells, row_gt):
                    gtxt = gtxt.strip()
                    if gtxt and "\n" not in gtxt and len(cell.lines) == 1 and len(gtxt) >= 6:
                        gt_pairs.append((cell.lines[0], gtxt))
                    if len(gt_pairs) >= 6:
                        break
                if len(gt_pairs) >= 6:
                    break
            prof = auto_detect_font(grid0, gt_samples=gt_pairs)
            font_face = font_face or prof.font_face
            font_height = font_height or prof.font_height
            weight = weight if weight is not None else prof.weight
            print(
                f"[Auto-Font] Detected {font_face} w={weight} h={font_height} "
                f"(tier={prof.tier_used}, RGB_NCC={prof.score_ncc:.4f}, MAE={prof.score_mae:.4f})"
            )

    weight = weight if weight is not None else 400
    bank = GlyphBank.from_windows_gdi(
        font_face=font_face,
        font_height=font_height,
        weight=weight,
        quality=6,
    )
    print(f"[GDI] Synthesized {len(bank.templates)} 3-channel ClearType RGB templates ({bank.profile_name}, space_w={bank.space_width}px)")
    stats = bank.calibrate_from_ground_truth(args.pdf, args.gt)
    total_phases = sum(1 + len(t.extra_phases) for t in bank.templates.values() if t.source == "calibrated")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    bank.save(args.out)
    elapsed = (time.perf_counter() - t0) * 1000.0
    print(
        f"[Calibrated] Harvested {len(stats)} unique chars ({sum(stats.values())} instances, "
        f"{total_phases} subpixel phase clusters) in {elapsed:.1f} ms"
    )
    print(f"[Saved] {args.out}")


def _detect_table_columns(grid, decoder: MultiFontDecoder, rgb) -> List[str]:
    """Detect actual column header labels from header rows (distinguishing '+25 PAT' vs '-40 +125', P02 headers, etc.)."""
    from .grid_detector import STANDARD_COLUMNS

    if grid.num_cols == 10 and grid.header_rows:
        # Check whether columns 8-9 header is '-40 +125' (light gray bg ~229) vs '+25 PAT' (dark gray bg ~128)
        hdr_cell = grid.header_rows[0][7]
        # Sample middle band of header cell (where '+25 PAT' or '-40 +125' sits)
        ch, cw, _ = hdr_cell.rgb.shape
        mid_band = hdr_cell.rgb[ch // 3 : (2 * ch) // 3, 2:-2, :].mean(axis=2)
        if float(mid_band.mean()) > 195.0:
            cols = list(STANDARD_COLUMNS)
            cols[7] = "-40 +125 Min"
            cols[8] = "-40 +125 Max"
            return cols
        return list(STANDARD_COLUMNS)

    if grid.header_rows:
        hdr_texts: List[str] = []
        for cell in grid.header_rows[0]:
            if cell.lines:
                parts = []
                for st in cell.lines:
                    res, _ = decoder.decode_line_rgb(st.ink_rgb)
                    if res.text:
                        parts.append(res.text)
                hdr_texts.append(" ".join(parts) if parts else f"Col_{cell.col_idx + 1}")
            else:
                hdr_texts.append(f"Col_{cell.col_idx + 1}")
        if any(not h.startswith("Col_") for h in hdr_texts):
            return hdr_texts

    return [f"Col_{i+1}" for i in range(grid.num_cols)]


def cmd_extract(args: argparse.Namespace) -> None:
    """Zero-config or bank-assisted extraction with automatic vector/raster routing & Zero-Trust Audit."""
    primary_bank: Optional[GlyphBank] = None
    if args.bank and os.path.exists(args.bank):
        mb = MultiFontBank.load(args.bank)
        primary_bank = mb.primary
        print(f"[Bank] Loaded calibrated bank: {primary_bank.profile_name}")

    results: List[Dict[str, Any]] = []
    audit_items: List[AuditItem] = []
    total_nonempty = 0
    cached_decoder: Optional[MultiFontDecoder] = None
    cached_profile_name: str = ""

    t_total0 = time.perf_counter()

    with PDFImageLoader(args.input) as loader:
        if args.pages == "main":
            page_nums = loader.list_main_table_pages()
        elif args.pages == "all":
            page_nums = list(range(1, loader.num_pages + 1))
        else:
            page_nums = [int(x.strip()) for x in args.pages.split(",") if x.strip()]

        for pnum in page_nums:
            tp0 = time.perf_counter()
            content = loader.get_page_content(pnum)

            # Fast path: Vector embedded-text PDF! (100% exact, zero OCR needed)
            if content.vector_tables:
                for tidx, vt in enumerate(content.vector_tables):
                    elapsed_ms = (time.perf_counter() - tp0) * 1000.0
                    nrows = len(vt.rows)
                    ncols = max((len(r) for r in vt.rows), default=0)
                    for r in vt.rows:
                        total_nonempty += sum(1 for c in r if c.strip())
                    results.append(
                        {
                            "page": pnum,
                            "table_idx": tidx,
                            "mode": "vector",
                            "detected_font": "PDF_VECTOR_TEXT",
                            "num_rows": nrows,
                            "num_cols": ncols,
                            "elapsed_ms": round(elapsed_ms, 2),
                            "rows": vt.rows,
                            "verified": [[unmapped_text_reason(c) is None for c in r] for r in vt.rows],
                            "worst_char_ncc": [[1.0] * len(r) for r in vt.rows],
                            "worst_char_mae": [[0.0] * len(r) for r in vt.rows],
                        }
                    )
            # a page may also hold a large image (table screenshot) next to its text tables
            if content.image is None:
                continue

            try:
                tables = detect_tables(content.image.rgb)
            except ValueError:
                continue

            for tidx, grid in enumerate(tables):
                t_tbl0 = time.perf_counter()
                # If a page's font/size differs from the cached decoder (e.g. P68 Calibri Excel vs P04 Arial),
                # auto-detect per table when no fixed bank is forced or when table height differs markedly!
                use_dec = cached_decoder
                use_prof_name = cached_profile_name
                if use_dec is None:
                    use_dec, prof = build_auto_decoder_for_grid(
                        grid,
                        primary_bank=primary_bank,
                        require_calibrated=args.strict_calibrated,
                    )
                    use_prof_name = (
                        f"{prof.font_face} {'Bold' if prof.weight >= 600 else 'Regular'} "
                        f"({abs(prof.font_height)}px){' +KR' if prof.has_hangul else ''}"
                    )
                    cached_decoder = use_dec
                    cached_profile_name = use_prof_name
                    if primary_bank is None:
                        print(
                            f"[Auto-Font] Page {pnum} Table {tidx+1}: {use_prof_name} "
                            f"(tier={prof.tier_used}, ncc={prof.score_ncc:.4f})"
                        )

                col_headers = _detect_table_columns(grid, use_dec, content.image.rgb)
                rows, details = use_dec.decode_table(grid, keep_audit_canvases=True)
                elapsed_ms = (time.perf_counter() - t_tbl0) * 1000.0

                v_matrix = [[d.verified for d in drow] for drow in details]
                n_matrix = [[round(d.worst_char_ncc, 4) for d in drow] for drow in details]
                m_matrix = [[round(d.worst_char_mae, 4) for d in drow] for drow in details]

                for ri, (cell_row, d_row) in enumerate(zip(grid.rows, details)):
                    for ci, (cell, d) in enumerate(zip(cell_row, d_row)):
                        if d.text or not cell.is_empty:
                            total_nonempty += 1
                            if not d.verified:
                                audit_items.append(
                                    AuditItem(
                                        page=pnum,
                                        table_idx=tidx,
                                        row=ri + 1,
                                        col=ci + 1,
                                        decoded_text=d.text,
                                        font_profile=d.font_profile,
                                        worst_char_ncc=d.worst_char_ncc,
                                        worst_char_mae=d.worst_char_mae,
                                        max_unexplained_ink=d.max_unexplained_ink,
                                        reasons=d.audit_reasons,
                                        orig_cell_rgb=cell.rgb,
                                        obs_canvas_rgb=d.obs_canvas_rgb,
                                        recon_canvas_rgb=d.recon_canvas_rgb,
                                    )
                                )

                results.append(
                    {
                        "page": pnum,
                        "table_idx": len(content.vector_tables) + tidx,
                        "mode": "raster_font_rgb",
                        "detected_font": use_prof_name,
                        "columns": col_headers,
                        "num_rows": grid.num_data_rows,
                        "num_cols": grid.num_cols,
                        "elapsed_ms": round(elapsed_ms, 2),
                        "rows": rows,
                        "verified": v_matrix,
                        "worst_char_ncc": n_matrix,
                        "worst_char_mae": m_matrix,
                    }
                )

    total_ms = (time.perf_counter() - t_total0) * 1000.0
    paths = export_results(results, args.out, prefix=args.prefix)
    audit_paths = write_audit_report(audit_items, total_nonempty, args.out, prefix=f"{args.prefix}_audit")

    verified_cnt = total_nonempty - len(audit_items)
    verified_pct = 100.0 * verified_cnt / max(1, total_nonempty)
    avg_ms = total_ms / max(1, len(results))
    print(f"[Extract] {len(results)} tables decoded in {total_ms:.1f} ms (avg {avg_ms:.1f} ms/table)")
    print(
        f"[Zero-Trust] VERIFIED_EXACT: {verified_cnt}/{total_nonempty} ({verified_pct:.2f}%) | "
        f"AUDIT_QUEUE: {len(audit_items)}"
    )
    for it in audit_items[:20]:
        print(
            f"  AUDIT P{it.page:02d} T{it.table_idx+1} R{it.row:02d} C{it.col:02d} "
            f"(ncc={it.worst_char_ncc:.3f}, mae={it.worst_char_mae:.3f}, {it.reasons}): {it.decoded_text!r}"
        )
    for k, v in paths.items():
        print(f"  -> {k.upper()}: {v}")
    print(f"  -> AUDIT HTML: {audit_paths['html']}")


def cmd_evaluate(args: argparse.Namespace) -> None:
    primary_bank = MultiFontBank.load(args.bank).primary if args.bank else None

    with open(args.gt, "r", encoding="utf-8") as f:
        gt_data = json.load(f)

    total_cells = 0
    exact_cells = 0
    total_chars = 0
    total_edits = 0
    total_ms = 0.0
    total_audit = 0
    mismatches: List[Tuple[int, int, int, str, str, float, bool]] = []
    cached_decoder: Optional[MultiFontDecoder] = None

    with PDFImageLoader(args.pdf) as loader:
        for p_entry in gt_data["pages"]:
            pnum = int(p_entry["page"])
            gt_rows = p_entry["rows"]
            t0 = time.perf_counter()
            pimg = loader.get_page_image(pnum)
            assert pimg is not None
            grid = detect_table(pimg.rgb)
            if cached_decoder is None:
                cached_decoder, _ = build_auto_decoder_for_grid(
                    grid, primary_bank=primary_bank, require_calibrated=args.strict_calibrated
                )
            pred_rows, details = cached_decoder.decode_table(grid)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            total_ms += elapsed_ms

            p_cells = 0
            p_exact = 0
            p_chars = 0
            p_edits = 0
            p_audit = 0

            if len(pred_rows) != len(gt_rows):
                print(f"  [WARN] P{pnum:02d}: row count mismatch pred={len(pred_rows)} vs gt={len(gt_rows)}")

            for ri, (pr, gr, dr) in enumerate(zip(pred_rows, gt_rows, details)):
                for ci, (pt, gt, det) in enumerate(zip(pr, gr, dr)):
                    pt_n = pt.strip()
                    gt_n = gt.strip()
                    p_cells += 1
                    total_cells += 1
                    if not det.verified:
                        p_audit += 1
                        total_audit += 1
                    if pt_n == gt_n:
                        p_exact += 1
                        exact_cells += 1
                    else:
                        mismatches.append((pnum, ri, ci, gt_n, pt_n, det.worst_char_ncc, det.verified))
                    ed = _levenshtein(pt_n, gt_n)
                    p_edits += ed
                    total_edits += ed
                    p_chars += len(gt_n)
                    total_chars += len(gt_n)

            p_cer = 100.0 * p_edits / max(1, p_chars)
            p_acc = 100.0 * p_exact / max(1, p_cells)
            print(
                f"Page {pnum:02d}: cell_acc={p_exact}/{p_cells} ({p_acc:.2f}%), "
                f"CER={p_edits}/{p_chars} ({p_cer:.3f}%), audit={p_audit}, time={elapsed_ms:.1f} ms"
            )

    cer = 100.0 * total_edits / max(1, total_chars)
    acc = 100.0 * exact_cells / max(1, total_cells)
    avg_ms = total_ms / max(1, len(gt_data["pages"]))
    silent_errors = sum(1 for m in mismatches if m[6])
    print("-" * 78)
    print(
        f"OVERALL: cell_acc={exact_cells}/{total_cells} ({acc:.2f}%), "
        f"CER={total_edits}/{total_chars} ({cer:.3f}%), "
        f"audit_flagged={total_audit}, silent_errors={silent_errors}, avg_time={avg_ms:.1f} ms/page"
    )
    if mismatches:
        print(f"\nMismatches ({len(mismatches)}):")
        for pnum, ri, ci, gt_n, pt_n, wncc, ver in mismatches[:40]:
            tag = "SILENT!" if ver else "CAUGHT_BY_AUDIT"
            print(f"  [{tag}] P{pnum:02d} R{ri+1:02d} C{ci+1:02d} (worst_ncc={wncc:.3f}): GT={gt_n!r}  !=  PRED={pt_n!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-Config Non-AI Font-Exact Table OCR (Eng + Kor, Zero-Error)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_cal = sub.add_parser("calibrate", help="Build 3-channel ClearType RGB glyph bank (auto-detects font if omitted)")
    p_cal.add_argument("--pdf", required=True)
    p_cal.add_argument("--gt", required=True)
    p_cal.add_argument("--out", default="data/glyph_bank_v2.npz")
    p_cal.add_argument("--font", default=None)
    p_cal.add_argument("--font-height", type=int, default=None)
    p_cal.add_argument("--weight", type=int, default=None)
    p_cal.set_defaults(func=cmd_calibrate)

    p_ext = sub.add_parser("extract", help="Extract tables automatically from ANY PDF or image (Zero-Config!)")
    p_ext.add_argument("input", help="Path to PDF or image (.png/.jpg)")
    p_ext.add_argument("--bank", default=None, help="Optional calibrated glyph bank .npz (omit for full Zero-Shot!)")
    p_ext.add_argument("--pages", default="all", help="'all', 'main', or comma-separated 1-based page numbers")
    p_ext.add_argument("--out", default="output")
    p_ext.add_argument("--prefix", default="extracted_tables")
    p_ext.add_argument("--strict-calibrated", action="store_true", help="Flag any uncalibrated synthetic GDI char in AUDIT_QUEUE")
    p_ext.set_defaults(func=cmd_extract)

    p_eval = sub.add_parser("evaluate", help="Evaluate against a Ground Truth JSON")
    p_eval.add_argument("--pdf", required=True)
    p_eval.add_argument("--gt", required=True)
    p_eval.add_argument("--bank", default=None)
    p_eval.add_argument("--strict-calibrated", action="store_true")
    p_eval.set_defaults(func=cmd_evaluate)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
