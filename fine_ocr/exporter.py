"""Export extracted tables to JSON, CSV, Excel (.xlsx), and Markdown with Zero-Trust audit metadata."""

from __future__ import annotations

import csv
import json
import os
from typing import Any, Dict, List

import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill

from .grid_detector import STANDARD_COLUMNS


def _columns_for_width(num_cols: int) -> List[str]:
    if num_cols == len(STANDARD_COLUMNS):
        return list(STANDARD_COLUMNS)
    return [f"Col_{i+1}" for i in range(num_cols)]


def _columns_for_page(page_entry: Dict[str, Any]) -> List[str]:
    if page_entry.get("columns"):
        return list(page_entry["columns"])
    return _columns_for_width(page_entry["num_cols"])


UNREAD = "[?]"  # a cell with ink that could not be read: never exported as an innocent-looking blank


def _shown_rows(p: Dict[str, Any]) -> List[List[str]]:
    return [
        [t if (t or ok) else UNREAD for t, ok in zip(row, vrow)] + list(row[len(vrow):])
        for row, vrow in zip(p["rows"], p["verified"])
    ]


def export_results(
    page_results: List[Dict[str, Any]],
    out_dir: str,
    prefix: str = "extracted_tables",
) -> Dict[str, str]:
    """Write extracted tables to JSON, CSV, Excel (.xlsx), and Markdown."""
    os.makedirs(out_dir, exist_ok=True)
    paths: Dict[str, str] = {}

    # 1. JSON
    json_path = os.path.join(out_dir, f"{prefix}.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(page_results, f, ensure_ascii=False, indent=2)
    paths["json"] = json_path

    # 2. CSV (uses first table's column names if uniform, else generic padded)
    csv_path = os.path.join(out_dir, f"{prefix}.csv")
    max_cols = max((len(r) for p in page_results for r in p["rows"]), default=len(STANDARD_COLUMNS))
    col_names = (
        _columns_for_page(page_results[0])
        if page_results and len(_columns_for_page(page_results[0])) == max_cols
        else _columns_for_width(max_cols)
    )
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Page", "Table"] + col_names + ["Verified", "WorstCharNCC", "DetectedFont"])
        for p in page_results:
            pnum = p["page"]
            tidx = p.get("table_idx", 0) + 1
            for row, vrow, nrow in zip(_shown_rows(p), p["verified"], p["worst_char_ncc"]):
                padded = list(row) + [""] * (max_cols - len(row))
                all_ok = all(vrow) if vrow else True
                min_ncc = min(nrow) if nrow else 1.0
                writer.writerow(
                    [pnum, tidx] + padded + ["VERIFIED_EXACT" if all_ok else "AUDIT", f"{min_ncc:.4f}", p.get("detected_font", "")]
                )
    paths["csv"] = csv_path

    # 3. Excel (.xlsx) with separate sheets if heterogeneous schemas exist, plus unified main sheet
    xlsx_path = os.path.join(out_dir, f"{prefix}.xlsx")
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Extracted_Tables"

    hdr_fill = PatternFill(start_color="E5E5E5", end_color="E5E5E5", fill_type="solid")
    hdr_font = Font(name="Arial", size=10, bold=True)
    body_font = Font(name="Arial", size=10)
    warn_fill = PatternFill(start_color="FFF2CC", end_color="FFF2CC", fill_type="solid")
    ok_fill = PatternFill(start_color="E8F5E9", end_color="E8F5E9", fill_type="solid")
    align_wrap = Alignment(vertical="center", wrap_text=True)

    headers = ["Page", "Table"] + col_names + ["Verified", "WorstCharNCC", "DetectedFont"]
    ws.append(headers)
    for col_idx in range(1, len(headers) + 1):
        cell = ws.cell(row=1, column=col_idx)
        cell.fill = hdr_fill
        cell.font = hdr_font
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    cur_row = 2
    for p in page_results:
        pnum = p["page"]
        tidx = p.get("table_idx", 0) + 1
        for row, vrow, nrow in zip(_shown_rows(p), p["verified"], p["worst_char_ncc"]):
            padded = list(row) + [""] * (max_cols - len(row))
            all_ok = all(vrow) if vrow else True
            min_ncc = min(nrow) if nrow else 1.0
            status = "VERIFIED_EXACT" if all_ok else "AUDIT"
            ws.append([pnum, tidx] + padded + [status, round(min_ncc, 4), p.get("detected_font", "")])
            for c_idx in range(1, len(headers) + 1):
                cell = ws.cell(row=cur_row, column=c_idx)
                cell.font = body_font
                cell.alignment = align_wrap
                if 3 <= c_idx <= 2 + len(vrow):
                    if not vrow[c_idx - 3]:
                        cell.fill = warn_fill
                elif c_idx == 3 + max_cols:
                    cell.fill = ok_fill if all_ok else warn_fill
            cur_row += 1

    widths = [7, 7, 12, 26, 22, 36, 10, 11, 11, 11, 11, 13, 15, 13, 22]
    for i, w in enumerate(widths[: len(headers)], start=1):
        ws.column_dimensions[openpyxl.utils.get_column_letter(i)].width = w
    ws.freeze_panes = "A2"
    wb.save(xlsx_path)
    paths["xlsx"] = xlsx_path

    # 4. Markdown (each table uses its own exact detected column headers!)
    md_path = os.path.join(out_dir, f"{prefix}.md")
    lines: List[str] = ["# Extracted Tables\n"]
    for p in page_results:
        pnum = p["page"]
        tidx = p.get("table_idx", 0) + 1
        c_names = _columns_for_page(p)
        lines.append(
            f"## Page {pnum} Table {tidx} ({len(p['rows'])} rows, {p['elapsed_ms']:.1f} ms, {p.get('detected_font', '')})\n"
        )
        lines.append("| " + " | ".join(c_names) + " |")
        lines.append("| " + " | ".join(["---"] * len(c_names)) + " |")
        for row in _shown_rows(p):
            escaped = [cell.replace("|", "\\|").replace("\n", "<br>") for cell in row]
            lines.append("| " + " | ".join(escaped) + " |")
        lines.append("")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    paths["md"] = md_path

    return paths
