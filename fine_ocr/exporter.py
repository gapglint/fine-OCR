"""Export extracted tables to JSON, CSV, Excel (.xlsx), and Markdown with Zero-Trust audit metadata."""

from __future__ import annotations

import csv
import json
import os
from typing import Any, Dict, List

import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill

def _columns_for_width(num_cols: int) -> List[str]:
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


def _layout_cells(p: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Cells to place on a table sheet: the recovered layout, or header row + data rows when there is none."""
    if p.get("layout"):
        return p["layout"]["cells"]
    cells = [{"r": 0, "c": c, "rs": 1, "cs": 1, "text": t, "verified": True, "header": True}
             for c, t in enumerate(_columns_for_page(p))]
    for r, (row, vrow) in enumerate(zip(_shown_rows(p), p["verified"]), start=1):
        cells += [{"r": r, "c": c, "rs": 1, "cs": 1, "text": t, "verified": ok, "header": False}
                  for c, (t, ok) in enumerate(zip(row, vrow))]
    return cells


def _write_table_sheet(ws, p, hdr_fill, hdr_font, body_font, warn_fill) -> None:
    wrap = Alignment(vertical="center", wrap_text=True)
    widths: Dict[int, int] = {}
    for cell in _layout_cells(p):
        text = cell["text"] or ("" if cell["verified"] else UNREAD)
        r, c = cell["r"] + 1, cell["c"] + 1
        x = ws.cell(row=r, column=c, value=text)
        x.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True) if cell["header"] else wrap
        x.font = hdr_font if cell["header"] else body_font
        if not cell["verified"]:
            x.fill = warn_fill
        elif cell["header"]:
            x.fill = hdr_fill
        if cell["rs"] > 1 or cell["cs"] > 1:
            ws.merge_cells(start_row=r, start_column=c, end_row=r + cell["rs"] - 1, end_column=c + cell["cs"] - 1)
        if cell["cs"] == 1:
            longest = max((len(s) for s in text.split("\n")), default=0)
            widths[c] = max(widths.get(c, 8), min(40, longest + 2))
    for c, w in widths.items():
        ws.column_dimensions[openpyxl.utils.get_column_letter(c)].width = w


def _docx_table(p: Dict[str, Any]) -> str:
    """One table as WordprocessingML: merged cells via gridSpan / vMerge, header shading, review cells yellow."""
    from xml.sax.saxutils import escape

    cells = _layout_cells(p)
    nrows = max(c["r"] + c["rs"] for c in cells) if cells else 0
    ncols = max(c["c"] + c["cs"] for c in cells) if cells else 0
    cover = {}  # (r, c) -> region whose left column is c
    for cell in cells:
        for r in range(cell["r"], cell["r"] + cell["rs"]):
            cover[(r, cell["c"])] = cell
    # column widths in the original's proportions, scaled to the landscape page (15000 twips usable)
    px = (p.get("layout") or {}).get("col_px") or [1] * ncols
    tw = [max(300, int(15000 * w / max(1, sum(px)))) for w in px]
    out = ['<w:tbl><w:tblPr><w:tblStyle w:val="TableGrid"/><w:tblW w:w="0" w:type="auto"/><w:tblLayout w:type="fixed"/><w:tblBorders>'
           + "".join(f'<w:{s} w:val="single" w:sz="4" w:color="000000"/>' for s in ("top", "left", "bottom", "right", "insideH", "insideV"))
           + "</w:tblBorders></w:tblPr><w:tblGrid>" + "".join(f'<w:gridCol w:w="{w}"/>' for w in tw) + "</w:tblGrid>"]
    for r in range(nrows):
        out.append("<w:tr>")
        c = 0
        while c < ncols:
            cell = cover.get((r, c))
            if cell is None:  # hole in the layout: keep the grid rectangular
                out.append("<w:tc><w:p/></w:tc>")
                c += 1
                continue
            props = [f'<w:tcW w:w="{sum(tw[c:c + cell["cs"]])}" w:type="dxa"/>']
            if cell["cs"] > 1:
                props.append(f'<w:gridSpan w:val="{cell["cs"]}"/>')
            if cell["rs"] > 1:
                props.append('<w:vMerge w:val="restart"/>' if r == cell["r"] else "<w:vMerge/>")
            fill = "FFF2CC" if not cell["verified"] else ("E5E5E5" if cell["header"] else None)
            if fill:
                props.append(f'<w:shd w:val="clear" w:color="auto" w:fill="{fill}"/>')
            text = "" if r != cell["r"] else (cell["text"] or ("" if cell["verified"] else UNREAD))
            bold = "<w:rPr><w:b/></w:rPr>" if cell["header"] else ""
            runs = "<w:r>" + bold + "<w:br/>".join(f'<w:t xml:space="preserve">{escape(s)}</w:t>' for s in text.split("\n")) + "</w:r>"
            jc = '<w:pPr><w:jc w:val="center"/></w:pPr>' if cell["header"] else ""
            out.append(f"<w:tc><w:tcPr>{''.join(props)}</w:tcPr><w:p>{jc}{runs if text else ''}</w:p></w:tc>")
            c += cell["cs"]
        out.append("</w:tr>")
    out.append("</w:tbl>")
    return "".join(out)


def _docx_paragraph(b: Dict[str, Any]) -> str:
    """A text block; text the pixels did not prove is shaded like a review cell."""
    from xml.sax.saxutils import escape

    rpr = ("<w:b/>" if b.get("bold") else "") + f'<w:sz w:val="{int(round(2 * b.get("pt", 10)))}"/>'
    if not b.get("verified", True):
        rpr += '<w:shd w:val="clear" w:color="auto" w:fill="FFF2CC"/>'
    return (f'<w:p><w:pPr><w:spacing w:before="0" w:after="60" w:line="240" w:lineRule="auto"/></w:pPr>'
            f'<w:r><w:rPr>{rpr}</w:rPr><w:t xml:space="preserve">{escape(b["text"])}</w:t></w:r></w:p>')


def _docx_picture(n: int, w_px: int, h_px: int) -> str:
    emu = 9525  # per pixel at 96 dpi
    scale = min(1.0, 15000 * 635 / max(1, w_px * emu))  # fit the usable page width
    cx, cy = int(w_px * emu * scale), int(h_px * emu * scale)
    return (f'<w:p><w:r><w:drawing><wp:inline><wp:extent cx="{cx}" cy="{cy}"/><wp:docPr id="{n}" name="Picture {n}"/>'
            '<a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
            '<a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
            '<pic:pic xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">'
            f'<pic:nvPicPr><pic:cNvPr id="{n}" name="image{n}.png"/><pic:cNvPicPr/></pic:nvPicPr>'
            f'<pic:blipFill><a:blip r:embed="rImg{n}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
            f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
            '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic></a:graphicData></a:graphic>'
            "</wp:inline></w:drawing></w:r></w:p>")


def _write_docx(path: str, page_results: List[Dict[str, Any]], page_blocks: Dict[int, List[dict]] = None) -> None:
    """Minimal .docx (no python-docx/lxml dependency). With page_blocks (text and pictures outside the tables)
    each page is rebuilt top to bottom; without, a heading and the rebuilt table per extracted table."""
    import zipfile
    from xml.sax.saxutils import escape

    from .page_text import reading_order

    body, media = [], []
    if page_blocks is None:
        for p in page_results:
            title = f"Page {p['page']} · Table {p.get('table_idx', 0) + 1}"
            body.append(f'<w:p><w:pPr><w:spacing w:before="240"/></w:pPr><w:r><w:rPr><w:b/><w:sz w:val="26"/></w:rPr>'
                        f"<w:t>{escape(title)}</w:t></w:r></w:p>")
            body.append(_docx_table(p))
            body.append("<w:p/>")
    else:
        pages = sorted({p["page"] for p in page_results} | set(page_blocks))
        for i, pn in enumerate(pages):
            if i:
                body.append('<w:p><w:r><w:br w:type="page"/></w:r></w:p>')
            items = [{"kind": "table", "x0": x0, "y": y0, "x1": x1, "y1": y1, "table": p}
                     for p in page_results if p["page"] == pn for x0, y0, x1, y1 in [p.get("pos") or (0, 0, 1, 0)]]
            for it in reading_order(items + list(page_blocks.get(pn, []))):
                if it["kind"] == "table":
                    body.append(_docx_table(it["table"]))
                    body.append("<w:p/>")
                elif it["kind"] == "text":
                    body.append(_docx_paragraph(it))
                else:
                    media.append(it["png"])
                    body.append(_docx_picture(len(media), it["w"], it["h"]))
    ns = ('xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
          'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
          'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"')
    document = (f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:document {ns}><w:body>{"".join(body)}'
                '<w:sectPr><w:pgSz w:w="16838" w:h="11906" w:orient="landscape"/>'
                '<w:pgMar w:top="720" w:right="720" w:bottom="720" w:left="720"/></w:sectPr></w:body></w:document>')
    rels = "".join(
        f'<Relationship Id="rImg{n}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/image{n}.png"/>'
        for n in range(1, len(media) + 1))
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml",
                   '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
                   '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
                   '<Default Extension="xml" ContentType="application/xml"/><Default Extension="png" ContentType="image/png"/>'
                   '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/></Types>')
        z.writestr("_rels/.rels",
                   '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                   '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/></Relationships>')
        z.writestr("word/_rels/document.xml.rels",
                   '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                   f"{rels}</Relationships>")
        z.writestr("word/document.xml", document)
        for n, png in enumerate(media, 1):
            z.writestr(f"word/media/image{n}.png", png)


def _excel_text(value: str) -> str:
    """Excel opens a CSV cell like 1.10, 007 or 1-2 as a number or date (1.1, 7, a date); ="1.10" keeps it text.
    Excel caps such a literal at 255 characters, and a line break cannot go in one: those cells stay plain."""
    s = str(value)
    if any(ch.isdigit() for ch in s) and len(s) <= 255 and "\n" not in s:
        return '="' + s.replace('"', '""') + '"'
    return s


def export_results(
    page_results: List[Dict[str, Any]],
    out_dir: str,
    prefix: str = "extracted_tables",
    page_blocks: Dict[int, List[dict]] = None,
) -> Dict[str, str]:
    """Write extracted tables to JSON, CSV, Excel (.xlsx), Word and Markdown. page_blocks: text and pictures
    outside the tables per page (page_text), so the Word file rebuilds whole pages."""
    os.makedirs(out_dir, exist_ok=True)
    paths: Dict[str, str] = {}

    # 1. JSON
    json_path = os.path.join(out_dir, f"{prefix}.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(page_results, f, ensure_ascii=False, indent=2)
    paths["json"] = json_path

    # 2. CSV (uses first table's column names if uniform, else generic padded)
    csv_path = os.path.join(out_dir, f"{prefix}.csv")
    max_cols = max((len(r) for p in page_results for r in p["rows"]), default=1)
    col_names = (
        _columns_for_page(page_results[0])
        if page_results and len(_columns_for_page(page_results[0])) == max_cols
        else _columns_for_width(max_cols)
    )
    # csv: values exactly as read (for text search); csv_excel: number-looking cells as ="1.10" so Excel shows them as text
    for key, path, cell in (("csv", csv_path, str), ("csv_excel", os.path.join(out_dir, f"{prefix}_excel.csv"), _excel_text)):
        with open(path, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Page", "Table"] + [cell(c) for c in col_names] + ["Verified", "WorstCharNCC", "DetectedFont"])
            for p in page_results:
                pnum = p["page"]
                tidx = p.get("table_idx", 0) + 1
                for row, vrow, nrow in zip(_shown_rows(p), p["verified"], p["worst_char_ncc"]):
                    padded = list(row) + [""] * (max_cols - len(row))
                    all_ok = all(vrow) if vrow else True
                    min_ncc = min(nrow) if nrow else 1.0
                    writer.writerow(
                        [pnum, tidx] + [cell(c) for c in padded]
                        + ["VERIFIED_EXACT" if all_ok else "AUDIT", f"{min_ncc:.4f}", p.get("detected_font", "")]
                    )
        paths[key] = path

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
    ws.title = "All_Tables"
    # one sheet per table, laid out like the original (header levels, merged cells), before the flat sheet
    for i, p in enumerate(page_results):
        _write_table_sheet(wb.create_sheet(f"P{p['page']}_T{p.get('table_idx', 0) + 1}"[:31], index=i), p,
                           hdr_fill, hdr_font, body_font, warn_fill)
    wb.active = 0
    wb.save(xlsx_path)

    # Word: the same rebuilt tables
    docx_path = os.path.join(out_dir, f"{prefix}.docx")
    _write_docx(docx_path, page_results, page_blocks)
    paths["docx"] = docx_path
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
