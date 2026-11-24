"""An unverified blank cell (ink no font could read) must be exported as [?], never as an empty cell."""
import csv
import os
import sys
import tempfile

import openpyxl

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fine_ocr.exporter import UNREAD, export_results  # noqa: E402

tables = [{"page": 1, "table_idx": 0, "columns": ["A", "B", "C"], "num_cols": 3, "elapsed_ms": 1.0,
           "rows": [["x", "", ""]], "verified": [[True, True, False]], "worst_char_ncc": [[1.0, 1.0, 0.0]]}]
paths = export_results(tables, tempfile.mkdtemp())
row = list(csv.reader(open(paths["csv"], encoding="utf-8-sig")))[1]
assert row[2:5] == ["x", "", UNREAD], row  # verified blank stays blank, unread blank is marked
wb = openpyxl.load_workbook(paths["xlsx"])
flat = wb["All_Tables"]  # Page, Table, A, B, C ...
assert flat.cell(2, 5).value == UNREAD and flat.cell(2, 5).fill.start_color.rgb.endswith("FFF2CC")
table = wb["P1_T1"]  # header row, then data: A, B, C
assert [table.cell(1, c).value for c in (1, 2, 3)] == ["A", "B", "C"]
assert table.cell(2, 3).value == UNREAD and table.cell(2, 3).fill.start_color.rgb.endswith("FFF2CC")
assert UNREAD in open(paths["md"], encoding="utf-8").read()

# csv: number-looking text exactly as read (text search); csv_excel: ="1.10" so Excel keeps 1.10, 007 as text
nums = [dict(tables[0], rows=[["1.10", "007", "a,b"]], verified=[[True] * 3], worst_char_ncc=[[1.0] * 3])]
paths = export_results(nums, tempfile.mkdtemp())
assert "1,1,1.10,007,\"a,b\"," in open(paths["csv"], encoding="utf-8-sig").read()
row = list(csv.reader(open(paths["csv_excel"], encoding="utf-8-sig")))[1]
assert row[2:5] == ['="1.10"', '="007"', "a,b"], row
print("PASS")

# Word: merged header cells rebuilt with gridSpan / vMerge, review cells shaded, [?] kept
import zipfile  # noqa: E402

layout = {"rows": 3, "cols": 2, "cells": [
    {"r": 0, "c": 0, "rs": 1, "cs": 2, "text": "Group", "verified": True, "header": True},
    {"r": 1, "c": 0, "rs": 2, "cs": 1, "text": "Name", "verified": True, "header": False},
    {"r": 1, "c": 1, "rs": 1, "cs": 1, "text": "", "verified": False, "header": False},
    {"r": 2, "c": 1, "rs": 1, "cs": 1, "text": "2.5", "verified": True, "header": False}]}
paths = export_results([dict(tables[0], layout=layout)], tempfile.mkdtemp())
xml = zipfile.ZipFile(paths["docx"]).read("word/document.xml").decode("utf-8")
assert '<w:gridSpan w:val="2"/>' in xml and '<w:vMerge w:val="restart"/>' in xml and "<w:vMerge/>" in xml, xml
assert UNREAD in xml and 'w:fill="FFF2CC"' in xml and xml.count("<w:tr>") == 3
print("PASS docx")

# Word, whole page: text and a picture outside the table, in page order; unproven text shaded
from fine_ocr.page_text import png_bytes  # noqa: E402
import numpy as np  # noqa: E402

blocks = {1: [{"y": 0.9, "kind": "text", "text": "Footer note", "verified": False, "pt": 9, "bold": False},
              {"y": 0.0, "kind": "text", "text": "Device Table", "verified": True, "pt": 16, "bold": True},
              {"y": 0.5, "kind": "image", "png": png_bytes(np.zeros((4, 6, 3), np.uint8)), "w": 6, "h": 4}],
          2: [{"y": 0.1, "kind": "text", "text": "Text-only page", "verified": True, "pt": 10, "bold": False}]}
paths = export_results([dict(tables[0], layout=layout, pos=(0.05, 0.2, 0.95, 0.4))], tempfile.mkdtemp(), page_blocks=blocks)
z = zipfile.ZipFile(paths["docx"])
xml = z.read("word/document.xml").decode("utf-8")
order = [xml.index(s) for s in ("Device Table", "<w:tbl>", "<w:drawing>", "Footer note", 'w:type="page"', "Text-only page")]
assert order == sorted(order), order
assert xml.count('w:fill="FFF2CC"') >= 2 and "word/media/image1.png" in z.namelist()
assert 'Target="media/image1.png"' in z.read("word/_rels/document.xml.rels").decode()
print("PASS docx page")
