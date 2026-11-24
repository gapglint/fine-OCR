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
ws = openpyxl.load_workbook(paths["xlsx"]).active
assert ws.cell(2, 5).value == UNREAD and ws.cell(2, 5).fill.start_color.rgb.endswith("FFF2CC")
assert UNREAD in open(paths["md"], encoding="utf-8").read()
print("PASS")
