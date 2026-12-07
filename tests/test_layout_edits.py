"""Edits in the app reach the export: cell fixes, 칸 나누기 (split a merged cell), column names."""

import os
import sys
import tempfile

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import openpyxl

from fine_ocr.exporter import export_results
from fine_ocr.web import WebTableData, _column_names, _headers_over


def make_table() -> WebTableData:
    # header "A | B | C" over one data row whose B and C were read as one merged cell "21"
    rows = [["x", "21", ""]]
    t = WebTableData(page=1, table_idx=0, mode="auto", detected_font="", columns=[], rows=rows,
                     verified=[[True, False, True]], worst_char_ncc=[[1.0] * 3], worst_char_mae=[[0.0] * 3],
                     reasons=[[[], ["merged"], []]], elapsed_ms=0.0,
                     cell_bboxes=[[[0, 10, 10, 20], [10, 10, 30, 20], [20, 10, 30, 20]]])
    t.layout = {"rows": 2, "cols": 3, "col_px": [10, 10, 10], "cells": [
        {"r": 0, "c": 0, "rs": 1, "cs": 1, "text": "A", "verified": True, "header": True},
        {"r": 0, "c": 1, "rs": 1, "cs": 1, "text": "B", "verified": False, "header": True},
        {"r": 0, "c": 2, "rs": 1, "cs": 1, "text": "C", "verified": True, "header": True},
        {"r": 1, "c": 0, "rs": 1, "cs": 1, "text": "x", "verified": True, "header": False, "drs": [0]},
        {"r": 1, "c": 1, "rs": 1, "cs": 2, "text": "21", "verified": False, "header": False, "drs": [0],
         "boxes": [[10, 10, 20, 20], [20, 10, 30, 20]]},
    ]}
    _column_names(t)
    return t


def xlsx_values(t: WebTableData):
    with tempfile.TemporaryDirectory() as d:
        wb = openpyxl.load_workbook(export_results([t.to_export_dict()], d)["xlsx"])
        ws = wb.worksheets[0]
        vals = [[c.value for c in row] for row in ws.iter_rows()]
        merged = [str(m) for m in ws.merged_cells.ranges]
        wb.close()
    return vals, merged


def main() -> None:
    t = make_table()
    assert t.columns == ["A", "B [?]", "C"], t.columns

    # a fixed value lands in the export (it used to keep the first reading)
    t.rows[0][0] = "y"
    vals, merged = xlsx_values(t)
    assert vals[1][0] == "y", vals
    assert merged == ["B2:C2"], merged

    # 칸 나누기: wrong count refused, right count gives two plain cells
    assert not t.split_merged(0, 1, ["only one"])
    assert t.split_merged(0, 1, ["", "21"])
    assert t.rows[0] == ["y", "", "21"] and all(t.verified[0]), (t.rows, t.verified)
    assert t.cell_bboxes[0][1:] == [[10, 10, 20, 20], [20, 10, 30, 20]]
    assert not t.split_merged(0, 1, ["", "21"])  # already split
    vals, merged = xlsx_values(t)
    assert vals[1] == ["y", None, "21"] and merged == [], (vals, merged)

    # column name confirmed: no ' [?]' any more
    for x in _headers_over(t, 1):
        x["verified"] = True
    _column_names(t)
    assert t.columns == ["A", "B", "C"], t.columns
    print("PASS")


if __name__ == "__main__":
    main()
