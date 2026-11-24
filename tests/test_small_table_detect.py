"""A small bordered table in a wide screenshot (table < half the image width) must still be found."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from test_multifont_korean import render_synthetic_table_png  # noqa: E402
from fine_ocr.grid_detector import detect_tables  # noqa: E402

tbl = render_synthetic_table_png([["Trim_Vref", "VDD = 5.0V", "12.5"], ["Output rise", "1.8 nF", "uA"]],
                                 "Arial", -16, 400, [120, 110, 70], None, None)
page = np.full((tbl.shape[0] + 200, tbl.shape[1] * 4, 3), 255, np.uint8)  # table covers ~25% of the width
page[100 : 100 + tbl.shape[0], 40 : 40 + tbl.shape[1]] = tbl
found = detect_tables(page)
assert len(found) == 1 and found[0].num_data_rows == 2 and found[0].num_cols == 3, [(t.num_data_rows, t.num_cols) for t in found]
print("PASS")
