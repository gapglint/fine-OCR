"""Two-level header with merged cells, drawn with lines only: the recovered layout must match.

    +-------+---------------+
    |       |    Group      |   row 0 (header, grey)
    | Name  +-------+-------+
    |       |  Min  |  Max  |   row 1 (header, grey)
    +-------+-------+-------+
    |       |       |       |   data rows 2, 3
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fine_ocr.grid_detector import detect_tables  # noqa: E402
from fine_ocr.structure import table_regions  # noqa: E402

img = np.full((220, 400, 3), 255, np.uint8)
img[10:90, 10:310] = 230  # grey header band
for y in (10, 90, 140, 190):
    img[y, 10:311] = 0  # full rules
img[50, 100:311] = 0  # partial rule under "Group" only
for x in (10, 100, 310):
    img[10:191, x] = 0
img[50:191, 200] = 0  # Min | Max divider starts below "Group"
# a little ink per data cell so rows are not empty
for y in (115, 165):
    for x in (50, 150, 250):
        img[y - 3 : y + 3, x - 8 : x + 8] = 0

grid = detect_tables(img)[0]
ys, xs, regions = table_regions(img, grid)
got = sorted((g.r0, g.c0, g.r1 - g.r0, g.c1 - g.c0, g.is_header) for g in regions)
expected = sorted([
    (0, 0, 2, 1, True),   # Name spans both header rows
    (0, 1, 1, 2, True),   # Group spans Min and Max
    (1, 1, 1, 1, True), (1, 2, 1, 1, True),
    (2, 0, 1, 1, False), (2, 1, 1, 1, False), (2, 2, 1, 1, False),
    (3, 0, 1, 1, False), (3, 1, 1, 1, False), (3, 2, 1, 1, False),
])
assert got == expected, got
print("PASS")
