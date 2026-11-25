"""Tables without rules (GDI ClearType screenshots): found from aligned whitespace, cells proven as usual.
Prose and a two-column page must not become a table. Windows only (GDI rendering)."""
import json
import os
import sys
import tempfile

import numpy as np
import win32gui
import win32ui
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from fine_ocr import web  # noqa: E402
from fine_ocr.grid_detector import detect_tables  # noqa: E402


def render(lines, face="Arial", fh=-15, W=760, pitch=26, xs=None):
    """lines: list of rows; a row is a list of cell strings drawn at xs (or one string at x=20)."""
    H = len(lines) * pitch + 40
    hdc = win32ui.CreateDCFromHandle(win32gui.GetDC(0))
    mem = hdc.CreateCompatibleDC()
    bmp = win32ui.CreateBitmap()
    bmp.CreateCompatibleBitmap(hdc, W, H)
    mem.SelectObject(bmp)
    mem.FillSolidRect((0, 0, W, H), 0xFFFFFF)
    lf = win32gui.LOGFONT()
    lf.lfHeight, lf.lfWeight, lf.lfQuality, lf.lfFaceName = fh, 400, 6, face
    win32gui.SelectObject(mem.GetSafeHdc(), win32gui.CreateFontIndirect(lf))
    mem.SetTextColor(0)
    mem.SetBkMode(1)
    for r, row in enumerate(lines):
        for c, text in enumerate(row if isinstance(row, list) else [row]):
            mem.TextOut((xs[c] if xs else 20), 20 + r * pitch, text)
    info = bmp.GetInfo()
    a = np.frombuffer(bmp.GetBitmapBits(True), np.uint8).reshape(info["bmHeight"], info["bmWidth"], 4)[..., 2::-1]
    return np.ascontiguousarray(a)


TABLE = [
    ["Parameter", "Min", "Typ", "Max", "Unit"],
    ["Supply voltage", "4.5", "5.0", "5.5", "V"],
    ["Quiescent current", "0.8", "1.2", "1.9", "mA"],
    ["Rise time", "-", "12.5", "20", "ns"],
    ["Offset_IlO0", "-0.35", "0.01", "0.35", "mV"],
]
PROSE = [
    "The output stage drives the gate of the external switch with a peak current of",
    "several amperes, so the supply pin needs a local bypass capacitor placed close to",
    "the package. A larger bulk capacitor helps when the switching frequency is low and",
    "the load steps are large, and it also keeps the undervoltage lockout from tripping.",
]


def main():
    ok = True
    img = render(TABLE, xs=[20, 260, 360, 460, 560])
    grids = detect_tables(img)
    g = grids[0]
    shape = (g.header_row_count + g.num_data_rows, g.num_cols)
    print("table shape", shape)
    ok &= shape == (5, 5)
    json.dumps([g.h_lines, g.v_lines, [[(c.x0, c.y0, c.x1, c.y1) for c in r] for r in g.rows]])  # sent to the UI
    d = tempfile.mkdtemp()
    p = os.path.join(d, "t.png")
    Image.fromarray(img).save(p)
    job = web.ExtractionJob(job_id="b", filename="t.png", temp_dir=d, file_path=p, page_spec="1", mode="auto", bank_path=None)
    web._run_job_thread(job)
    assert job.status == "done", job.error
    t = job.tables[0]
    rows = [[c.strip() for c in r] for r in t.rows]
    truth = TABLE[-len(rows):]
    exact = sum(a == b for gr, er in zip(rows, truth) for a, b in zip(gr, er))
    silent = sum(v and a != b for gr, er, vr in zip(rows, truth, t.verified) for a, b, v in zip(gr, er, vr))
    print(f"cells exact {exact}/{sum(map(len, truth))} silent {silent} review {t.audit_count()} columns {t.columns}")
    ok &= silent == 0 and exact >= sum(map(len, truth)) - 2
    for name, page in [("prose", render(PROSE)), ("two text columns", render([[a[:38], b[:38]] for a, b in zip(PROSE, PROSE[::-1])], xs=[20, 400]))]:
        try:
            found = detect_tables(page)
        except ValueError:
            found = []
        print(name, "tables found", len(found))
        ok &= not found
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
