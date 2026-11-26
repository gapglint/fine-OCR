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


def render(lines, face="Arial", fh=-15, W=760, pitch=26, xs=None, ys=None, tight=None):
    """lines: list of rows; a row is a list of cell strings drawn at xs (or one string at x=20), at ys or pitch apart.
    tight: columns packed this many px apart (like Excel AutoFit) instead of xs."""
    ys = ys or [20 + r * pitch for r in range(len(lines))]
    H = ys[-1] + pitch + 20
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
    if tight is not None:
        xs = [20]
        for c in range(len(lines[0]) - 1):
            xs.append(xs[-1] + max(mem.GetTextExtent(row[c])[0] for row in lines) + tight)
    for r, row in enumerate(lines):
        for c, text in enumerate(row if isinstance(row, list) else [row]):
            mem.TextOut((xs[c] if xs else 20), ys[r], text)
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


def read(img):
    d = tempfile.mkdtemp()
    p = os.path.join(d, "t.png")
    Image.fromarray(img).save(p)
    job = web.ExtractionJob(job_id="b", filename="t.png", temp_dir=d, file_path=p, page_spec="1", mode="auto", bank_path=None)
    web._run_job_thread(job)
    assert job.status == "done", job.error
    return job.tables


def check(name, img, truth, review_at=(), slack=2):
    """truth: rows of cell strings ('' = empty). Cells in review_at must be in review (text may still be right)."""
    tables = read(img)
    if not tables:
        print(name, "no table")
        return False
    t = tables[0]
    rows = [[" ".join(c.split()) for c in r] for r in t.rows]  # a wrapped cell's lines joined by one space
    got_shape = (len(rows), len(rows[0]) if rows else 0)
    shape = (len(truth), len(truth[0]))
    exact = sum(a == b for gr, er in zip(rows, truth) for a, b in zip(gr, er))
    silent = [a for gr, er, vr in zip(rows, truth, t.verified) for a, b, v in zip(gr, er, vr) if v and a != b]
    unflagged = [(r, c) for r, c in review_at if t.verified[r][c]]
    print(f"{name}: shape {got_shape} exact {exact}/{shape[0] * shape[1]} silent {silent} must-review left unflagged {unflagged}")
    return got_shape == shape and not silent and not unflagged and exact >= shape[0] * shape[1] - slack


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
    grey = img.copy()
    grey[grey.mean(axis=2) > 250] = 240  # light grey window: the background is not a header fill
    ok &= check("grey background", grey, TABLE)
    # a long name running across the next column's gap: one joined cell, sent to review
    spill = [r[:] for r in TABLE] + [["Gate threshold", "1.0", "1.6", "2.4", "V"]]
    spill[2] = ["Quiescent current, all channels on", "", "1.2", "1.9", "mA"]
    ok &= check("text across a column", render(spill, xs=[20, 200, 300, 400, 500]),
                [[c for c in r] for r in spill], review_at=[(2, 0), (2, 1)], slack=3)
    # (a word space can sit where the gap is: the line is then split there, both halves in review)
    # wrapped cell: lines inside a cell 17 px apart, rows 30 px apart
    wrap = [["Pin", "Name", "Function"], ["1", "VDD", "Supply input,"], ["", "", "decouple to GND"],
            ["2", "EN", "Enable, active high"], ["3", "OUT", "Gate drive output,"], ["", "", "4 A peak"], ["4", "GND", "Ground"]]
    ys, y = [], 20
    for r in wrap:
        y += 17 if r[0] == "" else (30 if ys else 0)
        ys.append(y)
    ok &= check("wrapped cells", render(wrap, xs=[20, 120, 260], ys=ys),
                [["Pin", "Name", "Function"], ["1", "VDD", "Supply input, decouple to GND"], ["2", "EN", "Enable, active high"],
                 ["3", "OUT", "Gate drive output, 4 A peak"], ["4", "GND", "Ground"]],
                review_at=[(1, 2), (3, 2)])  # joined lines: proven text, unproven cell boundary
    # Excel's wrapped cell: the other cells sit between its two lines, crossing every place a row border could
    # pass. No two-row layout draws that, so the joined cell is proven (the rows above keep their labels on a line)
    mid = [["Pin", "Name", "Function"], ["", "", "Supply input,"], ["1", "VDD", ""], ["", "", "decouple to GND"],
           ["2", "EN", "Enable, active high"], ["", "", "Gate drive output,"], ["3", "OUT", ""], ["", "", "4 A peak"],
           ["4", "GND", "Ground"]]
    ys = [20, 50, 60, 70, 100, 130, 140, 150, 180]
    t = read(render(mid, xs=[20, 120, 260], ys=ys))[0]
    print("  between-lines rows", t.rows, t.reasons)
    ok &= check("wrapped cells, labels between the lines", render(mid, xs=[20, 120, 260], ys=ys),
                [["Pin", "Name", "Function"], ["1", "VDD", "Supply input, decouple to GND"], ["2", "EN", "Enable, active high"],
                 ["3", "OUT", "Gate drive output, 4 A peak"], ["4", "GND", "Ground"]])
    ok &= all(t.verified[r][2] for r in (1, 3))
    # columns 6 px apart (Excel AutoFit): a narrow gap and an aligned word space look alike, so every cell whose
    # column depends on that call is in review; none may stand verified in a wrong column
    t = read(render(TABLE, tight=6))[0]
    truth = TABLE[-len(t.rows):]  # a header row the layout keeps apart is not in t.rows
    wrong = [(r, c, x) for r, row in enumerate(t.rows) for c, x in enumerate(row)
             if t.verified[r][c] and (c >= len(truth[r]) or " ".join(x.split()) != truth[r][c])]
    print("  rows", t.rows, "columns", t.columns, "reasons", t.reasons)
    print(f"columns 6 px apart: shape {(len(t.rows), len(t.rows[0]))} verified {sum(map(sum, t.verified))} wrong-place verified {wrong}")
    ok &= not wrong
    # the same wrapped table with every line at one pitch: no spacing evidence, joined anyway, in review
    ok &= check("wrapped cells, even pitch", render(wrap, xs=[20, 120, 260]),
                [["Pin", "Name", "Function"], ["1", "VDD", "Supply input, decouple to GND"], ["2", "EN", "Enable, active high"],
                 ["3", "OUT", "Gate drive output, 4 A peak"], ["4", "GND", "Ground"]], review_at=[(1, 2), (3, 2)])
    longkv = [["Supply", "Connect VDD to a 5 V rail with a local bypass"], ["Enable", "Pull EN high to start the output stage"],
              ["Output", "Drives the gate of the external switch directly"], ["Ground", "Return all currents to the GND pin first"]]
    ok &= check("two columns, sentence values", render(longkv, xs=[20, 140]), longkv, slack=3)
    kv = [["Supply voltage", "4.5 V to 5.5 V"], ["Quiescent current", "0.8"], ["Rise time", "12.5"], ["Offset", "0.35"],
          ["Gate threshold", "1.6"]]
    ok &= check("two-column key/value", render(kv, xs=[20, 120 + 100]), kv)
    # descenders in most samples (Package, Temperature) once lost the right font in the quick font score
    parts = [["Part number", "FX-2040"], ["Package", "SOIC-8"], ["Supply voltage", "4.5 V to 5.5 V"],
             ["Temperature", "-40 to 125 C"], ["Output current", "4 A"]]
    ok &= check("two-column part data", render(parts, xs=[20, 220]), parts)
    # word spaces aligned down the first column ('전원 전압' / '대기 전류'): one cell (header empty over the second
    # word), in review since a column with an empty header would look the same
    ko = [["항목", "기호", "최소", "최대"], ["전원 전압", "VDD", "4.5", "5.5"], ["대기 전류", "IQ", "0.8", "1.9"],
          ["상승 시간", "tR", "-", "20"], ["동작 온도", "TA", "-40", "125"]]
    ok &= check("Korean word spaces", render(ko, face="Malgun Gothic", xs=[20, 150, 230, 310]), ko,
                review_at=[(r, 0) for r in range(1, 5)])
    # a menu beside body text with as many lines: two columns on the pixels, the text runs on from line to line
    side = [[a, b] for a, b in zip(["Home", "Products", "Support", "Downloads"], PROSE)]
    found = read(render(side, xs=[20, 160], W=900))
    print("menu beside body text, as many lines: tables", len(found))
    ok &= not found
    bullets = [["*", "Short circuit protection"], ["*", "Thermal shutdown"], ["*", "Undervoltage lockout"], ["*", "Soft start"]]
    for name, page in [("prose", render(PROSE)), ("two text columns", render([[a[:38], b[:38]] for a, b in zip(PROSE, PROSE[::-1])], xs=[20, 400])),
                       ("bullet list", render(bullets, xs=[20, 50])),
                       ("menu beside longer body text", render([[a, b] for a, b in zip(["Home", "Products", "Support"] + [""] * 3, PROSE + PROSE[:2])], xs=[20, 140]))]:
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
