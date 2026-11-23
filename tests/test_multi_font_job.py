"""One image, four tables in four different fonts, run through the desktop app's job path.

Checks that a font change mid-document is detected per table (not decoded with the first table's font),
that every cell is read exactly, and that nothing wrong is marked verified. Windows only (GDI rendering).
"""

import os
import sys
import tempfile
import time

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

from test_multifont_korean import render_synthetic_table_png  # noqa: E402
from fine_ocr import web  # noqa: E402

TABLES = [
    ("Malgun Gothic", -18, 400, [240, 260, 140, 140], None, None,
     [["절연 저항 시험", "V_ISO = 5.0kV (1초)", "-0.5 ~ 0.5", "합격"],
      ["누설 전류 측정", "Pin = 0.2V, 온도 +25", "12.34 uA", "정상"]]),
    # 3 rows: Hangul detection needs >= 2 square syllable blocks; on a 2-row Gulim table (narrow syllables)
    # it misses Korean and those cells go to review (known limitation, never a silent error)
    ("Gulim", -16, 400, [220, 240, 140, 120], None, None,
     [["입력 전압 범위", "VDD = 5.0V ±10%", "4.5 ~ 5.5", "V"],
      ["출력 상승 시간", "CLOAD = 1.8 nF", "12.5", "ns"],
      ["소비 전류 규격", "무부하 조건 대기전류", "150.0", "uA"]]),
    ("Calibri", -17, 400, [180, 220, 140, 120], [(255, 255, 255), (128, 128, 128)], None,
     [["Pre_OPEN1_INB", "Pin=-100uA", "-0.70", "Pass"],
      ["Trim_Vref", "Target = 1.244V", "0.006", "LSB"]]),
    ("Segoe UI", -18, 400, [220, 200, 140], None, {0},
     [["NCP51561ABDWR2G", "See MBOI", "UL1577, CQC"],
      ["NCV51561DADWR2G", "751G-03", "Pass 100%"]]),
]


def main() -> int:
    imgs = [render_synthetic_table_png(rows, face, fh, wt, cws, bgs, bcols)
            for face, fh, wt, cws, bgs, bcols, rows in TABLES]
    w = max(i.shape[1] for i in imgs)
    gap = np.full((60, w, 3), 255, np.uint8)
    parts = []
    for i in imgs:
        pad = np.full((i.shape[0], w - i.shape[1], 3), 255, np.uint8)
        parts += [np.concatenate([i, pad], axis=1), gap]
    page = np.concatenate(parts[:-1], axis=0)
    tmp = tempfile.mkdtemp(prefix="fo_test_")
    path = os.path.join(tmp, "four_fonts.png")
    Image.fromarray(page).save(path)

    job = web.ExtractionJob(job_id="t", filename="four_fonts.png", temp_dir=tmp, file_path=path,
                            page_spec="1", mode="auto", bank_path=None)
    t0 = time.perf_counter()
    web._run_job_thread(job)
    print(f"status={job.status} {job.error} ({time.perf_counter() - t0:.1f}s)")
    assert job.status == "done", job.error
    assert len(job.tables) == len(TABLES), f"detected {len(job.tables)} tables"

    ok_all = True
    for tbl, (face, *_, rows) in zip(job.tables, TABLES):
        # the grid's first row is the data's first row (no header row rendered)
        got = [[c.strip() for c in r] for r in tbl.rows]
        exact = sum(g == e for gr, er in zip(got, rows) for g, e in zip(gr, er))
        n = sum(len(r) for r in rows)
        silent = sum(1 for gr, er, vr in zip(got, rows, tbl.verified) for g, e, v in zip(gr, er, vr) if v and g != e)
        print(f"  {face:14s} -> {tbl.detected_font:28s} exact {exact}/{n} silent {silent} review {tbl.audit_count()}")
        for gr, er, vr, rr in zip(got, rows, tbl.verified, tbl.reasons):
            for g, e, v, r in zip(gr, er, vr, rr):
                if g != e:
                    print(f"      expected {e!r} got {g!r} verified={v} {r[:2]}")
        ok_all &= silent == 0 and exact == n
    print("PASS" if ok_all else "FAIL")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
