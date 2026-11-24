"""Small Korean tables the font search used to miss (cells went to review, never silent errors):

- 2-row Gulim: its syllables are narrower than the old square-block rule allowed, so Korean was not detected
  (now: the learned Hangul run classifier, fine_ocr/models/hangul_runs.npz).
- Malgun Gothic with no Latin/digit-rich line: every Korean font probed equal and the tie was broken by font
  name, so Malgun was never tried (now: ties keep the priority order). Windows only (GDI rendering).
"""
import os
import sys
import tempfile

from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

from test_multifont_korean import render_synthetic_table_png  # noqa: E402
from fine_ocr import web  # noqa: E402

CASES = [
    ("Gulim", -16, [["입력 전압 범위", "VDD = 5.0V ±10%", "4.5 ~ 5.5", "V"], ["출력 상승 시간", "CLOAD = 1.8 nF", "12.5", "ns"]]),
    ("Malgun Gothic", -15, [["입력 전압", "5.0V", "통과", "V"], ["출력 전류", "1.2A", "통과", "A"]]),
]


def main() -> int:
    ok = True
    for face, fh, rows in CASES:
        tmp = tempfile.mkdtemp(prefix="fo_ko_")
        path = os.path.join(tmp, "t.png")
        Image.fromarray(render_synthetic_table_png(rows, face, fh, 400, [190, 200, 120, 80])).save(path)
        job = web.ExtractionJob(job_id="k", filename="t.png", temp_dir=tmp, file_path=path, page_spec="1",
                                mode="auto", bank_path=None)
        web._run_job_thread(job)
        assert job.status == "done", job.error
        t = job.tables[0]
        got = [[c.strip() for c in r] for r in t.rows]
        exact = sum(a == b for gr, er in zip(got, rows) for a, b in zip(gr, er))
        silent = sum(v and a != b for gr, er, vr in zip(got, rows, t.verified) for a, b, v in zip(gr, er, vr))
        n = sum(len(r) for r in rows)
        print(f"  {face:14s} {fh} -> {t.detected_font:26s} exact {exact}/{n} silent {silent} review {t.audit_count()}")
        ok &= exact == n and silent == 0
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
