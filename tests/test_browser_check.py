"""Edge-drawn table capture: the Edge re-draw check must confirm correct cells and never a wrong one.

The capture is made here by headless Edge (it matches a windowed Edge capture on the same PC to <= 6 levels).
Skipped when no Edge / Chrome is installed."""
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from fine_ocr import browser_check, web

ROWS = [
    ["Gain_STAGE2_lNB", "Vos=-250uA", "-0.35", "Pass"],
    ["Ramp_SLEW7", "Ref = 2.048V", "0.004", "LSB"],
    ["Bias_Il1", "VCC = 3.3V", "47.5", "us"],
    ["Offset_O0", "ICC = 1.2 mA", "2,468", "Fail"],
]


def main():
    browser = browser_check.find_browser()
    if browser is None:
        print("SKIP no Edge / Chrome")
        return
    d = tempfile.mkdtemp()
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in ROWS)
    page = ('<!doctype html><meta charset="utf-8"><style>body{margin:20px;background:#fff;color:#000}'
            "table{border-collapse:collapse}td{border:1px solid #000;padding:4px 10px;font:13px Arial}</style>"
            f"<table>{body}</table>")
    hp = os.path.join(d, "t.html")
    open(hp, "w", encoding="utf-8").write(page)
    truth = {c for r in ROWS for c in r}
    # this PC's rendering, then "another PC" with another ClearType contrast (its GDI reading 'IQ' -> 'lQ' once passed)
    # and grayscale text (ClearType off / remote desktop): no GDI font fits, Edge-drawn glyphs read it
    for name, flags in [("this PC", []), ("other contrast", ["--text-contrast=50"]), ("grayscale", ["--disable-lcd-text"])]:
        png = os.path.join(d, name.replace(" ", "_") + ".png")
        subprocess.run([browser, "--headless", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=1", *flags,
                        f"--user-data-dir={os.path.join(d, 'prof')}", f"--screenshot={png}", "--window-size=700,220",
                        "file:///" + hp.replace("\\", "/")], capture_output=True, timeout=120)
        run(d, png, truth, name)
    print("PASS")


def run(d, png, truth, name):
    counts = {}
    for flag in ("0", "1"):
        os.environ["FINE_OCR_BROWSER_CHECK"] = flag
        job = web.ExtractionJob(job_id=flag, filename="t.png", temp_dir=d, file_path=png, page_spec="1", mode="auto", bank_path=None)
        web._run_job_thread(job)
        assert job.status == "done", job.error
        cells = [(t.strip(), v) for tbl in job.tables for row, vr in zip(tbl.rows, tbl.verified) for t, v in zip(row, vr) if t.strip()]
        wrong = [t for t, v in cells if v and t not in truth]
        assert not wrong, f"wrong cells confirmed: {wrong}"
        counts[flag] = sum(v for _, v in cells)
    print(f"{name}: verified without / with the Edge check: {counts['0']} / {counts['1']} of {len(truth)}")
    assert counts["1"] > counts["0"], counts


if __name__ == "__main__":
    main()
