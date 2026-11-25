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
    ["Pin_OPEN1_lNB", "Vin=-100uA", "-0.70", "Pass"],
    ["Delta_LEAK3", "Target = 1.244V", "0.006", "LSB"],
    ["Trim_Il1", "VDD = 5.0V", "12.5", "ns"],
    ["Offset_O0", "IDD = 2.5 mA", "1,234", "Fail"],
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
    hp, png = os.path.join(d, "t.html"), os.path.join(d, "t.png")
    open(hp, "w", encoding="utf-8").write(page)
    subprocess.run([browser, "--headless", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=1",
                    f"--user-data-dir={os.path.join(d, 'prof')}", f"--screenshot={png}", "--window-size=700,220",
                    "file:///" + hp.replace("\\", "/")], capture_output=True, timeout=120)
    truth = {c for r in ROWS for c in r}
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
    print(f"verified without / with the Edge check: {counts['0']} / {counts['1']} of {len(truth)}")
    assert counts["1"] > counts["0"], counts
    print("PASS")


if __name__ == "__main__":
    main()
