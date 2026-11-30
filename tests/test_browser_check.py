"""Edge-drawn table capture: the Edge re-draw check must confirm correct cells and never a wrong one.

The capture is made here by headless Edge (it matches a windowed Edge capture on the same PC to <= 6 levels).
Skipped when no Edge / Chrome is installed."""
import html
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
        # the same capture pasted 1:1 into a PDF (pixels kept: 'IQ' -> 'lQ' passed there while the PNG was safe),
        # and as a JPEG inside a PDF: never a wrong cell confirmed
        for kind in ("png", "jpeg"):
            pdf = as_pdf(png, kind)
            job = web.ExtractionJob(job_id="p", filename="t.pdf", temp_dir=d, file_path=pdf, page_spec="1", mode="auto", bank_path=None)
            web._run_job_thread(job)
            assert job.status == "done", job.error
            cells = [(t.strip(), v) for tbl in job.tables for row, vr in zip(tbl.rows, tbl.verified) for t, v in zip(row, vr) if t.strip()]
            wrong = [t for t, v in cells if v and t not in truth]
            assert not wrong, f"{name} in a PDF ({kind}): wrong cells confirmed: {wrong}"
            print(f"{name} in a PDF ({kind}): verified {sum(v for _, v in cells)} of {len(truth)}")
            if kind == "png":  # the pixels are kept: the look search and the grayscale pass run on PDF pages too (1 / 0 till 0.3.21)
                assert sum(v for _, v in cells) >= 12, f"{name} in a PDF: only {sum(v for _, v in cells)} verified"
            if kind == "jpeg":  # luma re-draw with a guard band (0 till 0.3.24 on ClearType; other contrast 0 till 0.3.25)
                assert sum(v for _, v in cells) >= 10, f"{name} as JPEG in a PDF: only {sum(v for _, v in cells)} verified"
    # the capture that let 'lQ' and 'lnput offset' through inside a PDF: a borderless Segoe UI table, other contrast
    spec = [["Parameter", "Symbol", "Min", "Typ", "Max", "Unit"], ["Supply voltage", "VDD", "4.5", "5.0", "5.5", "V"],
            ["Quiescent current", "IQ", "0.8", "1.2", "1.9", "mA"], ["Rise time", "tR", "-", "12.5", "20", "ns"],
            ["Input offset", "VOS", "-0.35", "0.01", "0.35", "mV"], ["Gate threshold", "VTH", "1.0", "1.6", "2.4", "V"]]
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in spec)
    open(hp, "w", encoding="utf-8").write(
        '<!doctype html><meta charset="utf-8"><style>body{margin:24px;background:#fff;color:#111;font:14px Segoe UI}'
        f"table{{border-collapse:collapse}}td{{padding:4px 18px 4px 0}}</style><table>{body}</table>")
    png = os.path.join(d, "spec.png")
    subprocess.run([browser, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--text-contrast=50",
                    f"--user-data-dir={os.path.join(d, 'prof2')}", f"--screenshot={png}", "--window-size=900,260",
                    "file:///" + hp.replace("\\", "/")], capture_output=True, timeout=120)
    job = web.ExtractionJob(job_id="s", filename="t.pdf", temp_dir=d, file_path=as_pdf(png, "png"), page_spec="1", mode="auto", bank_path=None)
    web._run_job_thread(job)
    assert job.status == "done", job.error
    truth = {c for r in spec for c in r}
    cells = [(t.strip(), v) for tbl in job.tables for row, vr in zip(tbl.rows, tbl.verified) for t, v in zip(row, vr) if t.strip()]
    wrong = [t for t, v in cells if v and t not in truth]
    assert not wrong, f"Segoe UI capture in a PDF: wrong cells confirmed: {wrong}"
    print(f"Segoe UI capture (other contrast) in a PDF: verified {sum(v for _, v in cells)} of {len(cells)}")
    heldout_tables(browser, d)
    print("PASS")


HELDOUT = [  # tables of the held-out sweep that let a wrong cell through without the browser check
    # the wider '1' stood for 'l' plus the word space ('hBk7l = ' passed as 'hBk71= ')
    ("14px 'Times New Roman'", [['n4fXzoNh', 'OX.T0aBY PKe8blCgT', '2C', '624.61'], ['BX5,U = 49.21%', 'hBk7l = 19.94%', 'I,dW6;f.', 'cg9'],
                                ['858.4', 'l23dV| Ha4mKft7', '-94', 'kxvpF'], ['_Pw', 'I6', '242.5', ':R |92N'],
                                [';4;a43 vGuyA2lO', 'XT1Tru', 'Pw = 29.32V', 'EuV V-r15Y'], [',gPm = 15.79V', 'oY = 24.32%', '917.19', '4wC0b_Pe7 = 19.87V']]),
    # read at 14 px: the true 'm' missed the shape gates, 'rn' passed ('4mVc' as '4rnVc')
    ("15px Calibri", [['315.62', '_X;m', 'brk:C', '|k:XsBh = 46.70V'], ['885.9', '_P0k G7b2mh', 'wBlmTR;', 'PKhV-b yM45e.Z'],
                      ['vHe Kn2eO_P', '168.84', '89.870', '35B, Rrl8'], ['XSlz', 'k.n5oS FV3zpx', '634.245', 'c:s fosbOc3T'],
                      ['-28.70', 'V-W02.wv_ = 11.06%', 'lp IMwb0Wv', 'AV39nv'], ['659.352', '351.87', '4mVc', '351.0']]),
    # ClearType off: no GDI font fits, the grayscale pass skipped Hangul text (0 of 24 till 0.3.22)
    ("13px 'Malgun Gothic'", [['뺀뎅', '419.5 4', '쳬쁑 152', '해걱 6sH9b'], ['932.21', '친송곶', '4gp39y 퇀쩨튬맏', '튀져귈퀑붓 344.91'],
                              ['녜챙특담', '윙탔굴켄깝', '980.54 려툐뱐', '493.50'], ['옰치삣헹', '퍄훠뫄', 'DVUrR 짝엥갊핍', '벙룝 뇝혭뺄'],
                              ['fb', '빈삠닻른 렐랐', '샅쇽췰 446', '쩝립뻘닸'], ['s1Hbtb 랖쳰', '패쵸밧 졍쐰', '됴뭍꺌슷 쌀숫', '듄걘훔급']],
     ["--disable-lcd-text"]),
    # the font probe ranked Malgun Gothic 5th (all fonts within 0.06) and only the top 4 were scored: 나눔고딕 Bold, 0 of 24
    ("12px 'Malgun Gothic'", [['쿱띄놜끅곪', '꾑밝펍픕 닦뽀뮐', 'xrnz', '704.6 쟘튈븟루'], ['헷쉔', '8zRrGH', '별슨뻬 fc', '208.92 671'],
                              ['천샴륫', '횬메쑵늠 x02', '솰치괵', '셧씀'], ['뜨즛냑쇨', 'kvE1', '울깨', '솩흽뉜챤 shddd'],
                              ['깃헤탠', '동푠', '350 챙즛탰', '븝쭁뮷톡릴'], ['붐폣묜벱', 'AdA 김텁쟐뇰쭸', 'nBy5N4', 's46xBF x3']]),
]


def heldout_tables(browser, d):
    for n, (font, rows, *flags) in enumerate(HELDOUT):
        body = "".join("<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in r) + "</tr>" for r in rows)
        hp, png = os.path.join(d, f"h{n}.html"), os.path.join(d, f"h{n}.png")
        open(hp, "w", encoding="utf-8").write(
            '<!doctype html><meta charset="utf-8"><style>body{margin:16px;background:#fff;color:#000}table{border-collapse:collapse}'
            f"td{{border:1px solid #000;padding:3px 8px;font:{font};white-space:pre}}</style><table>{body}</table>")
        subprocess.run([browser, "--headless", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=1", *(flags[0] if flags else []),
                        f"--user-data-dir={os.path.join(d, f'prof_h{n}')}", f"--screenshot={png}", "--window-size=900,420",
                        "file:///" + hp.replace("\\", "/")], capture_output=True, timeout=120)
        run(d, png, {c for r in rows for c in r}, font)


def as_pdf(png, kind):
    import pymupdf
    from PIL import Image
    im = Image.open(png).convert("RGB")
    src = png[:-4] + "." + kind
    im.save(src, quality=90) if kind == "jpeg" else im.save(src)
    doc = pymupdf.open()
    page = doc.new_page(width=im.width * 0.75, height=im.height * 0.75)
    page.insert_image(page.rect, filename=src)
    out = png[:-4] + f"_{kind}.pdf"
    doc.save(out)
    return out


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


def bitmap_twins():
    """Gulim 10 px draws embedded bitmaps: 0xB402 and 0xBAE6 come out pixel-identical and are no jamo swap of each
    other, so a reading of one must not be confirmed on the other's pixels (6 wrong cells in a table till 0.3.26)."""
    browser = browser_check.find_browser()
    if browser is None:
        return
    import numpy as np
    a, b, f = "됂됂", "됂뫦", ("Gulim", 400, 10.0, 1.0)
    da, db = (browser_check.render_all(browser, [(t, f, ((255, 255, 255), (0, 0, 0)))], [0])[0][0] for t in (a, b))
    assert da.shape == db.shape and np.abs(da.astype(int) - db).max() <= browser_check.PIX_TOL, "premise: twins"
    assert b not in browser_check.look_alikes(a)
    res = browser_check.verify(browser, [(da.astype(np.int16), b, [f])])
    assert not res[0], res
    print("Gulim 10 px bitmap twins: not confirmed")


if __name__ == "__main__":
    main()
    bitmap_twins()
