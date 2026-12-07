"""Glyph-box fingerprint gate: a scaled picture of a table is given up without the font search; a real screen
capture, in a common or a rarer font, is never given up."""
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, "tests")
from test_multifont_korean import render_synthetic_table_png  # noqa: E402

from fine_ocr.font_detector import enumerate_system_fonts, screen_font_absent  # noqa: E402
from fine_ocr.grid_detector import detect_tables  # noqa: E402

ROWS = [["Parameter", "Symbol", "Min", "Typ"], ["Input voltage", "VDD", "4.5", "12"],
        ["Quiescent current", "IQ", "0.8", "21"], ["Switching frequency", "fSW", "300", "384"]]


def gated(rgb):
    return [screen_font_absent(g) for g in detect_tables(rgb)]


def main():
    installed = set(enumerate_system_fonts())
    for face, fh in [("Arial", -15), ("Segoe UI", -16), ("Trebuchet MS", -15), ("Lucida Console", -13),
                     ("Georgia", -15), ("Courier New", -15)]:
        if face not in installed:
            print("skip", face)
            continue
        g = gated(render_synthetic_table_png(ROWS, face, fh, col_widths=[220, 90, 70, 70]))
        assert g and not any(g), (face, g)
    rgb = render_synthetic_table_png(ROWS, "Arial", -15, col_widths=[220, 90, 70, 70])
    h, w = rgb.shape[:2]
    small = np.asarray(Image.fromarray(rgb).resize((int(w * 0.73), int(h * 0.73)), Image.BILINEAR))
    g = gated(small)
    assert g and all(g), g
    print("ok")


if __name__ == "__main__":
    main()
