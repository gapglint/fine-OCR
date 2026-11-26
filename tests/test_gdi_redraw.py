"""Whole-line GDI re-draw (web._gdi_unique): misread lines of GDI-drawn text are corrected or left alone, never
confirmed wrong; I/l twins stay unconfirmed. Also lfQuality 5 (classic ClearType, Excel) banks."""
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from fine_ocr import web  # noqa: E402
from fine_ocr.font_backend import render_line_exact  # noqa: E402
from fine_ocr.glyph_bank import GlyphBank  # noqa: E402

TEXTS = ["Supply voltage", "Quiescent current", "Input offset", "VDD = 5.0V", "-0.35", "12.5 ns", "Rise time",
         "NCP51561ABDWR2G", "modern burn", "Enable input, active high"]
CH = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,-_=+:;()[]/%'Il1|O0 "


def main() -> int:
    rnd = random.Random(5)
    bad = fixed = 0
    for face, fh, q in [("Arial", -15, 6), ("Arial", -17, 5), ("Calibri", -18, 5)]:
        bank = GlyphBank.from_windows_gdi(font_face=face, font_height=fh, weight=400, quality=q)
        assert ("ClearType" in bank.profile_name) == (q == 5)
        for t in TEXTS:
            img = render_line_exact(t, face, 400, fh, q, (255, 255, 255), (0, 0, 0))
            ys, xs = np.where((255 * 3 - img.sum(axis=2)) > 60)
            crop = img[ys.min() - 2 : ys.max() + 3, xs.min() - 3 : xs.max() + 4]
            assert web._gdi_unique(crop, t, [bank]) == t, (face, fh, q, t)
            for k in range(6):
                i = rnd.randrange(len(t))
                m = t[:i] + t[i + 1 :] if k % 3 == 0 else t[:i] + rnd.choice(CH.replace(t[i], "")) + t[i + 1 :]
                r = web._gdi_unique(crop, m, [bank])
                bad += r is not None and r != t
                fixed += r == t
    print(f"wrong confirmed {bad}, corrected {fixed}")
    ok = bad == 0 and fixed > 0
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
