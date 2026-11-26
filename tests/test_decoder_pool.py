"""Worker pool decoder files: a new decoder never gets the path of a removed one (workers cache by path; a reused
path made a later table decode with an earlier table's font)."""
import gc
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from fine_ocr import line_decoder as L  # noqa: E402
from fine_ocr.glyph_bank import GlyphBank  # noqa: E402


def main() -> int:
    if L._row_pool() is None:
        print("SKIP no worker pool")
        return 0
    seen = set()
    for fh in (-13, -14, -13, -14, -15, -13):
        dec = L.MultiFontDecoder(L.LineDecoder(GlyphBank.from_windows_gdi(font_face="Arial", font_height=fh, charset="ab")))
        p = L._decoder_file(dec)
        assert p not in seen, f"path reused: {p}"
        seen.add(p)
        del dec
        gc.collect()  # its file is removed now, as after a finished job
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
