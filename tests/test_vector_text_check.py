"""Vector-PDF text without a ToUnicode map must go to review, normal text must pass."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fine_ocr.pdf_loader import unmapped_text_reason  # noqa: E402

for ok in ["VDD = 5.0V ±10%", "절연 저항 시험", "48A’s", "line1\nline2", "µA · Ω · °C", ""]:
    assert unmapped_text_reason(ok) is None, ok
for bad in ["(cid:123)", "VDD (cid:7)", "a�b", "", "x\x00y", "\x85"]:
    assert unmapped_text_reason(bad), bad
print("PASS")
