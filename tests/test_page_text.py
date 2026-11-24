"""Word page rebuild: two text columns read left then right; wrapped lines join; Symbol-font glyphs mapped."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fine_ocr.page_text import _symbol_word, reading_order  # noqa: E402


def line(text, x0, x1, y, pt=10.0, bold=False):
    return {"kind": "text", "text": text, "x0": x0, "x1": x1, "y": y, "y1": y + 0.012, "pt": pt, "bold": bold,
            "verified": True}


page = [line("Title across both columns", 0.1, 0.9, 0.02, pt=16, bold=True)]
page += [line(f"L{i}", 0.05, 0.45, 0.10 + 0.05 * i) for i in range(5)]
page += [line(f"R{i}", 0.55, 0.95, 0.10 + 0.05 * i) for i in range(5)]
page.append({"kind": "table", "x0": 0.05, "x1": 0.95, "y": 0.5, "y1": 0.7})
page.append(line("after the table", 0.05, 0.6, 0.75))
got = [b.get("text", "TABLE") for b in reading_order(page)]
assert got == ["Title across both columns"] + [f"L{i}" for i in range(5)] + [f"R{i}" for i in range(5)] + [
    "TABLE", "after the table"], got

wrapped = [line("first half of a sentence", 0.05, 0.9, 0.100), line("and its second half.", 0.05, 0.5, 0.114),
           line("Bold heading", 0.05, 0.3, 0.140, bold=True),
           line("• item one", 0.05, 0.5, 0.160), line("• item two", 0.05, 0.5, 0.174)]
got = [b["text"] for b in reading_order(wrapped)]
assert got == ["first half of a sentence and its second half.", "Bold heading", "• item one", "• item two"], got

assert _symbol_word("", "ABCDEF+Symbol") == "•°±Ω"
assert _symbol_word("", "Wingdings") == ""  # other symbol fonts: not guessed, stays flagged
print("PASS")
