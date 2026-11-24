"""Everything on a page outside its tables, for the Word export: text lines and figures, top to bottom.

Block: {"y": top as a share of the page height, "kind": "text", "text", "verified", "pt", "bold"}
    or {"y", "kind": "image", "png": bytes, "w": px, "h": px}.
Same zero-trust rule as the tables: OCR'd text that the pixels did not prove is never written as plain text.
It is shaded for review, and ink no font could read (logos, charts, unknown fonts) is kept as a picture."""

from __future__ import annotations

import io
from typing import Callable, List, Sequence, Tuple

import numpy as np
from PIL import Image

from .grid_detector import split_cell_lines
from .pdf_loader import unmapped_text_reason

INK_DIFF = 40  # page-background difference that counts as ink
MAX_TEXT_PX = 48  # taller ink bands are figures, not text lines
BULLETS = "•◦▪■□♦◊‣-–−*·"  # a line starting with one of these is a new list item, not a wrapped line
SHAPE_NCC = 0.9  # below this no font drew these glyphs: keep the pixels instead of guessing text

# Adobe Symbol font encoding (fixed by the font, not guessed). PDFs often expose its glyphs as U+F0xx.
_SYMBOL = dict(zip(range(0x41, 0x5B), "ΑΒΧΔΕΦΓΗΙϑΚΛΜΝΟΠΘΡΣΤΥςΩΞΨΖ"))
_SYMBOL.update(zip(range(0x61, 0x7B), "αβχδεφγηιϕκλμνοπθρστυϖωξψζ"))
_SYMBOL.update(zip(range(0xA1, 0xBD), "ϒ′≤⁄∞ƒ♣♦♥♠↔←↑→↓°±″≥×∝∂•÷≠≡≈…"))
_SYMBOL.update(zip(range(0xC0, 0xE6), "ℵℑℜ℘⊗⊕∅∩∪⊃⊇⊄⊂⊆∈∉∠∇®©™∏√⋅¬∧∨⇔⇐⇑⇒⇓◊〈®©™∑"))
_SYMBOL.update({0x20: " ", 0x22: "∀", 0x24: "∃", 0x27: "∋", 0x2A: "∗", 0x2D: "−", 0x40: "≅", 0x5C: "∴", 0x5E: "⊥", 0x7E: "∼"})
_SYMBOL.update({c: chr(c) for c in b"!#%&()+,./0123456789:;<=>?[]_{|}"})


def png_bytes(rgb: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return buf.getvalue()


def _runs(mask: np.ndarray, max_gap: int) -> List[Tuple[int, int]]:
    """[start, end) runs of True, joining runs separated by at most max_gap False."""
    idx = np.where(mask)[0]
    if not len(idx):
        return []
    out = [[int(idx[0]), int(idx[0]) + 1]]
    for i in idx[1:]:
        if i - out[-1][1] <= max_gap:
            out[-1][1] = int(i) + 1
        else:
            out.append([int(i), int(i) + 1])
    return [(a, b) for a, b in out]


def raster_blocks(
    rgb: np.ndarray,
    table_rects: Sequence[Tuple[int, int, int, int]],
    decode: Callable[[np.ndarray], Tuple[str, bool, float]],
) -> List[dict]:
    """Text lines and figures of a screenshot page outside table_rects (x0, y0, x1, y1).
    decode(ink_rgb strip) -> (text, verified, worst glyph NCC)."""
    H, W = rgb.shape[:2]
    gray = rgb.astype(np.float32).mean(axis=2)
    ink = np.abs(gray - float(np.median(gray))) > INK_DIFF
    for x0, y0, x1, y1 in table_rects:
        ink[max(0, y0 - 3) : y1 + 4, max(0, x0 - 3) : x1 + 4] = False
    blocks: List[dict] = []
    for y0, y1 in _runs(ink.any(axis=1), max_gap=2):
        h = y1 - y0
        if h < 5:  # rules and specks
            continue
        segs = _runs(ink[y0:y1].any(axis=0), max_gap=max(12, h))
        if h > MAX_TEXT_PX:
            blocks.append(_image_block(rgb, y0, y1, segs[0][0], segs[-1][1]))
            continue
        pictures = []
        for x0, x1 in segs:
            if x1 - x0 < 3:
                continue
            crop = rgb[max(0, y0 - 4) : y1 + 4, max(0, x0 - 4) : x1 + 4]
            strips = split_cell_lines(crop, pad=2)[0]
            res = [decode(st.ink_rgb) for st in strips]
            text = " ".join(t for t, _, _ in res if t)
            if not text or min(n for _, _, n in res) < SHAPE_NCC:
                pictures.append((x0, x1))
                continue
            blocks.append({"y": y0 / H, "y1": y1 / H, "x0": x0 / W, "x1": x1 / W, "kind": "text", "text": text,
                           "verified": all(v for _, v, _ in res), "pt": round(min(28.0, max(8.0, h * 0.75)), 1),
                           "bold": False})
        if pictures:
            blocks.append(_image_block(rgb, y0, y1, pictures[0][0], pictures[-1][1]))
    return blocks


def _image_block(rgb, y0, y1, x0, x1) -> dict:
    H, W = rgb.shape[:2]
    crop = rgb[max(0, y0 - 2) : y1 + 2, max(0, x0 - 2) : x1 + 2]
    return {"y": y0 / H, "y1": y1 / H, "x0": x0 / W, "x1": x1 / W, "kind": "image", "png": png_bytes(crop),
            "w": crop.shape[1], "h": crop.shape[0]}


def vector_blocks(plumber_page, pdfium_page, table_bboxes: Sequence[tuple], skip_big_image: bool) -> List[dict]:
    """Text-layer line segments outside the tables (a wide gap starts a new segment, so two text columns stay
    apart), plus the page's pictures. skip_big_image: the largest picture is OCR'd as a screenshot instead."""
    W, H = float(plumber_page.width), float(plumber_page.height)
    words = [
        w for w in plumber_page.extract_words(extra_attrs=["fontname", "size"])
        if not any(b[0] - 2 <= (w["x0"] + w["x1"]) / 2 <= b[2] + 2 and b[1] - 2 <= (w["top"] + w["bottom"]) / 2 <= b[3] + 2
                   for b in table_bboxes)
    ]
    lines: List[List[dict]] = []
    for w in sorted(words, key=lambda w: (w["top"], w["x0"])):
        if lines and abs(w["top"] - lines[-1][0]["top"]) < 0.5 * w["size"]:
            lines[-1].append(w)
        else:
            lines.append([w])
    blocks: List[dict] = []
    for ln in lines:
        ln.sort(key=lambda w: w["x0"])
        seg = [ln[0]]
        for w in ln[1:] + [None]:
            if w is not None and w["x0"] - seg[-1]["x1"] < 1.2 * w["size"]:
                seg.append(w)
                continue
            # words split only by a font change (a Symbol-font minus inside "dual-channel") touch: no space
            text = "".join(("" if i == 0 or x["x0"] - seg[i - 1]["x1"] < 0.15 * x["size"] else " ")
                           + _symbol_word(x["text"], x["fontname"]) for i, x in enumerate(seg))
            sizes = sorted(x["size"] for x in seg)
            blocks.append({"y": min(x["top"] for x in seg) / H, "y1": max(x["bottom"] for x in seg) / H,
                           "x0": seg[0]["x0"] / W, "x1": seg[-1]["x1"] / W, "kind": "text", "text": text,
                           "verified": unmapped_text_reason(text) is None, "pt": round(sizes[len(sizes) // 2], 1),
                           "bold": sum("bold" in x["fontname"].lower() for x in seg) * 2 > len(seg)})
            seg = [w]

    import pypdfium2.raw as pdfium_c

    imgs = list(pdfium_page.get_objects(filter=[pdfium_c.FPDF_PAGEOBJ_IMAGE]))
    if skip_big_image and imgs:
        big = max(imgs, key=lambda o: (o.get_bounds()[2] - o.get_bounds()[0]) * (o.get_bounds()[3] - o.get_bounds()[1]))
        imgs = [o for o in imgs if o is not big]
    pw, ph = pdfium_page.get_size()
    for o in imgs:
        try:
            pil = o.get_bitmap(render=True).to_pil().convert("RGB")
        except Exception:  # unsupported image filter: skip the picture, never the page
            continue
        if pil.width < 8 or pil.height < 8:
            continue
        left, bottom, right, top = o.get_bounds()  # PDF y grows upwards
        arr = np.asarray(pil)
        blocks.append({"y": (ph - top) / ph, "y1": (ph - bottom) / ph, "x0": left / pw, "x1": right / pw,
                       "kind": "image", "png": png_bytes(arr), "w": arr.shape[1], "h": arr.shape[0]})
    return sorted(blocks, key=lambda b: b["y"])


def reading_order(items: List[dict]) -> List[dict]:
    """A page's items (text, pictures, tables; y / y1 / x0 / x1 as page shares) in reading order. With two
    text columns (a gutter almost no text crosses) the left column is read before the right one, band by band
    between full-width items. Wrapped lines of one paragraph are joined."""
    items = sorted(items, key=lambda b: (b["y"], b.get("x0", 0.0)))
    gut = _gutter([b for b in items if b["kind"] == "text"])
    if gut is not None:
        out: List[dict] = []
        left: List[dict] = []
        right: List[dict] = []
        for b in items:
            if b.get("x1", 1.0) <= gut:
                left.append(b)
            elif b.get("x0", 0.0) >= gut:
                right.append(b)
            else:
                out += left + right + [b]
                left, right = [], []
        items = out + left + right
    return _join_paragraphs(items)


def _gutter(texts: List[dict]):
    """x (page share) of a column gutter in the middle 30-70% of the page, or None."""
    if len(texts) < 8:
        return None
    bins = np.zeros(200, dtype=int)
    for b in texts:
        bins[int(b.get("x0", 0.0) * 200) : int(np.ceil(b.get("x1", 1.0) * 200))] += 1
    lo, hi = 60, 140
    runs = _runs(bins[lo:hi] <= max(2, len(texts) // 4), max_gap=0)  # titles and full-width lines may cross it
    if not runs:
        return None
    a, b = max(runs, key=lambda r: r[1] - r[0])
    g = (lo + (a + b) / 2) / 200
    n_left = sum(t.get("x1", 1.0) <= g for t in texts)
    n_right = sum(t.get("x0", 0.0) >= g for t in texts)
    return g if b - a >= 2 and n_left >= 4 and n_right >= 4 else None


def _join_paragraphs(items: List[dict]) -> List[dict]:
    """Consecutive text lines with the same style, left edge and a line gap under one line height: one paragraph."""
    out: List[dict] = []
    for b in items:
        p = out[-1] if out else None
        if (b["kind"] == "text" and p and p["kind"] == "text" and "y1" in p and "y1" in b
                and (p["pt"], p["bold"], p["verified"]) == (b["pt"], b["bold"], b["verified"])
                and abs(p.get("x0", 0.0) - b.get("x0", 0.0)) < 0.03 and b["text"][:1] not in BULLETS
                and 0 <= b["y"] - p["y1"] < (b["y1"] - b["y"])):
            out[-1] = dict(p, text=p["text"] + " " + b["text"], y1=b["y1"])
        else:
            out.append(b)
    return out


def _symbol_word(text: str, fontname: str) -> str:
    """Glyphs of an Adobe Symbol font exposed as U+F0xx: their Unicode characters (other fonts unchanged)."""
    if "symbol" not in fontname.lower():
        return text
    return "".join(_SYMBOL.get(ord(ch) - 0xF000, ch) if 0xF020 <= ord(ch) <= 0xF0FF else ch for ch in text)
