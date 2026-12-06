"""Unified PDF & Image loader: automatic routing between vector-text PDFs and raster/image PDFs."""

from __future__ import annotations

import io
import os
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import pdfplumber
import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c
from PIL import Image


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
BIG_IMAGE_SHARE = 0.25  # an image covering this much of a page may be a table screenshot


@dataclass
class PageImage:
    page_num: int  # 1-based
    rgb: np.ndarray  # (H, W, 3) uint8
    ext: str  # 'png', 'jpeg', etc.
    width: int
    height: int
    embedded_text: str = ""
    jpeg_quality: Optional[int] = None  # estimated from the luminance quantization table (JPEG only)


def unmapped_text_reason(text: str) -> Optional[str]:
    """Why vector-PDF text cannot be trusted as-is, or None.

    A PDF can embed a font without a ToUnicode map: it looks right on screen but extracts as
    '(cid:123)' or private-use codes. Such cells must go to review, never pass as verified."""
    if "(cid:" in text:
        return "pdf_text_unmapped=(cid:)"
    for ch in text:
        o = ord(ch)
        if ch == "�":
            return "pdf_text_unmapped=U+FFFD"
        if 0xE000 <= o <= 0xF8FF:
            return f"pdf_text_unmapped=private-use U+{o:04X}"
        if (o < 0x20 and ch not in "\n\t") or 0x7F <= o <= 0x9F:
            return f"pdf_text_unmapped=control U+{o:04X}"
    return None


def list_pdf_fonts(path: str) -> List[str]:
    """Font names a PDF declares (its text parts). A hint when an image in it uses a font this PC lacks:
    screenshots record no font, but the same document often uses it elsewhere."""
    from pdfminer.pdfdocument import PDFDocument
    from pdfminer.pdfpage import PDFPage
    from pdfminer.pdfparser import PDFParser
    from pdfminer.pdftypes import resolve1

    names = set()
    try:
        with open(path, "rb") as f:
            for page in PDFPage.create_pages(PDFDocument(PDFParser(f))):
                fonts = resolve1((resolve1(page.resources) or {}).get("Font")) or {}
                for ref in fonts.values():
                    base = str(resolve1(ref).get("BaseFont", "")).strip("/'\"")
                    if base:
                        names.add(base.split("+", 1)[-1])  # drop the subset tag "ABCDEF+"
    except Exception:
        return []
    return sorted(names)


@dataclass
class VectorTable:
    rows: List[List[str]]
    bbox: Optional[tuple] = None  # (x0, top, x1, bottom) in pdfplumber page coordinates
    pos: tuple = (0.0, 0.0, 1.0, 0.0)  # (x0, top, x1, bottom) as shares of the page width / height


@dataclass
class PageContent:
    page_num: int
    mode: str  # 'vector_tables', 'raster', 'text_only'
    image: Optional[PageImage] = None
    vector_tables: List[VectorTable] = field(default_factory=list)
    embedded_text: str = ""
    image_y0: float = 0.0  # where the OCR'd image sits on the page (share of the page height)
    image_hfrac: float = 1.0


# IJG (libjpeg) quality-50 luminance table; a file's table is this scaled by 5000/q (q < 50) or 200 - 2q (q >= 50)
_IJG_LUMA = [16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56,
             14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
             49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99]


def jpeg_quality(img: Image.Image) -> Optional[int]:
    """The IJG quality a JPEG's luminance table matches best (None: not a JPEG). Tables are stored in zigzag
    order by PIL, the reference too when compared as sorted values: the scale is what matters."""
    tables = getattr(img, "quantization", None)
    if img.format != "JPEG" or not tables or 0 not in tables:
        return None
    t = sorted(tables[0])
    best = None
    for q in range(1, 101):
        sc = 5000 / q if q < 50 else 200 - 2 * q
        ref = sorted(max(1, min(255, int((v * sc + 50) // 100))) for v in _IJG_LUMA)
        err = sum(abs(a - b) for a, b in zip(t, ref))
        if best is None or err < best[0]:
            best = (err, q)
    return best[1]


class PDFImageLoader:
    """Context manager supporting PDFs (both vector-text & raster) and standalone image files."""

    def __init__(self, path: str):
        self.path = path
        self.is_image_file = os.path.splitext(path)[1].lower() in IMAGE_EXTS
        self._doc: Optional[pdfium.PdfDocument] = None
        self._plumber = None

    def __enter__(self) -> "PDFImageLoader":
        if not self.is_image_file:
            self._doc = pdfium.PdfDocument(self.path)
        return self

    def _page_text_and_images(self, page_num: int):
        """Return (embedded_text, [PdfImage], largest image's share of the page area) of a 1-based page."""
        assert self._doc is not None
        page = self._doc[page_num - 1]
        text = page.get_textpage().get_text_bounded().strip()
        imgs = list(page.get_objects(filter=[pdfium_c.FPDF_PAGEOBJ_IMAGE]))
        pw, ph = page.get_size()
        share = 0.0
        for im in imgs:
            left, bottom, right, top = im.get_bounds()
            share = max(share, (right - left) * (top - bottom) / max(1.0, pw * ph))
        return text, imgs, share

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._doc is not None:
            self._doc.close()
            self._doc = None
        if self._plumber is not None:
            self._plumber.close()
            self._plumber = None

    @property
    def num_pages(self) -> int:
        if self.is_image_file:
            return 1
        assert self._doc is not None
        return len(self._doc)

    def _get_plumber(self):
        if self._plumber is None:
            self._plumber = pdfplumber.open(self.path)
        return self._plumber

    def get_page_image(self, page_num: int) -> Optional[PageImage]:
        """Extract the primary lossless embedded raster image of a 1-based page (or load image file)."""
        if self.is_image_file:
            if page_num != 1:
                return None
            raw = Image.open(self.path)
            pil_img = raw.convert("RGB")
            rgb = np.array(pil_img, dtype=np.uint8)
            ext = os.path.splitext(self.path)[1].lstrip(".").lower()
            return PageImage(
                page_num=1,
                rgb=rgb,
                ext=ext,
                width=rgb.shape[1],
                height=rgb.shape[0],
                jpeg_quality=jpeg_quality(raw),
            )

        embedded_text, imgs, _ = self._page_text_and_images(page_num)
        if not imgs:
            return None

        def _area(im) -> int:
            md = im.get_metadata()
            return md.width * md.height

        best = max(imgs, key=_area)
        buf = io.BytesIO()
        best.extract(buf)  # lossless: JPEG/JPX copied raw, other filters decoded to native pixels
        pil_img = Image.open(io.BytesIO(buf.getvalue()))
        ext = (pil_img.format or "png").lower()
        rgb = np.array(pil_img.convert("RGB"), dtype=np.uint8)
        return PageImage(
            page_num=page_num,
            rgb=rgb,
            ext=ext,
            width=rgb.shape[1],
            height=rgb.shape[0],
            embedded_text=embedded_text,
            jpeg_quality=jpeg_quality(pil_img),
        )

    def get_page_content(self, page_num: int) -> PageContent:
        """Automatically route a page to vector table extraction or lossless raster extraction."""
        if self.is_image_file:
            pimg = self.get_page_image(page_num)
            return PageContent(page_num=page_num, mode="raster", image=pimg)

        embedded_text, imgs, img_share = self._page_text_and_images(page_num)
        has_text = len(embedded_text) >= 40
        # Text tables come from the text layer. An image is OCR'd only when it can hold a table: it covers
        # >= 25% of the page, or the page has no text at all (screenshot / scanned page). Logos and small
        # figures on a text page (datasheets) used to send the whole page to OCR and skip its text tables.
        image = None
        if imgs and (img_share >= BIG_IMAGE_SHARE or not has_text):
            image = self.get_page_image(page_num)

        vtables: List[VectorTable] = []
        if has_text:
            plumber = self._get_plumber()
            ppage = plumber.pages[page_num - 1]
            pw_, ph_ = float(ppage.width), float(ppage.height)
            for ft in ppage.find_tables():
                cleaned = [
                    [(c.strip() if isinstance(c, str) else "") for c in row]
                    for row in ft.extract()
                    if any(isinstance(c, str) and c.strip() for c in row)
                ]
                if cleaned:
                    vtables.append(VectorTable(rows=cleaned, bbox=tuple(ft.bbox), pos=(
                        ft.bbox[0] / pw_, ft.bbox[1] / ph_, ft.bbox[2] / pw_, ft.bbox[3] / ph_)))

        # mode names the primary route; a page may carry both vector tables and an image to OCR
        mode = "vector_tables" if vtables else ("raster" if image is not None else "text_only")
        y0, hfrac = 0.0, 1.0
        if image is not None:
            ph = self._doc[page_num - 1].get_size()[1]
            _, bottom, _, top = max(imgs, key=lambda o: o.get_metadata().width * o.get_metadata().height).get_bounds()
            y0, hfrac = max(0.0, (ph - top) / ph), max(1e-3, (top - bottom) / ph)
        return PageContent(
            page_num=page_num, mode=mode, image=image, vector_tables=vtables, embedded_text=embedded_text,
            image_y0=y0, image_hfrac=hfrac,
        )

    def page_blocks(self, page_num: int, content: PageContent) -> list:
        """Text-layer lines and pictures outside the vector tables (page_text.vector_blocks)."""
        from .page_text import vector_blocks

        if self.is_image_file or len(content.embedded_text) < 1:
            return []
        return vector_blocks(
            self._get_plumber().pages[page_num - 1],
            self._doc[page_num - 1],
            [vt.bbox for vt in content.vector_tables if vt.bbox],
            skip_big_image=content.image is not None,
        )

    def list_main_table_pages(self) -> List[int]:
        """Identify all 1-based pages containing the main 10-column bordered spec table (grey header row)."""
        if self.is_image_file:
            return [1]
        assert self._doc is not None
        pages: List[int] = []
        for pnum in range(1, len(self._doc) + 1):
            pimg = self.get_page_image(pnum)
            if pimg is None or pimg.ext != "png":
                continue
            rgb = pimg.rgb
            gray = rgb.mean(axis=2)
            hdr_ratio = (
                (np.abs(rgb[:, :, 0].astype(np.int16) - 229) < 5)
                & (np.abs(rgb[:, :, 1].astype(np.int16) - 229) < 5)
                & (np.abs(rgb[:, :, 2].astype(np.int16) - 229) < 5)
            ).mean()
            if hdr_ratio < 0.04:
                continue
            h_idx = np.where((gray < 50).mean(axis=1) > 0.65)[0]
            if len(h_idx) < 2:
                continue
            y_top, y_bot = int(h_idx[0]), int(h_idx[-1])
            if y_bot - y_top < 60:
                continue
            tbl = gray[y_top : y_bot + 1, :]
            v_idx = np.where((tbl < 50).mean(axis=0) > 0.45)[0]
            v_cnt = 0
            prev = -10
            for x in v_idx:
                if x > prev + 2:
                    v_cnt += 1
                prev = x
            if v_cnt >= 9:
                pages.append(pnum)
        return pages
