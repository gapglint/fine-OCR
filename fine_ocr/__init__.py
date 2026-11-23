"""fine_ocr v2: Zero-Config, Non-AI, Multi-Font, Korean+English, Zero-Error Table OCR."""

__version__ = "0.2.0"

from .pdf_loader import PDFImageLoader, PageImage, PageContent
from .grid_detector import detect_table, detect_tables, TableGrid, CellBox, TextLineStrip
from .glyph_bank import GlyphBank, GlyphTemplate, MultiFontBank, shift_cleartype_rgb
from .hangul_bank import HangulBank
from .font_detector import auto_detect_font, build_auto_decoder_for_grid, enumerate_system_fonts
from .line_decoder import LineDecoder, MultiFontDecoder, DecodeResult
from .auditor import AuditItem, write_audit_report

__all__ = [
    "PDFImageLoader",
    "PageImage",
    "PageContent",
    "detect_table",
    "detect_tables",
    "TableGrid",
    "CellBox",
    "TextLineStrip",
    "GlyphBank",
    "GlyphTemplate",
    "MultiFontBank",
    "shift_cleartype_rgb",
    "HangulBank",
    "auto_detect_font",
    "build_auto_decoder_for_grid",
    "enumerate_system_fonts",
    "LineDecoder",
    "MultiFontDecoder",
    "DecodeResult",
    "AuditItem",
    "write_audit_report",
]
