"""fine_ocr v2: Zero-Config, Non-AI, Multi-Font, Korean+English, Zero-Error Table OCR."""

__version__ = "0.3.7"

import os as _os

# Template matching uses many small matrices: multi-threaded BLAS only adds overhead here
# (measured 25.8s -> 19.9s on 3 dense pages). Must be set before numpy loads; user settings win.
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_v, "1")

# Public names load on first use (PEP 562): table-decoding worker processes import only what they run
# (no PDF / web libraries), about 25 MB less each.
_EXPORTS = {
    "PDFImageLoader": "pdf_loader", "PageImage": "pdf_loader", "PageContent": "pdf_loader",
    "detect_table": "grid_detector", "detect_tables": "grid_detector", "TableGrid": "grid_detector",
    "CellBox": "grid_detector", "TextLineStrip": "grid_detector",
    "GlyphBank": "glyph_bank", "GlyphTemplate": "glyph_bank", "MultiFontBank": "glyph_bank", "shift_cleartype_rgb": "glyph_bank",
    "HangulBank": "hangul_bank",
    "auto_detect_font": "font_detector", "build_auto_decoder_for_grid": "font_detector", "enumerate_system_fonts": "font_detector",
    "LineDecoder": "line_decoder", "MultiFontDecoder": "line_decoder", "DecodeResult": "line_decoder",
    "AuditItem": "auditor", "write_audit_report": "auditor",
}


def __getattr__(name):
    if name in _EXPORTS:
        import importlib

        return getattr(importlib.import_module(f".{_EXPORTS[name]}", __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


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
