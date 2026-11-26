"""Cross-platform font rendering & enumeration backend (Win32 GDI ClearType on Windows, Pillow FreeType on Linux/macOS)."""

from __future__ import annotations

import ctypes
import os
import subprocess
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HAS_WIN32 = False
if os.name == "nt":
    try:
        import win32gui
        import win32ui
        HAS_WIN32 = True
    except Exception:
        HAS_WIN32 = False

# Skip icon/symbol fonts during full-system sweep
_SKIP_FONT_SUBSTRINGS = (
    "wingding",
    "webding",
    "symbol",
    "marlett",
    "emoji",
    "mdl2",
    "fluent",
    "hololens",
    "icons",
    "extra",
    "bookshelf",
    "mt extra",
)

# Linux/macOS metric-compatible fallback aliases for Windows Office fonts
_LINUX_FONT_ALIASES: Dict[str, List[str]] = {
    "arial": ["Liberation Sans", "Arimo", "DejaVu Sans", "Noto Sans"],
    "calibri": ["Carlito", "Liberation Sans", "Noto Sans"],
    "segoe ui": ["Noto Sans", "Liberation Sans", "DejaVu Sans"],
    "times new roman": ["Liberation Serif", "Tinos", "DejaVu Serif"],
    "consolas": ["Liberation Mono", "DejaVu Sans Mono"],
    "맑은 고딕": ["NanumGothic", "Noto Sans CJK KR", "Noto Sans KR", "UnDotum"],
    "malgun gothic": ["NanumGothic", "Noto Sans CJK KR", "Noto Sans KR", "UnDotum"],
    "굴림": ["NanumGothic", "Noto Sans CJK KR", "UnDotum"],
    "새굴림": ["NanumGothic", "Noto Sans CJK KR", "UnDotum"],
    "돋움": ["NanumGothic", "Noto Sans CJK KR", "UnDotum"],
    "바탕": ["NanumMyeongjo", "Noto Serif CJK KR", "UnBatang"],
}

_LINUX_FONT_MAP_CACHE: Optional[Dict[Tuple[str, int], str]] = None


def _scan_linux_fonts() -> Dict[Tuple[str, int], str]:
    """Build {(font_family_lower, weight): filepath} on Linux/macOS via fc-list or /usr/share/fonts."""
    global _LINUX_FONT_MAP_CACHE
    if _LINUX_FONT_MAP_CACHE is not None:
        return _LINUX_FONT_MAP_CACHE

    fmap: Dict[Tuple[str, int], str] = {}
    # 1. Try fontconfig fc-list
    try:
        out = subprocess.check_output(
            ["fc-list", ":", "family", "style", "file"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        for line in out.splitlines():
            parts = line.split(":")
            if len(parts) < 2:
                continue
            fpath = parts[0].strip()
            if not fpath.lower().endswith((".ttf", ".ttc", ".otf")):
                continue
            fams = [x.strip() for x in parts[1].split(",") if x.strip()]
            style = parts[2].lower() if len(parts) > 2 else ""
            if "italic" in style or "oblique" in style:
                continue
            weight = 700 if "bold" in style else 400
            for fam in fams:
                low = fam.lower()
                if any(sk in low for sk in _SKIP_FONT_SUBSTRINGS):
                    continue
                fmap.setdefault((fam, weight), fpath)
    except Exception:
        pass

    # 2. Also scan standard directories & bundled ./fonts folder
    search_dirs = ["/usr/share/fonts", "/usr/local/share/fonts", os.path.abspath("fonts")]
    for root_dir in search_dirs:
        if not os.path.isdir(root_dir):
            continue
        for dirpath, _, filenames in os.walk(root_dir):
            for fn in filenames:
                low = fn.lower()
                if not low.endswith((".ttf", ".ttc", ".otf")):
                    continue
                if "italic" in low or "oblique" in low:
                    continue
                stem = os.path.splitext(fn)[0]
                weight = 700 if ("bold" in low or low.endswith("bd.ttf")) else 400
                fmap.setdefault((stem, weight), os.path.join(dirpath, fn))

    _LINUX_FONT_MAP_CACHE = fmap
    return fmap


def _resolve_linux_font_path(font_face: str, weight: int) -> Optional[str]:
    fmap = _scan_linux_fonts()
    if (font_face, weight) in fmap:
        return fmap[(font_face, weight)]
    # Case-insensitive exact match
    low_target = font_face.lower()
    for (fam, wt), p in fmap.items():
        if fam.lower() == low_target and wt == weight:
            return p
    for (fam, wt), p in fmap.items():
        if fam.lower() == low_target:
            return p
    # Alias lookup (e.g. Arial -> Liberation Sans, Calibri -> Carlito)
    for alias in _LINUX_FONT_ALIASES.get(low_target, []):
        al = alias.lower()
        for (fam, wt), p in fmap.items():
            if al in fam.lower() and wt == weight:
                return p
        for (fam, wt), p in fmap.items():
            if al in fam.lower():
                return p
    # Fallback to first available sans font
    for (fam, wt), p in fmap.items():
        if "sans" in fam.lower() and wt == weight:
            return p
    return next(iter(fmap.values()), None)


FONT_FILE_EXTS = (".ttf", ".otf", ".ttc")
USER_FONT_DIR = os.path.join(os.environ.get("LOCALAPPDATA") or os.path.expanduser("~"), "fine_ocr", "fonts")
_LOADED_USER_FONTS: Dict[str, List[str]] = {}  # file path -> family names it added


def load_user_fonts(folder: str = USER_FONT_DIR) -> List[str]:
    """Fonts the user dropped into `folder` (fonts a document uses but this PC lacks).

    Windows: AddFontResourceExW(FR_PRIVATE) makes them usable by this process only - nothing is
    installed. New files are picked up on every call. Returns the family names, to be tried first."""
    if not HAS_WIN32 or not os.path.isdir(folder):
        return sorted({f for fams in _LOADED_USER_FONTS.values() for f in fams})
    for name in sorted(os.listdir(folder)):
        path = os.path.join(folder, name)
        if path in _LOADED_USER_FONTS or not name.lower().endswith(FONT_FILE_EXTS):
            continue
        before = set(enumerate_system_fonts())
        added = ctypes.windll.gdi32.AddFontResourceExW(path, 0x10, None)  # 0x10 = FR_PRIVATE
        _LOADED_USER_FONTS[path] = sorted(set(enumerate_system_fonts()) - before) if added else []
    return sorted({f for fams in _LOADED_USER_FONTS.values() for f in fams})


def enumerate_system_fonts() -> List[str]:
    """Enumerate all installed TrueType/OpenType fonts on Windows (EnumFontFamiliesExW) or Linux (fc-list)."""
    if HAS_WIN32:
        from ctypes import wintypes

        LF_FACESIZE = 32

        class LOGFONTW(ctypes.Structure):
            _fields_ = [
                ("lfHeight", wintypes.LONG),
                ("lfWidth", wintypes.LONG),
                ("lfEscapement", wintypes.LONG),
                ("lfOrientation", wintypes.LONG),
                ("lfWeight", wintypes.LONG),
                ("lfItalic", wintypes.BYTE),
                ("lfUnderline", wintypes.BYTE),
                ("lfStrikeOut", wintypes.BYTE),
                ("lfCharSet", wintypes.BYTE),
                ("lfOutPrecision", wintypes.BYTE),
                ("lfClipPrecision", wintypes.BYTE),
                ("lfQuality", wintypes.BYTE),
                ("lfPitchAndFamily", wintypes.BYTE),
                ("lfFaceName", wintypes.WCHAR * LF_FACESIZE),
            ]

        FONTENUMPROC = ctypes.WINFUNCTYPE(
            ctypes.c_int,
            ctypes.POINTER(LOGFONTW),
            ctypes.c_void_p,
            wintypes.DWORD,
            wintypes.LPARAM,
        )

        found = set()

        def _cb(lpelfe, lpntme, font_type, lparam):
            name = lpelfe.contents.lfFaceName
            if name and not name.startswith("@"):
                low = name.lower()
                if not any(sk in low for sk in _SKIP_FONT_SUBSTRINGS):
                    found.add(name)
            return 1

        cb_ptr = FONTENUMPROC(_cb)
        gdi32 = ctypes.windll.gdi32
        user32 = ctypes.windll.user32
        hdc = user32.GetDC(0)
        lf = LOGFONTW()
        lf.lfCharSet = 1  # DEFAULT_CHARSET
        gdi32.EnumFontFamiliesExW(hdc, ctypes.byref(lf), cb_ptr, 0, 0)
        user32.ReleaseDC(0, hdc)
        return sorted(found)

    fmap = _scan_linux_fonts()
    return sorted(set(fam for (fam, _) in fmap.keys()))


def render_charset_rgb(
    charset: str,
    font_face: str,
    font_height: int,
    weight: int,
    canvas_h: int,
    baseline_y: int,
    quality: int = 6,
) -> Tuple[Dict[str, Tuple[np.ndarray, float, float, float]], float]:
    """
    Render every unique char in `charset` onto baseline-aligned (canvas_h, w, 3) float32 RGB ink arrays.
    Returns ({ch: (ink_rgb, lsb, rsb, adv)}, space_width).
    """
    if HAS_WIN32:
        w_buf = max(80, abs(font_height) * 4)
        h_buf = max(64, canvas_h + 36)
        draw_x, draw_y = 20, 10

        hdc_screen = win32gui.GetDC(0)
        hdc = win32ui.CreateDCFromHandle(hdc_screen)
        memdc = hdc.CreateCompatibleDC()
        bmp = win32ui.CreateBitmap()
        bmp.CreateCompatibleBitmap(hdc, w_buf, h_buf)
        memdc.SelectObject(bmp)

        lf = win32gui.LOGFONT()
        lf.lfHeight = font_height
        lf.lfWeight = weight
        lf.lfQuality = quality
        lf.lfFaceName = font_face
        hfont = win32gui.CreateFontIndirect(lf)
        hdc_raw = memdc.GetSafeHdc()
        old_font = win32gui.SelectObject(hdc_raw, hfont)
        memdc.SetTextColor(0x000000)
        memdc.SetBkColor(0xFFFFFF)

        tm = win32gui.GetTextMetrics(hdc_raw)
        ascent = int(tm["Ascent"])
        space_w, _ = win32gui.GetTextExtentPoint32(hdc_raw, " ")

        out: Dict[str, Tuple[np.ndarray, float, float, float]] = {}
        seen = set()
        for ch in charset:
            if ch in seen or ch == " ":
                continue
            seen.add(ch)
            memdc.FillSolidRect((0, 0, w_buf, h_buf), 0xFFFFFF)
            memdc.TextOut(draw_x, draw_y, ch)
            arr = np.frombuffer(bmp.GetBitmapBits(True), dtype=np.uint8).reshape(h_buf, w_buf, 4)
            rgb = arr[:, :, [2, 1, 0]].astype(np.float32)
            ink_full = np.clip((255.0 - rgb) / 255.0, 0.0, 1.0)
            adv_w, _ = win32gui.GetTextExtentPoint32(hdc_raw, ch)

            buf_base = draw_y + ascent
            y_start = buf_base - baseline_y
            y_end = y_start + canvas_h
            if y_start < 0 or y_end > h_buf:
                strip = np.zeros((canvas_h, w_buf, 3), dtype=np.float32)
                sy0, sy1 = max(0, y_start), min(h_buf, y_end)
                strip[sy0 - y_start : sy0 - y_start + (sy1 - sy0), :, :] = ink_full[sy0:sy1, :, :]
            else:
                strip = ink_full[y_start:y_end, :, :]

            cropped, lsb, rsb = _trim_char_strip(strip, ch, draw_x, float(adv_w), w_buf)
            if cropped.sum() >= 0.10:
                out[ch] = (cropped, lsb, rsb, float(adv_w))

        win32gui.SelectObject(hdc_raw, old_font)
        win32gui.DeleteObject(hfont)
        memdc.DeleteDC()
        win32gui.DeleteObject(bmp.GetHandle())
        win32gui.ReleaseDC(0, hdc_screen)
        return out, float(space_w)

    # Linux / macOS FreeType (Pillow) fallback
    fpath = _resolve_linux_font_path(font_face, weight)
    if fpath is None:
        raise RuntimeError(f"No TrueType font available on this system for {font_face!r}")
    px_size = max(8, abs(font_height))
    font = ImageFont.truetype(fpath, size=px_size)
    ascent, _ = font.getmetrics()
    space_w = float(font.getlength(" "))
    w_buf = max(80, px_size * 4)
    h_buf = max(64, canvas_h + 36)
    draw_x, draw_y = 20, 10

    out = {}
    seen = set()
    for ch in charset:
        if ch in seen or ch == " ":
            continue
        seen.add(ch)
        im = Image.new("RGB", (w_buf, h_buf), (255, 255, 255))
        dr = ImageDraw.Draw(im)
        dr.text((draw_x, draw_y), ch, fill=(0, 0, 0), font=font)
        ink_full = np.clip((255.0 - np.array(im, dtype=np.float32)) / 255.0, 0.0, 1.0)
        adv_w = float(font.getlength(ch))

        buf_base = draw_y + ascent
        y_start = buf_base - baseline_y
        y_end = y_start + canvas_h
        strip = np.zeros((canvas_h, w_buf, 3), dtype=np.float32)
        sy0, sy1 = max(0, y_start), min(h_buf, y_end)
        if sy1 > sy0:
            strip[sy0 - y_start : sy0 - y_start + (sy1 - sy0), :, :] = ink_full[sy0:sy1, :, :]

        cropped, lsb, rsb = _trim_char_strip(strip, ch, draw_x, adv_w, w_buf)
        if cropped.sum() >= 0.10:
            out[ch] = (cropped, lsb, rsb, adv_w)
    return out, space_w


def _trim_char_strip(
    strip: np.ndarray, ch: str, draw_x: int, adv_w: float, w_buf: int
) -> Tuple[np.ndarray, float, float]:
    col_luma_max = strip.mean(axis=2).max(axis=0)
    xs = np.where(col_luma_max > 0.16)[0]
    if len(xs) <= 2:
        xs_soft = np.where(col_luma_max > 0.06)[0]
        if len(xs_soft) > 0:
            xs = xs_soft
    if len(xs) == 0:
        xs = np.where(col_luma_max > 0.04)[0]
    if len(xs) == 0:
        return np.zeros((strip.shape[0], 1, 3), dtype=np.float32), 0.0, adv_w

    x0, x1 = int(xs[0]), int(xs[-1]) + 1
    if ch in ("I", "l", "i", "|", "!") and (x1 - x0) > 3:
        col_e = strip.sum(axis=(0, 2))
        best_s = max(x0, min(x1 - 3, int(np.argmax([col_e[s : s + 3].sum() for s in range(x0, x1 - 2)])) + x0))
        x0, x1 = best_s, best_s + 3
    elif ch in ("I", "l", "i") and (x1 - x0) < 3:
        while (x1 - x0) < 3 and x0 > 0 and x1 < w_buf:
            if strip[:, x0 - 1, :].sum() >= strip[:, x1, :].sum():
                x0 -= 1
            else:
                x1 += 1
    cropped = strip[:, x0:x1, :].copy()
    lsb = float(x0 - draw_x)
    rsb = float((draw_x + adv_w) - x1)
    return cropped, lsb, rsb


def render_hangul_batch_rgb(
    chars: List[str],
    font_face: str,
    weight: int,
    font_height: int,
    canvas_h: int,
    baseline_y: int,
    box_w: Optional[int] = None,
) -> Tuple[np.ndarray, int, float]:
    """Batch-render Hangul syllables cross-platform (Win32 GDI on Windows, Pillow FreeType on Linux)."""
    ah = abs(font_height)
    draw_x, draw_y = 16, 10

    if HAS_WIN32:
        w_buf = max(64, ah * 3)
        h_buf = max(64, canvas_h + 36)
        hdc_screen = win32gui.GetDC(0)
        hdc = win32ui.CreateDCFromHandle(hdc_screen)
        memdc = hdc.CreateCompatibleDC()
        bmp = win32ui.CreateBitmap()
        bmp.CreateCompatibleBitmap(hdc, w_buf, h_buf)
        memdc.SelectObject(bmp)

        lf = win32gui.LOGFONT()
        lf.lfHeight = font_height
        lf.lfWeight = weight
        lf.lfQuality = 6
        lf.lfFaceName = font_face
        hfont = win32gui.CreateFontIndirect(lf)
        hdc_raw = memdc.GetSafeHdc()
        old_font = win32gui.SelectObject(hdc_raw, hfont)
        memdc.SetTextColor(0x000000)
        memdc.SetBkColor(0xFFFFFF)

        tm = win32gui.GetTextMetrics(hdc_raw)
        ascent = int(tm["Ascent"])
        adv_w, _ = win32gui.GetTextExtentPoint32(hdc_raw, "가")
        if box_w is None:
            box_w = int(adv_w)

        buf_base = draw_y + ascent
        y_start = buf_base - baseline_y
        y_end = y_start + canvas_h
        out = np.zeros((len(chars), canvas_h, box_w, 3), dtype=np.float32)

        for idx, ch in enumerate(chars):
            memdc.FillSolidRect((0, 0, w_buf, h_buf), 0xFFFFFF)
            memdc.TextOut(draw_x, draw_y, ch)
            arr = np.frombuffer(bmp.GetBitmapBits(True), dtype=np.uint8).reshape(h_buf, w_buf, 4)
            rgb = arr[:, :, [2, 1, 0]].astype(np.float32)
            ink_full = np.clip((255.0 - rgb) / 255.0, 0.0, 1.0)
            if y_start < 0 or y_end > h_buf:
                sy0, sy1 = max(0, y_start), min(h_buf, y_end)
                out[idx, sy0 - y_start : sy0 - y_start + (sy1 - sy0), :, :] = ink_full[sy0:sy1, draw_x : draw_x + box_w, :]
            else:
                out[idx] = ink_full[y_start:y_end, draw_x : draw_x + box_w, :]

        win32gui.SelectObject(hdc_raw, old_font)
        win32gui.DeleteObject(hfont)
        memdc.DeleteDC()
        win32gui.DeleteObject(bmp.GetHandle())
        win32gui.ReleaseDC(0, hdc_screen)
        return out, box_w, float(adv_w)

    # Linux FreeType fallback
    fpath = _resolve_linux_font_path(font_face, weight)
    if fpath is None:
        raise RuntimeError(f"No Korean TrueType font found for {font_face!r}")
    font = ImageFont.truetype(fpath, size=max(8, ah))
    ascent, _ = font.getmetrics()
    adv_w = float(font.getlength("가"))
    if box_w is None:
        box_w = max(8, int(round(adv_w)))
    w_buf = max(64, box_w + 32)
    h_buf = max(64, canvas_h + 36)
    buf_base = draw_y + ascent
    y_start = buf_base - baseline_y
    y_end = y_start + canvas_h

    out = np.zeros((len(chars), canvas_h, box_w, 3), dtype=np.float32)
    sy0, sy1 = max(0, y_start), min(h_buf, y_end)
    for idx, ch in enumerate(chars):
        im = Image.new("RGB", (w_buf, h_buf), (255, 255, 255))
        ImageDraw.Draw(im).text((draw_x, draw_y), ch, fill=(0, 0, 0), font=font)
        ink_full = np.clip((255.0 - np.array(im, dtype=np.float32)) / 255.0, 0.0, 1.0)
        if sy1 > sy0:
            out[idx, sy0 - y_start : sy0 - y_start + (sy1 - sy0), :, :] = ink_full[sy0:sy1, draw_x : draw_x + box_w, :]
    return out, box_w, adv_w


def render_text_crop_rgb(text: str, font_face: str, weight: int, font_height: int) -> Optional[np.ndarray]:
    """Render an arbitrary string onto a tight cropped (h, w, 3) float32 ink array (for GT font scoring & probes)."""
    ah = abs(font_height)
    w_buf = max(200, len(text) * ah + 40)
    h_buf = max(56, ah * 3)

    if HAS_WIN32:
        hdc_screen = win32gui.GetDC(0)
        hdc = win32ui.CreateDCFromHandle(hdc_screen)
        memdc = hdc.CreateCompatibleDC()
        bmp = win32ui.CreateBitmap()
        bmp.CreateCompatibleBitmap(hdc, w_buf, h_buf)
        memdc.SelectObject(bmp)
        lf = win32gui.LOGFONT()
        lf.lfHeight = font_height
        lf.lfWeight = weight
        lf.lfQuality = 6
        lf.lfFaceName = font_face
        hf = win32gui.CreateFontIndirect(lf)
        hdc_raw = memdc.GetSafeHdc()
        old = win32gui.SelectObject(hdc_raw, hf)
        memdc.SetTextColor(0x000000)
        memdc.SetBkColor(0xFFFFFF)
        memdc.FillSolidRect((0, 0, w_buf, h_buf), 0xFFFFFF)
        memdc.TextOut(10, 10, text)
        arr = np.frombuffer(bmp.GetBitmapBits(True), dtype=np.uint8).reshape(h_buf, w_buf, 4)[:, :, [2, 1, 0]].astype(np.float32)
        win32gui.SelectObject(hdc_raw, old)
        win32gui.DeleteObject(hf)
        memdc.DeleteDC()
        win32gui.DeleteObject(bmp.GetHandle())
        win32gui.ReleaseDC(0, hdc_screen)
        ink = np.clip((255.0 - arr) / 255.0, 0.0, 1.0)
    else:
        fpath = _resolve_linux_font_path(font_face, weight)
        if fpath is None:
            return None
        font = ImageFont.truetype(fpath, size=max(8, ah))
        im = Image.new("RGB", (w_buf, h_buf), (255, 255, 255))
        ImageDraw.Draw(im).text((10, 10), text, fill=(0, 0, 0), font=font)
        ink = np.clip((255.0 - np.array(im, dtype=np.float32)) / 255.0, 0.0, 1.0)

    luma = ink.mean(axis=2)
    ys = np.where((luma > 0.12).any(axis=1))[0]
    xs = np.where((luma > 0.12).any(axis=0))[0]
    if len(ys) == 0 or len(xs) == 0:
        return None
    return ink[ys[0] : ys[-1] + 1, xs[0] : xs[-1] + 1, :].copy()


def render_line_exact(text: str, font_face: str, weight: int, font_height: int, quality: int,
                      bg: Tuple[int, int, int], fg: Tuple[int, int, int]) -> Optional[np.ndarray]:
    """`text` drawn by GDI TextOut exactly as a program would draw it (whole string: kerning and ClearType bleed
    between letters included) in its colours: (h, w, 3) int16 screen pixels, ~10 px of background around."""
    if not HAS_WIN32:
        return None
    ah = abs(font_height)
    w_buf, h_buf = len(text) * ah + 40, ah * 2 + 20
    hdc_screen = win32gui.GetDC(0)
    hdc = win32ui.CreateDCFromHandle(hdc_screen)
    memdc = hdc.CreateCompatibleDC()
    bmp = win32ui.CreateBitmap()
    bmp.CreateCompatibleBitmap(hdc, w_buf, h_buf)
    memdc.SelectObject(bmp)
    lf = win32gui.LOGFONT()
    lf.lfHeight, lf.lfWeight, lf.lfQuality, lf.lfFaceName = font_height, weight, quality, font_face
    hf = win32gui.CreateFontIndirect(lf)
    hdc_raw = memdc.GetSafeHdc()
    old = win32gui.SelectObject(hdc_raw, hf)
    memdc.FillSolidRect((0, 0, w_buf, h_buf), bg[0] | bg[1] << 8 | bg[2] << 16)
    memdc.SetTextColor(fg[0] | fg[1] << 8 | fg[2] << 16)
    memdc.SetBkMode(1)  # transparent
    memdc.TextOut(10, 10, text)
    arr = np.frombuffer(bmp.GetBitmapBits(True), dtype=np.uint8).reshape(h_buf, w_buf, 4)[:, :, [2, 1, 0]].astype(np.int16)
    win32gui.SelectObject(hdc_raw, old)
    win32gui.DeleteObject(hf)
    memdc.DeleteDC()
    win32gui.DeleteObject(bmp.GetHandle())
    win32gui.ReleaseDC(0, hdc_screen)
    return arr


def font_supports_hangul(font_face: str) -> bool:
    """Fast check (~1ms) whether `font_face` renders distinct Hangul glyphs ('가' != '나')."""
    a = render_text_crop_rgb("가", font_face, 400, -18)
    b = render_text_crop_rgb("나", font_face, 400, -18)
    if a is None or b is None:
        return False
    mh = min(a.shape[0], b.shape[0])
    mw = min(a.shape[1], b.shape[1])
    if mh < 5 or mw < 5:
        return False
    return float(np.mean(np.abs(a[:mh, :mw] - b[:mh, :mw]))) > 0.02


def measure_probe_char_height(font_face: str, weight: int, use_hangul: bool) -> float:
    """Measure rendered active height of 'H' or '한' at lfHeight=-20 for exact lfHeight calculation."""
    ch = "한" if use_hangul else "H"
    crop = render_text_crop_rgb(ch, font_face, weight, -20)
    if crop is None:
        return 18.0 if use_hangul else 14.0
    luma = crop.mean(axis=2)
    ys = np.where((luma > 0.30).any(axis=1))[0]
    return float(ys[-1] - ys[0] + 1) if len(ys) else float(crop.shape[0])
