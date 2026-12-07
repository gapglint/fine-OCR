"""Second check for screen captures of Chromium-drawn text (Edge, Chrome and apps built on them).

GDI templates cannot reproduce Chromium's text rasteriser (glyphs at 1/64 px layout positions, its own gamma), so such
captures mostly go to review. Here a review cell's reading is drawn again by the Edge installed on this PC (headless,
a local page, no network) at all 64 sub-pixel start positions. The reading is accepted only when
  - one of those drawings reproduces the cell's pixels (every channel within PIX_TOL), and
  - no look-alike reading (one character swapped within a CONFUSABLE group) reproduces them too.
A look-alike that matches alone replaces the reading. A capture from another renderer, PC setting, zoom or font
version matches nothing and stays in review."""
import html
import itertools
import os
import shutil
import atexit
import queue
import subprocess
import threading
import tempfile
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image

PHASES = 64  # Chromium lays text out in 1/64 px units: every start position within a device pixel
PROBE = (0, 16, 32, 48)  # first pass: the ink box size barely depends on the phase
# A lossy (JPEG) cell is compared in luma within a tolerance set by the file's quality, and another reading within
# twice that blocks a unique match. Worst luma noise on drawn text: q90 16, q85 28, q80 35, q75 39, q70 48, q60 70.
# Latin look-alikes outside look_alikes: none within 80 (10 fonts); Hangul: see HANGUL_MIN_PX_LOSSY.
LOSSY_TOL = ((90, 20), (75, 40))  # (lowest quality, tolerance); below 75 or unknown: 20, nearly all left to review


def lossy_tol(quality: Optional[int]) -> int:
    return next((t for q, t in LOSSY_TOL if quality is not None and quality >= q), LOSSY_TOL[0][1])
PIX_TOL = 20  # per channel; the same page drawn by headless and windowed Edge differs by <= 6
INK = 60  # |pixel - background| summed over RGB: ink, as in the web cell crops
SCALES = (1.0, 1.25, 1.5, 1.75, 2.0)  # Windows display scaling
MAX_PAGE_PX = 7000  # screenshot height limit per launch (device px)
MAX_PAGE_AREA = 24e6  # and pixel count
LAUNCH_TIMEOUT_S = 60
# parallel Edge launches; FINE_OCR_EDGE_JOBS lowers it (a test suite next to other work, a slow PC)
EDGE_JOBS = max(1, int(os.environ.get("FINE_OCR_EDGE_JOBS") or max(2, min(6, (os.cpu_count() or 4) // 2))))
CONFUSABLE = [
    "Il1|i!j", "O0oDQ", "S5s", "B83", "Z2z", "G6C", "gq9", "uvμµ", "nh", "ceo", ".,·", "-–—−_~",
    "'’`‘", "\"“”", ":;", "x×X", "°ºo", "([{", ")]}", "/\\|", "rt", "fr", "EF", "PR", "MN", "VW",
    "KX", "UV", "vy",
    # browser text read by GDI templates (held-out tables: Arial '|' as ']', '6' as '8', Times 'f' as 't', '7' as '/')
    "|[]", "]j", "68", "ft", "7/", "|'", "=–-",
]
_SWAPS: Dict[str, str] = {}
for _g in CONFUSABLE:
    for _ch in _g:
        _SWAPS[_ch] = _SWAPS.get(_ch, "") + _g.replace(_ch, "")

_BROWSER_PATHS = [
    r"%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe",
    r"%ProgramFiles%\Microsoft\Edge\Application\msedge.exe",
    r"%LOCALAPPDATA%\Microsoft\Edge\Application\msedge.exe",
    r"%ProgramFiles%\Google\Chrome\Application\chrome.exe",
    r"%ProgramFiles(x86)%\Google\Chrome\Application\chrome.exe",
    r"%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe",
]

Font = tuple  # (family, weight, css px, device scale[, look]): look = a key of LOOKS, "" when left out
# the text rendering of another PC: its ClearType contrast / gamma (ClearType tuner) or grayscale smoothing.
# Tried only for a font this PC's default drawing fits in size but not in pixels (see fit_looks)
LOOKS = {"": []}
for _c in (0, 50, 100, 150, 200, 300):
    for _g in (1400, 1800, 2200):
        LOOKS[f"c{_c}g{_g}"] = [f"--text-contrast={_c}", f"--text-gamma={_g}"]
LOOKS["gray"] = ["--disable-lcd-text"]
# fit_looks: mean |cell - level-mapped default drawing| of the best sized cell. Other-PC captures 0 - 7.5 (contrast
# 50 / 200, gamma 1400 / 2200, PNG and PDF); a GDI document's resampled pages 7 - 29, 13 of 17 above 13
TONE_MAX = 10.0
LOOK_LEADS = range(3)  # calibration cells tried as the first one, at most


def look(f: Font) -> str:
    return f[4] if len(f) > 4 else ""
Item = Tuple[str, Font, Tuple[Tuple[int, int, int], Tuple[int, int, int]]]  # text, font, (background, text colour)


def find_browser() -> Optional[str]:
    if os.environ.get("FINE_OCR_BROWSER_CHECK", "1") == "0":
        return None
    for p in _BROWSER_PATHS:
        p = os.path.expandvars(p)
        if "%" not in p and os.path.isfile(p):
            return p
    return None


# Hangul syllables: one jamo swapped within a group of similar shapes (13 px Malgun Gothic draws e.g. 혻 / 흓 within
# 40 levels of each other). Indices: initial 0-18, vowel 0-20, final 0-27 (0 = none), syllable = 0xAC00 + (L*21+V)*28+T.
_KO_L = [{0, 1, 15}, {2, 5}, {3, 4, 16, 5}, {6, 7, 8, 17}, {9, 10, 12, 13, 14}, {11, 18}]
_KO_V = [{8, 12, 13, 17, 18}, {0, 2, 4, 6, 20}, {1, 3, 5, 7}, {9, 14}, {10, 15}, {11, 16, 19}]
_KO_T = [{0, 1, 2, 3, 24}, {0, 4, 5, 6}, {0, 7, 8, 22, 23, 25}, {8, 9, 10, 11, 12, 13, 14, 15}, {0, 16, 17, 18, 26},
         {0, 19, 20}, {0, 21, 27}]


# Smallest device px per face whose 11,172 syllables were scanned for twins outside _hangul_alikes and found none.
# Below it (Gulim / Dotum 10 px draw embedded bitmaps: different syllables, identical pixels) and in faces never
# scanned, a reading with Hangul is not confirmed.
HANGUL_MIN_PX = {"malgun gothic": 10, "맑은 고딕": 10, "batang": 10, "바탕": 10, "gulim": 11, "굴림": 11,
                 "dotum": 11, "돋움": 11, "new gulim": 12, "새굴림": 12, "noto sans kr": 10, "noto serif kr": 10,
                 "nanumgothic": 10, "나눔고딕": 10, "gulimche": 11, "굴림체": 11, "dotumche": 11, "돋움체": 11,
                 "batangche": 10, "바탕체": 10, "gungsuh": 10, "궁서": 10, "gungsuhche": 10, "궁서체": 10,
                 "hy중고딕": 10, "hy신명조": 10, "hy견명조": 10,
                 # a Latin face: Edge draws the Hangul with its fallback font, scanned under the Latin name
                 "arial": 10, "segoe ui": 10, "times new roman": 10}
HANGUL_MIN_PX_BOLD = {"malgun gothic": 10, "맑은 고딕": 10}  # the only bold face scanned
# the same scan in luma within 40 (twice the quality-90 tolerance); within 80 Malgun Gothic 13 px has twins outside
# _hangul_alikes (뭊 / 믗), so Hangul on a page with the wider tolerance stays in review
HANGUL_MIN_PX_LOSSY = {"malgun gothic": 12, "맑은 고딕": 12}


def _hangul_unproven(text: str, font: Font, lossy: int = 0) -> bool:
    table = {} if lossy > LOSSY_TOL[0][1] else HANGUL_MIN_PX_LOSSY if lossy else HANGUL_MIN_PX_BOLD if font[1] >= 600 else HANGUL_MIN_PX
    least = table.get(font[0].lower(), 1e9)
    return any("가" <= ch <= "힣" for ch in text) and font[2] * font[3] < least


def _hangul_alikes(ch: str) -> List[str]:
    n = ord(ch) - 0xAC00
    if not 0 <= n < 11172:
        return []
    L, V, T = n // 588, n % 588 // 28, n % 28
    out = set()
    for groups, part in ((_KO_L, 0), (_KO_V, 1), (_KO_T, 2)):
        cur = (L, V, T)[part]
        for g in groups:
            if cur in g:
                for x in g - {cur}:
                    l, v, t = [x if i == part else (L, V, T)[i] for i in range(3)]
                    out.add(chr(0xAC00 + (l * 21 + v) * 28 + t))
    return sorted(out)


MULTI = [("rn", "m"), ("m", "rn"), ("ni", "m"), ("m", "ni"), ("in", "m"), ("m", "in"), ("cl", "d"), ("d", "cl"), ("vv", "w"), ("w", "vv"), ("hn", "m"), ("ri", "n"), ("li", "h")]
MAX_SPACE_EDIT_LEN = 32
STROKES = "Ili"  # GDI templates misread several of these in one browser word ('Rlse tlme', 'SuppIy voItage')
MAX_STROKE_SPOTS = 3  # every combination is drawn: 3 ** 3 = 27 readings at most


def look_alikes(text: str) -> List[str]:
    """One look-alike letter swapped."""
    out = [text[:i] + alt + text[i + 1 :] for i, ch in enumerate(text) for alt in list(_SWAPS.get(ch, "")) + _hangul_alikes(ch)]
    return [t for t in dict.fromkeys(out) if t != text]


def more_alikes(text: str) -> List[str]:
    """Bigger misreads, tried only for cells no single swap explains: letter pairs, word spaces, several I l i."""
    out = []
    for a, b in MULTI:  # letter pairs read as one letter and back ('nurnber')
        i = text.find(a)
        while i >= 0:
            out.append(text[:i] + b + text[i + len(a) :])
            i = text.find(a, i + 1)
    if len(text) <= MAX_SPACE_EDIT_LEN:  # a word space lost or invented between two letters ('Supplyvoltage')
        out += [text[:i] + " " + text[i:] for i in range(1, len(text)) if text[i - 1] != " " != text[i]]
        out += [text[:i] + text[i + 1 :] for i in range(1, len(text) - 1) if text[i] == " "]
    spots = [i for i, ch in enumerate(text) if ch in STROKES]
    if 2 <= len(spots) <= MAX_STROKE_SPOTS:
        for combo in itertools.product(STROKES, repeat=len(spots)):
            t = list(text)
            for i, ch in zip(spots, combo):
                t[i] = ch
            out.append("".join(t))
    single = set(look_alikes(text))
    return [t for t in dict.fromkeys(out) if t != text and t not in single]


def _width_css(text: str, px: float) -> int:
    return int(sum(px * (1.05 if ord(c) >= 0x1100 else 0.75) for c in text)) + 16


def _render_page(browser: str, work: str, items: Sequence[Item], phases: Sequence[int], scale: float, tag: str,
                 flags: Sequence[str] = (), profile: Optional[str] = None):
    """Draw every item once per phase, phases side by side. Returns [item][phase] device-pixel crops."""
    px = max(f[2] for _, f, _ in items)
    rh = int(px * 1.8) + 8  # css row height
    cw = max(_width_css(t, f[2]) for t, f, _ in items)  # css cell width
    parts = []
    for i, (text, (fam, weight, size, *_), (bg, fg)) in enumerate(items):
        fam_css = "".join(c for c in fam if c not in "\\'\"<>&;{}")  # a face name goes into a style attribute
        style = f'font:{"bold " if weight >= 600 else ""}{size}px \'{fam_css}\';color:#{fg[0]:02x}{fg[1]:02x}{fg[2]:02x};white-space:pre;line-height:normal'
        for j, k in enumerate(phases):
            parts.append(
                f'<div style="position:absolute;top:{i * rh}px;left:{j * cw}px;width:{cw}px;height:{rh}px;background:#{bg[0]:02x}{bg[1]:02x}{bg[2]:02x}"></div>'
                f'<div style="position:absolute;top:{i * rh + 3}px;left:{j * cw + 6 + k / (PHASES * scale)}px;{style}">{html.escape(text)}</div>'
            )
    hp = os.path.join(work, f"{tag}.html")
    with open(hp, "w", encoding="utf-8") as f:
        f.write('<!doctype html><meta charset="utf-8"><body style="margin:0;background:#fff">' + "".join(parts) + "</body>")
    out = os.path.join(work, f"{tag}.png")
    # window at least 400 x 300: headless Edge never paints a ~30 px tall one (hangs)
    proc = subprocess.Popen(
        [browser, "--headless", "--disable-gpu", "--hide-scrollbars", "--no-first-run", "--no-default-browser-check",
         "--disable-extensions", "--disable-sync", "--disable-background-networking", "--mute-audio",
         # offline: every request goes to a dead local proxy and no name resolves (the page is a local file)
         "--proxy-server=127.0.0.1:9", "--host-resolver-rules=MAP * ~NOTFOUND", "--disable-component-update",
         "--disable-domain-reliability", "--no-pings", "--disable-client-side-phishing-detection",
         "--disable-features=msSmartScreenProtection,OptimizationHints,Translate,MediaRouter,AutofillServerCommunication",
         *flags, f"--force-device-scale-factor={scale}", f"--user-data-dir={profile or os.path.join(work, 'profile_' + tag)}",
         f"--screenshot={out}", f"--window-size={max(400, len(phases) * cw)},{max(300, len(items) * rh)}", "file:///" + hp.replace("\\", "/")],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    try:
        proc.wait(timeout=LAUNCH_TIMEOUT_S)
    except subprocess.TimeoutExpired:  # a hung browser: end it with its child processes; these items match nothing
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if profile:  # a killed browser can leave its profile locked: the next launch of this slot starts afresh
            shutil.rmtree(profile, ignore_errors=True)
    if not os.path.exists(out):
        return [[np.zeros((1, 1, 3), np.int16)] * len(phases) for _ in items]
    img = np.asarray(Image.open(out).convert("RGB")).astype(np.int16)
    return [
        [img[int(np.ceil(i * rh * scale)) : int((i + 1) * rh * scale), int(np.ceil(j * cw * scale)) : int((j + 1) * cw * scale)]
         for j in range(len(phases))]
        for i in range(len(items))
    ]


_slots: Optional["queue.Queue[str]"] = None
_slots_lock = threading.Lock()


def _profile_slots() -> "queue.Queue[str]":
    """EDGE_JOBS browser profiles for the whole process, each used by one launch at a time: a new profile per launch
    costs a first-run setup (~15 child processes, files the virus scanner reads), and calls running side by side
    share the limit."""
    global _slots
    with _slots_lock:
        if _slots is None:
            d = tempfile.mkdtemp(prefix=f"fine_ocr_web_{os.getpid()}_edge_profiles_")  # pid: see web.remove_stale_temp_dirs
            atexit.register(shutil.rmtree, d, True)
            _slots = queue.Queue()
            for k in range(EDGE_JOBS):
                _slots.put(os.path.join(d, f"s{k}"))
        return _slots


def render_all(browser: str, items: Sequence[Item], phases: Sequence[int], consume=None) -> List[List[np.ndarray]]:
    """[item][phase] crops. Items are grouped by device scale and split into launches run in parallel.
    With consume(item index, crops) each launch's crops are handed over as they come and not kept (thousands of
    candidates at 64 phases fill the RAM); the result is then empty lists."""
    if not items:
        return []
    work = tempfile.mkdtemp(prefix=f"fine_ocr_web_{os.getpid()}_edge_")  # pid: see web.remove_stale_temp_dirs
    try:
        jobs = []
        for scale, lk in sorted({(f[3], look(f)) for _, f, _ in items}):  # one launch per scale and look
            idx = sorted((i for i, (_, f, _) in enumerate(items) if (f[3], look(f)) == (scale, lk)), key=lambda i: len(items[i][0]))
            j = 0
            while j < len(idx):  # rows per launch: by the widest text so far, within height and area limits
                n = 1
                while j + n < len(idx):
                    sub = [items[i] for i in idx[j : j + n + 1]]
                    px = max(f[2] for _, f, _ in sub)
                    rh = (int(px * 1.8) + 8) * scale
                    cw = max(_width_css(t, f[2]) for t, f, _ in sub) * scale * len(phases)
                    if (n + 1) * rh > MAX_PAGE_PX or (n + 1) * rh * cw > MAX_PAGE_AREA:
                        break
                    n += 1
                jobs.append((scale, lk, idx[j : j + n]))
                j += n
        out: List[List[np.ndarray]] = [[] for _ in items]
        slots = _profile_slots()

        def run(n):
            scale, lk, idx = jobs[n]
            prof = slots.get()
            try:
                pages = _render_page(browser, work, [items[i] for i in idx], phases, scale, f"p{n}", LOOKS[lk], prof)
            finally:
                slots.put(prof)
            for i, crops in zip(idx, pages):
                if consume is None:
                    out[i] = crops
                else:
                    consume(i, crops)

        with ThreadPoolExecutor(max_workers=EDGE_JOBS) as ex:
            list(ex.map(run, range(len(jobs))))
        return out
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _ink_box(a: np.ndarray, bg) -> Optional[Tuple[int, int, int, int]]:
    ys, xs = np.where(np.abs(a - np.asarray(bg, np.int16)).sum(axis=2) > INK)
    if not len(ys):
        return None
    return ys.min(), ys.max() + 1, xs.min(), xs.max() + 1


def background(crop: np.ndarray) -> Tuple[int, int, int]:
    edge = np.concatenate([crop[0], crop[-1], crop[:, 0], crop[:, -1]])
    return tuple(int(v) for v in np.median(edge, axis=0))


def _luma(a: np.ndarray) -> np.ndarray:
    """Rec. 601 luma in all three channels: JPEG keeps it (q90: <= 14 levels off) while 4:2:0 chroma subsampling
    smears ClearType's colour fringes by 100+ levels."""
    a = a.astype(np.int32)  # int16 crops: 255 * 587 overflows
    y = (a[..., 0] * 299 + a[..., 1] * 587 + a[..., 2] * 114 + 500) // 1000
    return np.repeat(y[..., None], 3, axis=-1).astype(np.int16)


def _max_diff(crop: np.ndarray, bg, drawn: np.ndarray) -> Optional[int]:
    """Largest |diff| around the ink of two same-size ink boxes, else None."""
    a, b = _ink_box(crop, bg), _ink_box(drawn, bg)
    if a is None or b is None or (a[1] - a[0], a[3] - a[2]) != (b[1] - b[0], b[3] - b[2]):
        return None
    if min(a[0], a[2], b[0], b[2]) < 1 or a[1] >= crop.shape[0] or a[3] >= crop.shape[1]             or b[1] >= drawn.shape[0] or b[3] >= drawn.shape[1]:
        return None
    return int(np.abs(crop[a[0] - 1 : a[1] + 1, a[2] - 1 : a[3] + 1] - drawn[b[0] - 1 : b[1] + 1, b[2] - 1 : b[3] + 1]).max())


def match_error(crop: np.ndarray, bg, drawn: np.ndarray, tol: int = PIX_TOL) -> Optional[float]:
    """Mean |diff| (0..255) when `drawn` reproduces `crop` within tol everywhere around the ink, else None."""
    a, b = _ink_box(crop, bg), _ink_box(drawn, bg)
    if a is None or b is None or (a[1] - a[0], a[3] - a[2]) != (b[1] - b[0], b[3] - b[2]):
        return None
    if min(a[0], a[2], b[0], b[2]) < 1 or a[1] >= crop.shape[0] or a[3] >= crop.shape[1] \
            or b[1] >= drawn.shape[0] or b[3] >= drawn.shape[1]:
        return None  # one background pixel around the ink on every side is compared too
    d = np.abs(crop[a[0] - 1 : a[1] + 1, a[2] - 1 : a[3] + 1] - drawn[b[0] - 1 : b[1] + 1, b[2] - 1 : b[3] + 1])
    return float(d.mean()) if d.max() <= tol else None


def _boxes(drawings: List[np.ndarray], bg) -> List[Optional[Tuple[int, int, int, int]]]:
    """_ink_box of every drawing of one item at once (the phase crops differ by at most a pixel in size)."""
    h = min(d.shape[0] for d in drawings); w = min(d.shape[1] for d in drawings)
    ink = sum(bg) - np.stack([d[:h, :w] for d in drawings]).sum(axis=3) > INK  # dark text on its background
    rows, cols = ink.any(axis=2), ink.any(axis=1)
    out = []
    for r, c in zip(rows, cols):
        if not r.any():
            out.append(None)
        else:
            out.append((int(r.argmax()), int(h - r[::-1].argmax()), int(c.argmax()), int(w - c[::-1].argmax())))
    return out


def _matches(browser: str, pairs: List[Tuple[int, Item]], prepared, near: Optional[set] = None) -> Dict[int, float]:
    """pairs: (cell index, item) -> {pair index: mean error} for items some phase reproduces.
    Probe phases first; all 64 only for items whose ink box height fits and width is within a pixel.
    Lossy cells (JPEG) are compared in luma within their tolerance; `near` gets the pairs a lossy cell's drawing
    comes within twice that of (a reading that close blocks another one's unique match)."""
    cell_box = [_ink_box(p[0], p[1]) for p in prepared]

    def look_as(ci, dr):
        return [_luma(d) for d in dr] if prepared[ci][4] else dr

    def size(b):
        return (b[1] - b[0], b[3] - b[2])

    keep = set()

    def probe(n, dr):
        ci = pairs[n][0]
        ah, aw = size(cell_box[ci])
        if any(b and size(b)[0] == ah and abs(size(b)[1] - aw) <= 1 for b in _boxes(look_as(ci, dr), prepared[ci][1])):
            keep.add(n)

    render_all(browser, [it for _, it in pairs], PROBE, probe)
    kept = sorted(keep)
    out: Dict[int, float] = {}

    def full(k, dr):
        n = kept[k]
        ci = pairs[n][0]
        crop, bg = prepared[ci][:2]
        dr = look_as(ci, dr)
        want = size(cell_box[ci])
        errs = [e for d, b in zip(dr, _boxes(dr, bg)) if b and size(b) == want and (e := match_error(crop, bg, d, prepared[ci][4] or PIX_TOL)) is not None]
        if errs:
            out[n] = min(errs)
        if near is not None and prepared[ci][4] and any(
                b and size(b) == want and (m := _max_diff(crop, bg, d)) is not None and m <= 2 * prepared[ci][4]
                for d, b in zip(dr, _boxes(dr, bg))):
            near.add(n)

    render_all(browser, [pairs[n][1] for n in kept], range(PHASES), full)
    return out


def font_candidates(face: str, weight: int, em_px: float) -> List[Font]:
    """CSS sizes (half px, whole pt) at each display scale whose device em is within 1.5 px of em_px."""
    sizes = {s / 2 for s in range(8, 160)} | {round(p * 4 / 3, 4) for p in range(6, 60)}
    return [(face, weight, s, scale) for scale in SCALES for s in sorted(sizes) if abs(s * scale - em_px) <= 1.5]


def text_colour(crop: np.ndarray) -> Tuple[int, int, int]:
    """The darkest pixel: a stroke pixel the text covers fully has the text colour (#333, #555 on web pages)."""
    px = crop.reshape(-1, 3)
    c = px[int(px.sum(axis=1).argmin())]
    return (0, 0, 0) if int(c.sum()) <= 24 else tuple(int(v) for v in c)


def _prepare(crop: np.ndarray, text: str, lossy: int = 0):
    """(compared crop, its background, text, text colour, lossy tolerance or 0, drawing background); a lossy (JPEG)
    crop is compared in luma, its colours are read and drawn from the original. lossy True means 20 (quality 90)."""
    bg = background(crop)
    ok = bool(text) and _ink_box(crop, bg) is not None and np.abs(crop - np.asarray(bg, np.int16)).sum(axis=2).max() > 300
    if not ok:
        return None  # needs dark ink on a light background
    if not lossy:
        return (crop, bg, text, text_colour(crop), 0, bg)
    lc = _luma(crop)
    return (lc, background(lc), text, text_colour(crop), int(lossy) if lossy is not True else LOSSY_TOL[0][1], bg)


def _fit_hits(browser: str, groups) -> Dict[tuple, Dict[Font, set]]:
    """key -> {font: indices of the calibration cells that font reproduces}"""
    prepared, pairs, owner = [], [], []
    for key, (fonts, cells) in groups.items():
        for n, cell in enumerate(cells):
            p = _prepare(*cell)
            if p is not None:
                prepared.append(p)
                pairs += [(len(prepared) - 1, (p[2], f, (p[5], p[3]))) for f in fonts]
                owner += [(key, n)] * len(fonts)
    hits: Dict[tuple, Dict[Font, set]] = {k: {} for k in groups}
    for n in _matches(browser, pairs, prepared):
        key, cell = owner[n]
        hits[key].setdefault(pairs[n][1][1], set()).add(cell)
    return hits


def fit_fonts(browser: str, groups: Dict[tuple, Tuple[List[Font], List[Tuple[np.ndarray, str]]]]) -> Dict[tuple, List[Font]]:
    """groups: key -> (candidate fonts, up to 4 calibration cells, best first). Per key, the two browser sizes /
    scales that reproduce the most calibration cells, plus one per weight or size needed for a cell those miss (a
    bold header over regular rows); [] when none does. The first cell alone is tried first: a GDI capture is
    dropped after one round. All keys share the same browser launches."""
    first = _fit_hits(browser, {k: (f, c[:1]) for k, (f, c) in groups.items()})
    # the rest: the first cell's fonts and the other weight at the same sizes (bold header over regular rows)
    rest = {k: (list(dict.fromkeys(g for f in first[k] for g in (f, (f[0], 1100 - f[1]) + tuple(f[2:])))), c[1:])
            for k, (f, c) in groups.items() if first[k] and len(c) > 1}
    more = _fit_hits(browser, rest) if rest else {}
    out = {}
    for k in groups:
        h = {f: set(c) for f, c in first[k].items()}
        for f, c in more.get(k, {}).items():
            h.setdefault(f, set()).update(n + 1 for n in c)
        best = sorted(h, key=lambda f: -len(h[f]))
        pick = best[:2]
        covered = set().union(*(h[f] for f in pick)) if pick else set()
        for f in best[2:]:
            if len(pick) < 4 and h[f] - covered:
                pick.append(f)
                covered |= h[f]
        out[k] = pick
    return out


def no_fringe(crops) -> bool:
    """Text without ClearType colour fringes (ClearType off, remote desktop, a browser with LCD text off): on ink
    pixels the channels differ by a few levels at most (ClearType text: 40+)."""
    spread = []
    for c in crops:
        px = c.reshape(-1, 3).astype(np.int16)
        ink = np.abs(px - np.median(px, axis=0)).sum(axis=1) > 120
        spread.append(px[ink].max(axis=1) - px[ink].min(axis=1))
    s = np.concatenate(spread) if spread else np.zeros(0)
    return s.size >= 50 and float(np.percentile(s, 95)) <= 12


def _tone_residual(crop: np.ndarray, cb, drawn: np.ndarray, db) -> float:
    """Mean |crop - g(drawn)| over the ink box, g the best per-channel level-to-level map: another PC's contrast and
    gamma remap the levels of the same drawing, a resampled or GDI-drawn page also moves where the ink is."""
    h, w = min(cb[1] - cb[0], db[1] - db[0]) + 2, min(cb[3] - cb[2], db[3] - db[2]) + 2
    a = crop[max(cb[0] - 1, 0):, max(cb[2] - 1, 0):][:h, :w].astype(np.int64)
    d = drawn[max(db[0] - 1, 0):, max(db[2] - 1, 0):][:h, :w].astype(np.int64)
    h, w = min(a.shape[0], d.shape[0]), min(a.shape[1], d.shape[1])
    a, d = a[:h, :w].reshape(-1, 3), d[:h, :w].reshape(-1, 3)
    err = 0.0
    for c in range(3):
        n = np.bincount(d[:, c], minlength=256)
        mean = np.bincount(d[:, c], weights=a[:, c], minlength=256) / np.maximum(n, 1)
        err += float(np.abs(a[:, c] - mean[d[:, c]]).mean())
    return err / 3


def fit_looks(browser: str, groups: Dict[tuple, Tuple[List[Font], List[Tuple[np.ndarray, str]]]]) -> Dict[tuple, List[Font]]:
    """For keys fit_fonts left without a font: a capture from another PC. Per calibration cell, the fonts whose
    default drawing of the reading has the cell's ink box size (+-1: size and scale right, pixels not; a misread
    cell fits none) are tried in every LOOKS rendering, the cells that fitted a size first."""
    sized: Dict[tuple, Dict[Font, set]] = {}
    prepared, pairs, owner = [], [], []
    for key, (fonts, cells) in groups.items():
        for n, cell in enumerate(cells):
            p = _prepare(*cell)
            if p is None:
                continue
            prepared.append(p)
            pairs += [(len(prepared) - 1, (p[2], f, (p[5], p[3]))) for f in fonts]
            owner += [(key, n)] * len(fonts)
    boxes = [_ink_box(p[0], p[1]) for p in prepared]
    tone: Dict[tuple, float] = {}

    def probe(n, dr):
        ci = pairs[n][0]
        h, w = boxes[ci][1] - boxes[ci][0], boxes[ci][3] - boxes[ci][2]
        # +-1: another contrast moves the faintest edge pixels across the ink threshold
        if prepared[ci][4]:
            dr = [_luma(d) for d in dr]
        bs = _boxes(dr, prepared[ci][1])
        if any(b and abs(b[1] - b[0] - h) <= 1 and abs(b[3] - b[2] - w) <= 1 for b in bs):
            key, cell = owner[n]
            sized.setdefault(key, {}).setdefault(pairs[n][1][1], set()).add(cell)
            r = min(_tone_residual(prepared[ci][0], boxes[ci], d, b) for d, b in zip(dr, bs) if b)
            tone[key] = min(r, tone.get(key, r))

    render_all(browser, [it for _, it in pairs], PROBE, probe)
    # each sized cell in turn leads the fit (a misread one fits no look); keys fit independently, so all leads share
    # one set of launches (one per look: launches, not items, cost the time) and the earliest lead that fits wins
    tries = {}
    for k, fs in sized.items():
        good = sorted(set().union(*fs.values()))
        # no colour fringe: grayscale smoothing only; a fringe: ClearType looks only
        gray = no_fringe([c[0] for c in groups[k][1]])  # cells: (crop, text[, lossy])
        fonts = [tuple(f[:4]) + (lk,) for f in fs for lk in LOOKS if lk and (lk == "gray") == gray]
        lossy = any(len(c) > 2 and c[2] for c in groups[k][1])  # JPEG: more misread cells, every sized one leads
        # no level map turns the default (ClearType) drawing into the cell: no ClearType look will. Grayscale and
        # JPEG cells differ from it anyway, they keep the search
        if not gray and not lossy and tone.get(k, 0.0) > TONE_MAX:
            continue
        for rnd, lead in enumerate(good if lossy else good[:len(LOOK_LEADS)]):
            tries[(k, rnd)] = (fonts, [groups[k][1][lead]] + [c for n, c in enumerate(groups[k][1]) if n != lead])
    fits = fit_fonts(browser, tries) if tries else {}
    out: Dict[tuple, List[Font]] = {}
    for (k, rnd) in sorted(tries, key=lambda t: t[1]):
        if fits[(k, rnd)] and k not in out:
            out[k] = fits[(k, rnd)]
    return out


def verify(browser: str, cells: List[Tuple[np.ndarray, str, List[Font]]],
           first_round: bool = False) -> List[Union[None, bool, Tuple[str, float]]]:
    """Per cell: (accepted reading, mean error) when exactly one of the reading and its look-alikes reproduces the
    pixels in one of the cell's fitted fonts; False when checked but none or several do; None when the cell cannot
    be checked (no fitted font, no dark ink). Cells nothing reproduces get a second round with bigger misreads
    (more_alikes); a single swap that twins with the reading was already seen in the first. All cells share the
    same browser launches. A cell may carry a 4th element, lossy (JPEG page: its tolerance): compared in luma, and a
    reading that comes within twice the tolerance blocks another's unique match (the truth among the candidates, its JPEG
    noise pushed past PIX_TOL, cannot let a look-alike through)."""
    prepared, where = [], []
    for ci, (crop, text, fonts, *lossy) in enumerate(cells):
        p = _prepare(crop, text, lossy[0] if lossy else 0) if fonts else None
        if p is not None:
            prepared.append(p)
            where.append(ci)
    found: Dict[int, Dict[str, float]] = {}
    close: Dict[int, set] = {}  # lossy cells: readings within the guard band

    def run(todo, cands, fonts):
        pairs = [(i, (cand, f, (prepared[i][5], prepared[i][3]))) for i in todo
                 for cand in cands(prepared[i][2]) for f in fonts(cells[where[i]][2])]
        near: set = set()
        for n, e in _matches(browser, pairs, prepared, near).items():
            i, (cand, _, _) = pairs[n]
            found.setdefault(i, {})[cand] = min(e, found.get(i, {}).get(cand, e))
        for n in near:
            close.setdefault(pairs[n][0], set()).add(pairs[n][1][0])

    # the two best fonts first; the others (a bold header's weight) only for cells those leave unexplained
    run(range(len(where)), lambda t: [t] + look_alikes(t), lambda f: f[:2])
    rest = [i for i in range(len(where)) if i not in found and not first_round]  # first_round: a quick probe
    run(rest, lambda t: [t] + look_alikes(t), lambda f: f[2:])
    run([i for i in rest if i not in found], more_alikes, lambda f: f)
    result: List[Union[None, bool, Tuple[str, float]]] = [None] * len(cells)
    for i, ci in enumerate(where):
        hit = found.get(i, {})
        # exactly one reading reproduces the pixels (lossy: and no other comes within the guard band)
        ok = len(hit) == 1 and close.get(i, set()) <= set(hit) and not any(_hangul_unproven(t, f, prepared[i][4]) for t in hit for f in cells[ci][2])
        result[ci] = next(iter(hit.items())) if ok else False
    return result


if __name__ == "__main__":  # self-check: a drawn string is found again, a look-alike is not
    br = find_browser()
    assert br, "no Edge / Chrome on this PC"
    f = ("Arial", 400, 13.0, 1.0)
    crop = render_all(br, [("Vin=-250nA", f, ((255, 255, 255), (0, 0, 0)))], [37])[0][0]
    assert fit_fonts(br, {"k": ([f, ("Arial", 400, 14.0, 1.0)], [(crop, "Vin=-250nA")])}) == {"k": [f]}
    res = verify(br, [(crop, "Vln=-250nA", [f]), (crop, "Vin=-250nA", []), (crop, "Vin = -250nA", [f])])
    assert res[0] and res[0][0] == "Vin=-250nA" and res[1] is None and res[2] is False, res
    grey = render_all(br, [("Vin=-250nA", f, ((242, 242, 242), (85, 85, 85)))], [11])[0][0]  # #555 text on a zebra row
    assert text_colour(grey) == (85, 85, 85), text_colour(grey)
    g = verify(br, [(grey, "Vin=-250nA", [f])])
    assert g[0] and g[0][0] == "Vin=-250nA", g
    assert "Supply voltage" in more_alikes("Supplyvoltage") and "ab" in more_alikes("a b")
    assert "Part number" in more_alikes("Part nurnber") and "modern" in more_alikes("rnodern")
    assert "Supply voltage" in more_alikes("SuppIy voItage") and "Rise time" in more_alikes("Rlse tlme")
    sup = render_all(br, [("Supply voltage", f, ((255, 255, 255), (0, 0, 0)))], [5])[0][0]
    assert verify(br, [(sup, "SuppIy voItage", [f])])[0][0] == "Supply voltage"  # second round
    for x, y in [("혻", "흓"), ("톩", "툙"), ("홂", "흚"), ("µ", "μ"), ("I", "l")]:  # twins found by a full scan
        assert y in look_alikes(x) and x in look_alikes(y), (x, y)
    print("PASS browser_check", res)
