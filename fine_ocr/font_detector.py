"""Zero-Config 3-Tier Automatic System Font Discovery (EnumFontFamiliesExW + Hangul/Height auto-detection)."""

from __future__ import annotations

import os
import pickle
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from .font_backend import (
    render_line_exact,
    enumerate_system_fonts,
    font_supports_hangul as _font_supports_hangul,
    load_user_fonts,
    measure_probe_char_height,
    render_text_crop_rgb,
)
from .glyph_bank import GlyphBank, MultiFontBank
from .grid_detector import TableGrid, TextLineStrip
from .hangul_bank import HangulBank, no_rare_fallback
from .line_decoder import LineDecoder, MultiFontDecoder

# Tier 1 priority pools (checked first in < 0.15s; Tier 2 sweeps ALL installed Windows fonts automatically!)
TIER1_LATIN_FONTS = [
    "Arial",
    "Calibri",
    "Segoe UI",
    "Tahoma",
    "Verdana",
    "Consolas",
    "Times New Roman",
    "Cambria",
    "Malgun Gothic",
    "Helvetica",
]

TIER1_KOREAN_FONTS = [
    "맑은 고딕",
    "Malgun Gothic",
    "굴림",
    "Gulim",
    "새굴림",
    "돋움",
    "Dotum",
    "바탕",
    "Batang",
    "Noto Sans KR",
    "나눔고딕",
    "NanumGothic",
    "Noto Serif KR",
    # body faces whose Hangul twins were scanned (browser_check.HANGUL_MIN_PX): a 굴림체 table was read as 나눔고딕
    "굴림체",
    "돋움체",
    "바탕체",
    "궁서",
    "궁서체",
    "HY중고딕",
    "HY신명조",
    "HY견명조",
]

# Skip non-text icon/symbol fonts during Tier 2 full-system sweep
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


@dataclass
class DetectedFontProfile:
    font_face: str
    weight: int
    font_height: int
    has_hangul: bool
    score_ncc: float
    score_mae: float
    tier_used: int
    verified_ok: bool
    quality: int = 6  # GDI lfQuality of the templates
    no_screen_font: bool = False  # the fingerprint gate found no installed font that draws these glyph boxes


# Fingerprint gate. A screen capture's glyphs are drawn by a font at a whole pixel size, so most column-connected ink
# runs of a line are exactly as wide and tall as one glyph of that font. Measured best share of matching runs:
# GDI captures 0.41-0.81 (8 fonts, JPEG 75 included), Edge captures 0.69-0.79, pictures scaled into a PDF 0.20-0.21.
# Below FP_MIN no font can reproduce the pixels: the font search (300 candidates, 1-2 minutes) is skipped.
FP_MIN = 0.33  # pictures up to 0.27, real captures from 0.41
_FP_INK = 0.14
_FP_SIZES: Dict[Tuple[str, int, int, bool], frozenset] = {}  # (face, weight, lfHeight, hangul) -> glyph boxes
_FP_LATIN = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz.,:;-_=+()[]%/&#*"
# glyph boxes are measured once per PC and kept: rendering them took ~1 minute for a document's first odd size.
# shortcut: not invalidated when a font file is updated in place; delete the file if a font changes.
_FP_FILE = os.path.join("data", "font_cache", "fp_sizes_v1.pkl")
_FP_LOADED = False


def _fp_load() -> None:
    global _FP_LOADED
    if not _FP_LOADED:
        _FP_LOADED = True
        try:
            with open(_FP_FILE, "rb") as f:
                _FP_SIZES.update(pickle.load(f))
        except Exception:
            pass  # first use or unreadable: measured again


def _fp_save() -> None:
    try:
        os.makedirs(os.path.dirname(_FP_FILE), exist_ok=True)
        tmp = _FP_FILE + f".{os.getpid()}.tmp"
        with open(tmp, "wb") as f:
            pickle.dump(dict(_FP_SIZES), f)
        os.replace(tmp, _FP_FILE)
    except Exception:
        pass  # a cache only
# common syllables: Hangul boxes vary little within a font, a few dozen cover a Korean table's runs
_FP_HANGUL = "가각간갈감강개거건검게격결경고공과관교구국군권그근금기김나내너노는니다단대도동되두드들등라로를리마만매명모무문물미민바반발방배번법변보부분비사산상새서선설성세소수시신실안양어업에여연영예오온와요용우운원위유으은을음의이인일임자작장재전정제조주중지진차참처천체초최추출치카타터토통트파판평포표프하학한할함해행현형호화회후"


def _ink_run_sizes(ink: np.ndarray) -> List[Tuple[int, int]]:
    """(width, height) of every column-connected ink run of a text line."""
    col = (ink > _FP_INK).any(axis=0)
    out, x, w = [], 0, len(col)
    while x < w:
        if not col[x]:
            x += 1
            continue
        x0 = x
        while x < w and col[x]:
            x += 1
        ry = np.where((ink[:, x0:x] > _FP_INK).any(axis=1))[0]
        out.append((x - x0, int(ry[-1] - ry[0] + 1)))
    return out


def _glyph_sizes(face: str, weight: int, fh: int, hangul: bool = False) -> frozenset:
    key = (face, weight, fh, hangul)
    if key not in _FP_SIZES:
        sizes = set()
        try:
            bank = GlyphBank.from_windows_gdi(face, fh, weight=weight, quality=6,
                                              charset=_FP_LATIN + (_FP_HANGUL if hangul else ""))
        except Exception:
            bank = None
        for t in (bank.templates.values() if bank else ()):
            m = t.ink_rgb.mean(axis=2) > _FP_INK
            if m.any():
                xs, ys = np.where(m.any(axis=0))[0], np.where(m.any(axis=1))[0]
                sizes.add((int(xs[-1] - xs[0] + 1), int(ys[-1] - ys[0] + 1)))
        _FP_SIZES[key] = frozenset(sizes)
    return _FP_SIZES[key]


def _no_screen_font(strips, has_hangul: bool, obs_h: float, installed, user_faces) -> bool:
    if user_faces:
        return False  # user font files are always searched (they are why the user is here)
    common = [f for f in dict.fromkeys(TIER1_LATIN_FONTS + TIER1_KOREAN_FONTS) if f in installed]
    if has_hangul:
        common = [f for f in common if _font_supports_hangul(f)]
    # common fonts only: rarer screen fonts share their glyph boxes closely enough (Trebuchet MS, Lucida Console,
    # Georgia, Courier New, Franklin Gothic, Palatino, Century Gothic captures all pass); checking every installed
    # font let 5 of 14 scaled pictures through and cost minutes on first use
    return fingerprint_fit(strips, obs_h, common, hangul=has_hangul) < FP_MIN


def screen_font_absent(grid: TableGrid) -> bool:
    """No common font draws this table's glyph boxes (a picture scaled into a document): reading it is futile."""
    strips = [st for row in grid.rows for c in row for st in c.lines]
    if not strips:
        return False
    _, has_hangul, obs_h = estimate_font_heights_and_script(strips)
    return _no_screen_font(strips, has_hangul, obs_h, set(enumerate_system_fonts()), load_user_fonts())


def fingerprint_fit(strips: List[TextLineStrip], obs_h: float, faces: List[str], hangul: bool = False,
                    stop_at: float = 1.01) -> float:
    """Best share of ink runs whose box equals a glyph box of one common font at a size near the observed height."""
    runs = [r for st in strips[:60] for r in _ink_run_sizes(st.ink)]
    if not runs:
        return 1.0  # nothing to measure: let the search decide
    _fp_load()
    known = len(_FP_SIZES)
    best = 0.0
    for face in faces:
        for weight in (400, 700):
            fhs = set(_measure_font_height_for_target(face, weight, obs_h, use_hangul=False)[:3])
            if hangul:  # obs_h follows the syllable height then
                fhs |= set(_measure_font_height_for_target(face, weight, obs_h, use_hangul=True)[:3])
            for fh in sorted(fhs):
                sizes = _glyph_sizes(face, weight, fh, hangul)
                best = max(best, sum(r in sizes for r in runs) / len(runs))
        if best >= stop_at:
            break
    if len(_FP_SIZES) > known:
        _fp_save()
    return best


def _measure_font_height_for_target(
    font_face: str, weight: int, target_px_h: float, use_hangul: bool
) -> List[int]:
    """Measure exact rendered height of 'H' (Latin) or '한' (Hangul) at lfHeight=-20 for exact lfHeight."""
    ref_h = measure_probe_char_height(font_face, weight, use_hangul)
    ratio = max(0.45, min(1.05, ref_h / 20.0))
    est = -int(round(target_px_h / ratio))
    est = max(-40, min(-10, est))
    return [est, est - 1, est + 1]


RUN_PATCH = 12  # ink runs are resampled to RUN_PATCH x RUN_PATCH for the Hangul run classifier


def ink_run_features(st: TextLineStrip) -> np.ndarray:
    """One row per ink run of a line (columns with ink, split at blank columns; a Hangul syllable may split into
    jamo parts): the run over the line's ink height resampled to RUN_PATCH x RUN_PATCH, then width / height and
    mean ink. Shared by the classifier's training script and detection, so both see the same input."""
    from PIL import Image

    ink = st.ink
    ry = np.where((ink > 0.30).any(axis=1))[0]
    if len(ry) < 5:
        return np.zeros((0, RUN_PATCH * RUN_PATCH + 2), np.float32)
    band = ink[ry[0] : ry[-1] + 1].astype(np.float32)
    h = band.shape[0]
    col = (band > 0.14).any(axis=0)
    feats = []
    x = 0
    while x < len(col):
        if not col[x]:
            x += 1
            continue
        x0 = x
        while x < len(col) and col[x]:
            x += 1
        if x - x0 < 2:
            continue
        sub = band[:, x0:x]
        patch = np.asarray(Image.fromarray(sub, mode="F").resize((RUN_PATCH, RUN_PATCH), Image.BILINEAR))
        feats.append(np.concatenate([patch.ravel(), [(x - x0) / h, float(sub.mean())]]))
    return np.asarray(feats, np.float32).reshape(-1, RUN_PATCH * RUN_PATCH + 2)


_HANGUL_CLF = None


def hangul_run_probs(st: TextLineStrip) -> Optional[np.ndarray]:
    """P(run is Hangul) for each ink run, from a small MLP trained on rendered text (models/hangul_runs.npz).
    None when the model file is missing (the hand rule below is used then)."""
    global _HANGUL_CLF
    if _HANGUL_CLF is None:
        import os

        path = os.path.join(os.path.dirname(__file__), "models", "hangul_runs.npz")
        _HANGUL_CLF = dict(np.load(path)) if os.path.exists(path) else {}
    if not _HANGUL_CLF:
        return None
    X = ink_run_features(st)
    if len(X) == 0:
        return X[:, 0]
    m = _HANGUL_CLF
    hid = np.tanh((X - m["mu"]) / m["sd"] @ m["W1"] + m["b1"])
    return 1.0 / (1.0 + np.exp(-(hid @ m["W2"] + m["b2"]).ravel()))


def estimate_font_heights_and_script(strips: List[TextLineStrip]) -> Tuple[List[int], bool, float]:
    """
    Analyze sample line strips from a table to automatically infer:
      1. Default candidate GDI lfHeight values
      2. Whether Korean (Hangul) square-aspect glyphs are present
      3. Observed median active glyph height (in pixels) for per-font exact lfHeight calculation
    """
    cap_heights: List[int] = []
    square_blocks = 0
    total_blocks = 0

    for st in strips[:60]:
        ink = st.ink
        ry = np.where((ink > 0.30).any(axis=1))[0]
        if len(ry) < 5:
            continue
        h_act = int(ry[-1] - ry[0] + 1)
        # top to baseline: descender rows (p, g, y) carry far less ink than the body above them. A long line
        # of text has descenders in nearly every strip and read as 19 px for a 15 px font ('H' height is the target)
        rows = (ink > 0.30).sum(axis=1)
        body = np.where(rows >= 0.35 * rows.max())[0]
        h_cap = int(body[-1] - ry[0] + 1)
        if 7 <= h_cap <= 40:
            cap_heights.append(h_cap)

        col_has = (ink > 0.14).any(axis=0)
        x = 0
        W = len(col_has)
        while x < W:
            if not col_has[x]:
                x += 1
                continue
            x0 = x
            while x < W and col_has[x]:
                x += 1
            rw = x - x0
            if rw >= 2:
                total_blocks += 1
                sub = ink[ry[0] : ry[-1] + 1, x0:x]
                if 0.82 * h_act <= rw <= 1.25 * h_act and h_act >= 11:
                    mid_r = sub[sub.shape[0] // 2, :] > 0.25
                    mid_c = sub[:, sub.shape[1] // 2] > 0.25
                    h_trans = int(np.sum(np.abs(np.diff(mid_r.astype(np.int8)))))
                    v_trans = int(np.sum(np.abs(np.diff(mid_c.astype(np.int8)))))
                    # Hangul syllables have dense multi-stroke internal structure (not simple bold Latin 'M'/'W'/'G')
                    if h_trans >= 3 and v_trans >= 3 and float(sub.mean()) > 0.20:
                        square_blocks += 1

    if not cap_heights:
        return [-18, -17, -19], False, 13.0

    has_hangul = (square_blocks >= 2 and (square_blocks / max(1, total_blocks)) >= 0.06)
    # Learned run classifier when its model ships: on fonts it never saw it found every Korean table
    # (hand rule above: 31/96 missed, Gulim/Dotum syllables are too narrow for it) and called 1/118 Latin
    # tables Korean (hand rule: 15). It only steers the font search; the pixel gates still judge every cell.
    probs = [hangul_run_probs(st) for st in strips[:60]]
    if probs and probs[0] is not None:
        p = np.concatenate([q for q in probs if q is not None and len(q)] or [np.zeros(0)])
        strong = int((p > 0.9).sum())
        has_hangul = strong >= 2 and strong >= 0.06 * len(p)
    # In mixed Korean+English tables (e.g. 8 English/number cells + 4 Korean cells), 85th percentile
    # locks onto true Hangul syllable height instead of shorter Latin/digit cap height!
    obs_h = float(np.percentile(cap_heights, 85 if has_hangul else 35))
    est_lf = -int(round(obs_h / (0.88 if has_hangul else 0.72)))
    cands = sorted(set([est_lf, est_lf - 1, est_lf + 1, est_lf - 2]), key=lambda v: abs(v - est_lf))
    return cands, has_hangul, obs_h


def _pick_sample_strips(grid: TableGrid, max_samples: int = 6) -> List[TextLineStrip]:
    """Select diverse, clean short-to-medium sample line strips from a table for fast font detection."""
    cands: List[Tuple[int, TextLineStrip]] = []
    for row in grid.rows:
        for cell in row:
            if cell.is_empty:
                continue
            for st in cell.lines:
                xs = np.where((st.ink > 0.14).any(axis=0))[0]
                if len(xs) < 12:
                    continue
                w = int(xs[-1] - xs[0] + 1)
                if 20 <= w <= 220:
                    cands.append((w, st))
    if not cands:
        # Include any non-empty strip
        for row in grid.rows:
            for cell in row:
                for st in cell.lines:
                    cands.append((st.ink.shape[1], st))
    if not cands:
        return []
    # Pick evenly spaced samples across width range for diversity (numbers + words)
    cands.sort(key=lambda t: t[0])
    idxs = np.linspace(0, len(cands) - 1, min(max_samples, len(cands)), dtype=int)
    return [cands[i][1] for i in idxs]


def _score_font_candidate_zero_shot(
    strips: List[TextLineStrip],
    font_face: str,
    weight: int,
    font_height: int,
    use_hangul: bool,
    quality: int = 6,
) -> Optional[Tuple[float, float]]:
    """
    Ultra-fast Zero-Shot scoring of a candidate (font_face, weight, font_height) on sample strips.
    For Korean candidates, first scores on Latin/digit-rich strips (5ms!) without building 2,350-char
    Hangul caches; only builds HangulBank for top surviving Korean candidates!
    """
    try:
        if use_hangul and not _font_supports_hangul(font_face):
            return None
        bank = GlyphBank.from_windows_gdi(font_face=font_face, font_height=font_height, weight=weight, quality=quality)
        hbank = (
            HangulBank.get_or_build(font_face=font_face, font_height=font_height, weight=weight)
            if use_hangul
            else None
        )
        dec = LineDecoder(bank, hangul_bank=hbank)
        dec.fast_probe = True
    except Exception:
        return None

    nccs: List[float] = []
    maes: List[float] = []
    for st in strips:
        res, _ = dec.decode_line_rgb(st.ink_rgb)
        if res.num_chars == 0:
            continue
        nccs.append(res.worst_char_ncc)
        maes.append(res.residual_mae)
    if not nccs:
        return None
    # When Korean is active, require ALL sample strips (median / 50th pct) to match so a Latin font
    # that secretly Windows-font-links Hangul can't win solely on a pure-digit strip!
    # For pure-Latin mixed-weight tables (like P02 Bold + Regular), 75th percentile lets dominant weight lock in.
    pct_ncc = 50 if use_hangul else 75
    pct_mae = 50 if use_hangul else 25
    return float(np.percentile(nccs, pct_ncc)), float(np.percentile(maes, pct_mae))


def _fast_probe_hangul_font_height(
    strips: List[TextLineStrip],
    font_face: str,
    weight: int,
    heights: List[int],
) -> Optional[Tuple[float, int]]:
    """
    Fast 10ms filter for Korean font candidates: render ONLY the Latin/digit bank (no 2,350 Hangul build!)
    and score on the most Latin/digit-heavy strip, OR compare Hangul box width against observed square blocks!
    """
    if not _font_supports_hangul(font_face):
        return None
    # Pick the strip with the narrowest average ink runs (most likely contains digits/English like '5.0kV', '12.5')
    latin_strips = []
    for st in strips:
        ink = st.ink
        col_has = (ink > 0.14).any(axis=0)
        # Count narrow runs (w <= 10) vs wide runs (w >= 11)
        x = 0
        narrow = 0
        wide = 0
        while x < len(col_has):
            if not col_has[x]:
                x += 1
                continue
            x0 = x
            while x < len(col_has) and col_has[x]:
                x += 1
            if x - x0 <= 10:
                narrow += 1
            else:
                wide += 1
        if narrow >= 2:
            latin_strips.append((narrow / max(1, narrow + wide), st))
    if not latin_strips:
        return (0.5, heights[0])
    latin_strips.sort(key=lambda t: t[0], reverse=True)
    probe = [latin_strips[0][1]]

    best_s = -1.0
    best_h = heights[0]
    for fh in heights[:3]:
        sc = _score_font_candidate_zero_shot(probe, font_face, weight, fh, use_hangul=False)
        if sc is not None:
            val = sc[0] - 0.5 * sc[1]
            if val > best_s:
                best_s = val
                best_h = fh
    return (best_s, best_h) if best_s > 0 else None


def _score_font_with_gt(
    strips_and_texts: List[Tuple[TextLineStrip, str]],
    font_face: str,
    weight: int,
    font_height: int,
) -> Optional[Tuple[float, float]]:
    """Cross-platform full-string RGB rendering comparison when GT is available."""
    nccs: List[float] = []
    maes: List[float] = []
    for st, text in strips_and_texts:
        r_crop = render_text_crop_rgb(text, font_face, weight, font_height)
        if r_crop is None:
            continue
        t_luma = st.ink
        tys = np.where((t_luma > 0.12).any(axis=1))[0]
        txs = np.where((t_luma > 0.12).any(axis=0))[0]
        if len(tys) == 0 or len(txs) == 0:
            continue
        t_crop = st.ink_rgb[tys[0] : tys[-1] + 1, txs[0] : txs[-1] + 1, :]
        if abs(r_crop.shape[0] - t_crop.shape[0]) > 2 or abs(r_crop.shape[1] - t_crop.shape[1]) > 8:
            continue
        mh = min(r_crop.shape[0], t_crop.shape[0])
        mw = min(r_crop.shape[1], t_crop.shape[1])
        ra = r_crop[:mh, :mw, :]
        ta = t_crop[:mh, :mw, :]
        denom = float(np.linalg.norm(ra) * np.linalg.norm(ta))
        ncc = float(np.dot(ra.ravel(), ta.ravel()) / denom) if denom > 1e-6 else 0.0
        mae = float(np.mean(np.abs(ra - ta)))
        nccs.append(ncc)
        maes.append(mae)

    if not nccs:
        return None
    return float(np.mean(nccs)), float(np.mean(maes))


TIER2_BUDGET_S = 60.0
_COMMON_FAMILY_TOKENS = (
    "arial", "helvetica", "times", "verdana", "tahoma", "georgia", "trebuchet", "courier", "consolas",
    "lucida", "segoe", "calibri", "cambria", "candara", "corbel", "constantia", "franklin", "gill",
    "century", "garamond", "book", "noto", "roboto", "open sans", "dejavu", "liberation", "sans", "serif",
    "mono", "gothic", "굴림", "돋움", "바탕", "궁서", "맑은", "나눔", "nanum",
)


def _is_common_family(face: str) -> bool:
    low = face.lower()
    return any(t in low for t in _COMMON_FAMILY_TOKENS)


def auto_detect_font(grid: TableGrid, *args, **kwargs) -> "DetectedFontProfile":
    with no_rare_fallback():  # detection only needs common syllables (see hangul_bank)
        return _auto_detect_font(grid, *args, **kwargs)


def _auto_detect_font(
    grid: TableGrid,
    gt_samples: Optional[List[Tuple[TextLineStrip, str]]] = None,
    enable_tier2: bool = True,
    lock_ncc: float = 0.935,
) -> DetectedFontProfile:
    """
    3-Tier Automatic Font Discovery across installed Windows fonts (ZERO user config required!):
      - Tier 1: Top 15 common Office/Korean fonts (< 0.15s)
      - Tier 2: Full Windows EnumFontFamiliesExW sweep of ALL installed fonts if Tier 1 < lock_ncc
      - Tier 3: Returns best candidate with verified_ok=False so uninstalled fonts are flagged in AUDIT_QUEUE
    """
    all_strips = [st for row in grid.rows for c in row for st in c.lines]
    if not all_strips:
        return DetectedFontProfile("Arial", 400, -18, False, 0.0, 1.0, 1, False)

    heights, has_hangul, obs_h = estimate_font_heights_and_script(all_strips)
    user_faces = load_user_fonts()  # before enumeration, so privately loaded fonts are included
    installed = set(enumerate_system_fonts())

    # If GT samples contain Hangul characters, force has_hangul=True
    if gt_samples and any("\uAC00" <= ch <= "\uD7A3" for _, txt in gt_samples for ch in txt):
        has_hangul = True

    if not gt_samples and _no_screen_font(all_strips, has_hangul, obs_h, installed, user_faces):
            return DetectedFontProfile("Arial", 400, heights[0], False, 0.0, 1.0, 3, False, no_screen_font=True)

    samples = _pick_sample_strips(grid, max_samples=4)
    base_q = 6  # natural ClearType; grayscale templates (4) were tried: no gain on GDI grayscale, worse on Edge's

    # Build Tier 1 candidate list prioritized by detected script
    tier1_faces = [
        f for f in (TIER1_KOREAN_FONTS + TIER1_LATIN_FONTS if has_hangul else TIER1_LATIN_FONTS + TIER1_KOREAN_FONTS)
        if f in installed
    ]
    seen = set()
    tier1_unique = []
    for f in tier1_faces:
        if f not in seen:
            seen.add(f)
            tier1_unique.append(f)

    best: Optional[DetectedFontProfile] = None

    def _eval_face(face: str, weight: int, fh: int, tier: int, use_ko: bool, quality: Optional[int] = None) -> Optional[DetectedFontProfile]:
        quality = base_q if quality is None else quality
        if gt_samples:
            if quality != 6:
                return None
            sc = _score_font_with_gt(gt_samples, face, weight, fh)
        else:
            sc = _score_font_candidate_zero_shot(samples, face, weight, fh, use_hangul=use_ko, quality=quality)
        if sc is None:
            return None
        ncc, mae = sc
        return DetectedFontProfile(
            font_face=face,
            weight=weight,
            font_height=fh,
            has_hangul=use_ko,
            score_ncc=ncc,
            score_mae=mae,
            tier_used=tier,
            verified_ok=(ncc >= lock_ncc),
            quality=quality,
        )

    # --- Tier 0: fonts the user supplied as files (document font missing on this PC) ---
    # Tried first and without trusting the script/size estimate: a serif Latin font can look "Hangul"
    # to the heuristic and the height estimate can be off by a size or two. The pixel score decides.
    for face in user_faces:
        modes = [False, True] if _font_supports_hangul(face) else [False]
        for use_ko in modes:
            for weight in (400, 700):
                fhs = set(heights)
                for ko in (False, True):
                    for fh in _measure_font_height_for_target(face, weight, obs_h, use_hangul=ko)[:2]:
                        fhs.update(range(fh - 2, fh + 3))
                for fh in sorted(fhs):
                    cand = _eval_face(face, weight, fh, tier=0, use_ko=use_ko)
                    if cand is None:
                        continue
                    if best is None or (cand.score_ncc - 0.5 * cand.score_mae) > (best.score_ncc - 0.5 * best.score_mae):
                        best = cand
    if best is not None and best.score_ncc >= 0.955:
        return best

    # --- Tier 1 Search ---
    # Always allow fallback to opposite script mode if the initial script estimate fails lock_ncc!
    script_modes = [True, False] if has_hangul else [False, True]
    for use_ko in script_modes:
        if best is not None and best.score_ncc >= lock_ncc:
            break
        faces_pool = (
            [f for f in TIER1_KOREAN_FONTS if f in installed]
            if use_ko
            else [f for f in tier1_unique]
        )
        if use_ko and not gt_samples:
            ranked_ko: List[Tuple[float, str, int, int]] = []
            for face in faces_pool:
                for weight in (400, 700):
                    fh_cands = _measure_font_height_for_target(face, weight, obs_h, use_hangul=True)
                    pr = _fast_probe_hangul_font_height(all_strips[:40], face, weight, fh_cands)
                    if pr is not None:
                        ranked_ko.append((pr[0], face, weight, pr[1]))
            # by probe score only: ties keep the priority order above (sorting the whole tuple ranked equal
            # scores by font name, so 새굴림/바탕 came before 맑은 고딕). A probe without a Latin/digit-rich
            # line scores every font 0.5 and tells nothing: then every candidate is tried, in priority order.
            ranked_ko.sort(key=lambda t: t[0], reverse=True)
            informative = any(t[0] != 0.5 for t in ranked_ko)
            # the top 4, and every font close to the top: a weak probe ranks fonts within a few hundredths (12 px
            # Edge-drawn Malgun Gothic 5th at 0.32 behind 0.38 - its full score was the best, 0.98)
            near = [t for t in ranked_ko if ranked_ko and t[0] >= ranked_ko[0][0] - 0.1]
            for _, face, weight, best_fh in (ranked_ko[:max(4, len(near))] if informative else ranked_ko):
                fh_cands = _measure_font_height_for_target(face, weight, obs_h, use_hangul=True)
                # Test ALL 3 candidate heights (e.g. [-19, -20, -18]) so exact height is never sliced off!
                for fh in sorted(set([best_fh] + fh_cands), key=lambda v: abs(v - best_fh))[:3]:
                    cand = _eval_face(face, weight, fh, tier=1, use_ko=True)
                    if cand is None:
                        continue
                    if best is None or (cand.score_ncc - 0.5 * cand.score_mae) > (best.score_ncc - 0.5 * best.score_mae):
                        best = cand
                    if best.score_ncc >= 0.955:
                        return best
        else:
            for face in faces_pool:
                for weight in (400, 700):
                    fh_cands = _measure_font_height_for_target(face, weight, obs_h, use_hangul=use_ko)
                    for fh in fh_cands[:3]:
                        cand = _eval_face(face, weight, fh, tier=1, use_ko=use_ko)
                        if cand is None:
                            continue
                        if best is None or (cand.score_ncc - 0.5 * cand.score_mae) > (best.score_ncc - 0.5 * best.score_mae):
                            best = cand
                        if best.score_ncc >= 0.960:
                            return _best_neighbour_size(best, _eval_face, samples)
        if best is not None and best.score_ncc >= lock_ncc:
            return _best_neighbour_size(best, _eval_face, samples)

    # --- Tier 2 Full-System Font Sweep (ALL ~150+ installed Windows fonts!) ---
    if enable_tier2 and (best is None or best.score_ncc < lock_ncc):
        # ~1s per font and 300+ installed fonts: common document families first, then stop at the time
        # budget - an unmatched table then goes to review with the font finder instead of a long wait
        remaining = sorted((f for f in installed if f not in seen), key=lambda f: (not _is_common_family(f), f))
        deadline = time.perf_counter() + TIER2_BUDGET_S
        use_ko = has_hangul
        probe_strip = samples[:1]
        probe_scores: List[Tuple[float, str, int, int]] = []
        # Fast probe uses compact charset (36 chars instead of 93) -> 3x faster per system font!
        fast_charset = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz.-_=(),%"
        for face in remaining:
            if time.perf_counter() > deadline:
                break
            if use_ko and not _font_supports_hangul(face):
                continue
            fh_cands = _measure_font_height_for_target(face, 400, obs_h, use_hangul=use_ko)
            fh0 = fh_cands[0]
            try:
                b = GlyphBank.from_windows_gdi(face, fh0, weight=400, charset=fast_charset, quality=base_q)
                d = LineDecoder(b)
                d.fast_probe = True
                target_st = probe_strip[0]
                if use_ko:
                    # Pick most Latin/digit strip so we don't build 150 Hangul caches!
                    pr = _fast_probe_hangul_font_height(all_strips[:30], face, 400, [fh0])
                    if pr is not None:
                        probe_scores.append((pr[0], face, 400, fh0))
                else:
                    r, _ = d.decode_line_rgb(target_st.ink_rgb)
                    if r.num_chars > 0:
                        probe_scores.append((r.worst_char_ncc - 0.5 * r.residual_mae, face, 400, fh0))
            except Exception:
                continue
        probe_scores.sort(reverse=True)
        for _, face, _, fh0 in probe_scores[:5]:
            for weight in (400, 700):
                for fh in (fh0, fh0 - 1, fh0 + 1):
                    cand = _eval_face(face, weight, fh, tier=2, use_ko=use_ko)
                    if cand is None:
                        continue
                    if best is None or (cand.score_ncc - 0.5 * cand.score_mae) > (best.score_ncc - 0.5 * best.score_mae):
                        best = cand
                    if best.score_ncc >= lock_ncc:
                        return _best_neighbour_size(best, _eval_face, samples)

    # --- Tier 3: Return best found (verified_ok=False if below lock_ncc -> triggers AUDIT_QUEUE) ---
    if best is None:
        return DetectedFontProfile("Arial", 400, heights[0], has_hangul, 0.0, 1.0, 3, False)
    return best


EXACT_PIX_TOL = 2  # a line GDI draws again: the capture of a GDI program differs by 0


def _exact_lines(strips: List[TextLineStrip], face: str, weight: int, fh: int, quality: int) -> int:
    """Sample lines that this font, read and then drawn again by GDI as whole lines, reproduces pixel for pixel."""
    try:
        dec = LineDecoder(GlyphBank.from_windows_gdi(font_face=face, font_height=fh, weight=weight, quality=quality))
    except Exception:
        return 0
    n = 0
    for st in strips:
        text = dec.decode_line_rgb(st.ink_rgb)[0].text.strip()
        crop = st.rgb.astype(np.int16)
        edge = np.concatenate([crop[0], crop[-1], crop[:, 0], crop[:, -1]])
        bg = np.median(edge, axis=0).astype(np.int16)
        px = crop.reshape(-1, 3)
        fg = px[int(px.sum(axis=1).argmin())]
        drawn = render_line_exact(text, face, weight, fh, quality, tuple(int(v) for v in bg), tuple(int(v) for v in fg)) if text else None
        if drawn is None:
            continue
        boxes = []
        for a in (crop, drawn):
            ys, xs = np.where(np.abs(a - bg).sum(axis=2) > 60)
            boxes.append(None if not len(ys) else (ys.min(), ys.max() + 1, xs.min(), xs.max() + 1))
        a, b = boxes
        if a is None or b is None or (a[1] - a[0], a[3] - a[2]) != (b[1] - b[0], b[3] - b[2]):
            continue
        if np.abs(crop[a[0] : a[1], a[2] : a[3]] - drawn[b[0] : b[1], b[2] : b[3]]).max() <= EXACT_PIX_TOL:
            n += 1
    return n


def _best_neighbour_size(best: "DetectedFontProfile", evaluate, samples: List[TextLineStrip]) -> "DetectedFontProfile":
    """The first size over the lock score is not always the right one: Excel's Calibri at 18 px also scores 0.96
    as 17 px (every 'i' then reads 'l'), Excel's Arial 17 px (classic ClearType, lfQuality 5) best as natural 16 px.
    The sample scores barely separate these, so a neighbour (size +-1, the other ClearType mode) replaces the first
    only when GDI, drawing the lines it reads, reproduces more of them pixel for pixel. Latin only."""
    if best.has_hangul or not samples:
        return best
    trials = [(fh, best.quality) for fh in (best.font_height - 1, best.font_height + 1)]
    if best.quality in (5, 6):  # the other ClearType mode (grayscale has none)
        other = 5 if best.quality == 6 else 6
        trials += [(fh, other) for fh in (best.font_height, best.font_height - 1, best.font_height + 1)]
    best_n = _exact_lines(samples, best.font_face, best.weight, best.font_height, best.quality)
    if best_n == len(samples):
        return best
    for fh, q in trials:
        n = _exact_lines(samples, best.font_face, best.weight, fh, q)
        if n > best_n:
            cand = evaluate(best.font_face, best.weight, fh, best.tier_used, best.has_hangul, q)
            if cand is not None:
                best, best_n = cand, n
    return best


def build_auto_decoder_for_grid(
    grid: TableGrid,
    primary_bank: Optional[GlyphBank] = None,
    require_calibrated: bool = False,
    enable_tier2: bool = True,
) -> Tuple[MultiFontDecoder, DetectedFontProfile]:
    """
    Build a MultiFontDecoder automatically configured for `grid`:
      - If `primary_bank` is supplied (e.g., calibrated bank), tests it first and adds its Bold/Regular
        sibling automatically so mixed-weight tables (like P02!) work with zero config!
      - If `primary_bank` is None (Zero-Shot on any brand-new document!), runs 3-tier automatic system
        font discovery and attaches both Regular & Bold profiles (+ Hangul bank if Korean detected!).
    """
    all_strips = [st for row in grid.rows for c in row for st in c.lines]
    _, has_hangul, _ = estimate_font_heights_and_script(all_strips)

    if primary_bank is not None:
        hbank = None
        if has_hangul and _font_supports_hangul(primary_bank.font_face):
            hbank = HangulBank.get_or_build(primary_bank.font_face, primary_bank.font_height, primary_bank.font_weight)
        prim_dec = LineDecoder(primary_bank, hangul_bank=hbank, require_calibrated=require_calibrated)
        # Auto-add opposite weight (Bold <-> Regular) as fallback for mixed-weight cells (e.g., P02!)
        alt_weight = 700 if primary_bank.font_weight < 600 else 400
        alt_bank = GlyphBank.from_windows_gdi(
            font_face=primary_bank.font_face,
            font_height=primary_bank.font_height,
            weight=alt_weight,
            quality=getattr(primary_bank, "quality", 6),
        )
        alt_hbank = None
        if has_hangul and _font_supports_hangul(primary_bank.font_face):
            alt_hbank = HangulBank.get_or_build(primary_bank.font_face, primary_bank.font_height, alt_weight)
        alt_dec = LineDecoder(alt_bank, hangul_bank=alt_hbank, require_calibrated=False)

        prof = DetectedFontProfile(
            font_face=primary_bank.font_face,
            weight=primary_bank.font_weight,
            font_height=primary_bank.font_height,
            has_hangul=has_hangul,
            score_ncc=1.0,
            score_mae=0.0,
            tier_used=0,
            verified_ok=True,
        )
        return MultiFontDecoder(prim_dec, fallbacks=[alt_dec]), prof

    # Full Zero-Shot Auto-Detection!
    prof = auto_detect_font(grid, enable_tier2=enable_tier2)
    bank = GlyphBank.from_windows_gdi(
        font_face=prof.font_face,
        font_height=prof.font_height,
        weight=prof.weight,
        quality=prof.quality,
    )
    hbank = (
        HangulBank.get_or_build(prof.font_face, prof.font_height, prof.weight)
        if prof.has_hangul
        else None
    )
    prim_dec = LineDecoder(bank, hangul_bank=hbank, require_calibrated=False)

    # Add sibling weight (Bold <-> Regular) automatically for mixed-weight tables!
    alt_weight = 700 if prof.weight < 600 else 400
    alt_bank = GlyphBank.from_windows_gdi(
        font_face=prof.font_face,
        font_height=prof.font_height,
        weight=alt_weight,
        quality=prof.quality,
    )
    alt_hbank = (
        HangulBank.get_or_build(prof.font_face, prof.font_height, alt_weight)
        if prof.has_hangul
        else None
    )
    alt_dec = LineDecoder(alt_bank, hangul_bank=alt_hbank, require_calibrated=False)
    dec = MultiFontDecoder(prim_dec, fallbacks=[alt_dec])
    dec.no_screen_font = prof.no_screen_font  # callers skip reading with it: it fits nothing
    return dec, prof
