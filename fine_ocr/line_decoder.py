"""3-Channel ClearType RGB 1D DP Inverse Renderer, Hangul Integration, Pass 2 Verifier & Zero-Trust Gate."""

from __future__ import annotations

import atexit
import itertools
import os
import pickle
import shutil
import tempfile
import threading
import weakref
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .glyph_bank import GlyphBank, GlyphTemplate, MultiFontBank, shift_cleartype_rgb
from .grid_detector import TableGrid
from .hangul_bank import HangulBank


@dataclass
class GlyphPlacement:
    char: str
    x0: int
    width: int
    ink_rgb: np.ndarray  # (canvas_h, w, 3)
    is_calibrated: bool
    is_hangul: bool = False
    char_ncc: float = 1.0
    char_mae: float = 0.0


@dataclass
class DecodeResult:
    text: str
    residual_mae: float
    confidence: float
    num_chars: int
    worst_char_ncc: float = 1.0
    worst_char_mae: float = 0.0
    max_unexplained_ink: float = 0.0
    uncalibrated_chars: List[str] = field(default_factory=list)
    low_margin_pairs: List[str] = field(default_factory=list)
    verified: bool = True
    audit_reasons: List[str] = field(default_factory=list)
    font_profile: str = ""
    obs_canvas_rgb: Optional[np.ndarray] = None
    recon_canvas_rgb: Optional[np.ndarray] = None
    glyph_ncc: List[Tuple[str, float]] = field(default_factory=list)  # per placed glyph, for learning


SMALL_PUNCT = ".,'`’‘"
PUNCT_RESIDUAL_GATE = 0.35
PIXEL_EXACT_MAE = 0.01  # worst glyph MAE of a pixel-exact match (GDI captures: <= 0.002); web.GDI_EXACT_MAE alike


@dataclass
class _VariantTemplate:
    char: str
    ink_rgb: np.ndarray  # (canvas_h, w, 3) float32
    is_calibrated: bool
    phase_penalty: float
    advance: float


def _composite_rgb(
    canvas_h: int, width: int, placements: List[GlyphPlacement]
) -> np.ndarray:
    """True RGB compositing of glyph placements onto a blank (canvas_h, width, 3) canvas."""
    recon = np.zeros((canvas_h, width, 3), dtype=np.float32)
    for pl in placements:
        x0 = max(0, pl.x0)
        x1 = min(width, pl.x0 + pl.width)
        if x1 <= x0:
            continue
        sx0 = x0 - pl.x0
        sx1 = sx0 + (x1 - x0)
        recon[:, x0:x1, :] = np.maximum(recon[:, x0:x1, :], pl.ink_rgb[:, sx0:sx1, :])
    return recon


class LineDecoder:
    """Deterministic 3-channel ClearType RGB inverse-rendering decoder with optional Hangul bank."""

    def __init__(
        self,
        bank: GlyphBank,
        hangul_bank: Optional[HangulBank] = None,
        allowed_chars: Optional[str] = None,
        require_calibrated: bool = False,
        ncc_gate: float = 0.945,
        mae_gate: float = 0.115,
        unexplained_gate: float = 2.6,
    ):
        self.bank = bank
        self.hangul_bank = hangul_bank
        self.canvas_h = bank.canvas_h
        self.baseline_y = bank.baseline_y
        self.require_calibrated = require_calibrated
        self.ncc_gate = ncc_gate
        self.mae_gate = mae_gate
        self.unexplained_gate = unexplained_gate
        self.fast_probe = False

        if allowed_chars is None:
            self.chars = sorted(bank.templates.keys())
        else:
            self.chars = [c for c in sorted(bank.templates.keys()) if c in allowed_chars]

        # Build template variants: primary + calibrated extra_phases + physical +-1/3px ClearType RGB shifts!
        self._width_groups: Dict[
            int, Tuple[List[_VariantTemplate], np.ndarray, np.ndarray, np.ndarray]
        ] = {}
        by_w: Dict[int, List[_VariantTemplate]] = {}
        self._char_variants: Dict[str, List[_VariantTemplate]] = {}

        for ch in self.chars:
            t = bank.templates[ch]
            is_cal = t.source == "calibrated"
            vlist_ch: List[_VariantTemplate] = []

            def _add_variant(arr_rgb: np.ndarray, pen: float) -> None:
                vw = int(arr_rgb.shape[1])
                for ex in vlist_ch:
                    if ex.ink_rgb.shape != arr_rgb.shape:
                        continue
                    # compare on ink pixels only: over the mostly empty patch a small glyph ('-', '.')
                    # always looks like a duplicate and its learned shape would be thrown away
                    m = (ex.ink_rgb.mean(axis=2) > 0.02) | (arr_rgb.mean(axis=2) > 0.02)
                    if not m.any() or float(np.mean(np.abs(ex.ink_rgb - arr_rgb)[m])) < 0.025:
                        return
                vt = _VariantTemplate(
                    char=ch,
                    ink_rgb=arr_rgb.astype(np.float32),
                    is_calibrated=is_cal,
                    phase_penalty=pen,
                    advance=t.advance,
                )
                vlist_ch.append(vt)
                by_w.setdefault(vw, []).append(vt)

            # 1. Primary template (calibrated or GDI)
            _add_variant(t.ink_rgb, 0.0)
            # 2. Additional calibrated subpixel phases harvested directly from document PNGs
            for ep in t.extra_phases:
                _add_variant(ep, 0.01)
            # 3. Physical +-1/3px and +2/3px LCD RGB subpixel shifts (complete 0/3, 1/3, 2/3 coverage!)
            for sp in (-1, 1, 2):
                shifted = shift_cleartype_rgb(t.ink_rgb, sp)
                _add_variant(shifted, 0.04)

            self._char_variants[ch] = vlist_ch

        for w, vlist in by_w.items():
            # Flatten column-first (w, canvas_h, 3): one unfolded copy of a canvas then serves every width
            mat = np.stack([v.ink_rgb.transpose(1, 0, 2).ravel() for v in vlist], axis=0).astype(np.float32)
            norms_sq = np.stack([v.ink_rgb.ravel() for v in vlist], axis=0).astype(np.float32)
            norms_sq = (norms_sq * norms_sq).sum(axis=1)
            # RGB SSE is 3x grayscale SSE; bias=2.6 prevents splitting 'm'->'rn'/'nn' or inserting spurious 'I' before 'h'
            bias = np.array(
                [
                    2.60 - (0.18 if v.is_calibrated else 0.0) + v.phase_penalty * 2.5
                    for v in vlist
                ],
                dtype=np.float32,
            )
            self._width_groups[w] = (vlist, mat, norms_sq, bias)

        self._lsb = {c: bank.templates[c].lsb for c in self.chars}
        self._rsb = {c: bank.templates[c].rsb for c in self.chars}
        self._adv = {c: bank.templates[c].advance for c in self.chars}
        self._space_w = bank.space_width

    def _compute_best_glyph_per_pos_rgb(
        self, canvas_rgb: np.ndarray
    ) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
        """Vectorized 3-channel ClearType RGB SSE via single BLAS SGEMM per glyph width."""
        W = canvas_rgb.shape[1]
        col_e = np.concatenate([[0.0], (canvas_rgb * canvas_rgb).sum(axis=(0, 2)).astype(np.float64)])
        cum_e = np.cumsum(col_e)

        results: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        used = [w for w in self._width_groups if w <= W]
        if not used:
            return results
        # columns as rows (W, H*3), zero-padded at the right; row x of U = columns x .. x+wmax-1 flattened, so the
        # window of any width w at x is the first w*H*3 values of row x (a slice BLAS reads without another copy)
        H = canvas_rgb.shape[0]
        wmax = max(used)
        cols = np.zeros((W + wmax - 1, H * 3), dtype=np.float32)
        cols[:W] = canvas_rgb.transpose(1, 0, 2).reshape(W, H * 3)
        st = cols.strides[0]
        U = np.array(np.lib.stride_tricks.as_strided(cols, (W, wmax * H * 3), (st, cols.strides[1]), writeable=False))
        for w, (vlist, mat, norms_sq, bias) in self._width_groups.items():
            if w > W:
                continue
            n_pos = W - w + 1
            X = U[:n_pos, : w * H * 3]
            x_sq = (cum_e[w:] - cum_e[:-w]).astype(np.float32)
            dots = X @ mat.T  # fast BLAS SGEMM!
            # sse = x_sq + norms_sq - 2*dots + bias, in place (same float32 operations in the same order)
            sse = x_sq[:, None] + norms_sq[None, :]
            dots *= -2.0
            sse += dots
            sse += bias[None, :]
            results[w] = (sse.min(axis=1), np.argmin(sse, axis=1))
        return results

    def _find_hangul_candidate_positions(self, canvas_rgb: np.ndarray) -> List[int]:
        """
        Identify candidate x positions for fixed-width Hangul syllable blocks.
        Handles BOTH contiguous syllables ('최','종','상') AND split-jamo syllables with internal
        1-2px vertical white gaps ('시','리','절','연','내','입','력')!
        """
        assert self.hangul_bank is not None
        W = canvas_rgb.shape[1]
        bw = self.hangul_bank.box_w
        if W < bw:
            return []
        col_e = (canvas_rgb * canvas_rgb).sum(axis=(0, 2))
        cum_e = np.concatenate([[0.0], np.cumsum(col_e)])
        win_e = cum_e[bw:] - cum_e[:-bw]  # shape (W - bw + 1,)
        col_has = canvas_rgb.mean(axis=2).max(axis=0) > 0.14

        min_e = 0.42 * self.hangul_bank.min_energy
        cands: List[int] = []
        for x in range(W - bw + 1):
            if win_e[x] < min_e:
                continue
            # Require ink within left 4px and right 5px of the Hangul box (handles 0..3px sidebearings!)
            if col_has[x : x + 4].any() and col_has[x + bw - 5 : x + bw].any():
                cands.append(x)
        return cands

    def _decode_canvas_rgb(
        self, canvas_rgb: np.ndarray
    ) -> Tuple[float, List[GlyphPlacement]]:
        """Pass 1: 3-Channel ClearType RGB 1D DP decoder (unified Latin + optional Hangul)."""
        W = canvas_rgb.shape[1]
        col_energy = (canvas_rgb * canvas_rgb).sum(axis=(0, 2)).astype(np.float64)
        col_max = canvas_rgb.mean(axis=2).max(axis=0).astype(np.float64)
        best_by_w = self._compute_best_glyph_per_pos_rgb(canvas_rgb)

        # Optional Hangul transitions (ZERO overhead when hangul_bank is None)
        hangul_matches: Dict[int, Tuple[str, float, float, np.ndarray]] = {}
        h_bw = 0
        if self.hangul_bank is not None:
            h_bw = self.hangul_bank.box_w
            h_pos = self._find_hangul_candidate_positions(canvas_rgb)
            hangul_matches = self.hangul_bank.match_positions(canvas_rgb, h_pos)

        # The DP runs on plain Python lists: numpy scalar indexing made this loop the slowest part of a job.
        # Same transitions, order and strict-< tie rule as before, so the result is bit-identical.
        INF = 1e18
        dp = [INF] * (W + 1)
        choice: List[Optional[Tuple[int, int, int, int]]] = [None] * (W + 1)  # (prev_x, type 0/1/2, w, k)
        dp[0] = 0.0
        widths = sorted(best_by_w.keys())
        w_lists = [(w, best_by_w[w][0].tolist(), best_by_w[w][1].tolist()) for w in widths]
        energy = col_energy.tolist()
        dark = (col_max > 0.35).tolist()

        for x in range(W):
            base = dp[x]
            if base >= INF * 0.5:
                continue

            # Transition 1: skip 1 background column (0 on white; strong penalty on real dark ink)
            bg_c = base + energy[x] * 1.70 + (2.0 if dark[x] else 0.0)
            if bg_c < dp[x + 1]:
                dp[x + 1] = bg_c
                choice[x + 1] = (x, 0, 0, -1)

            # Transition 2: Latin / digit / symbol glyph
            for w, cost_l, idx_l in w_lists:
                xe = x + w
                if xe > W:
                    break  # widths are sorted
                c = base + cost_l[x]
                if c < dp[xe]:
                    dp[xe] = c
                    choice[xe] = (x, 1, w, idx_l[x])
                # 1px kerning / ClearType fringe overlap (e.g. '_t', '_V', 'rt', 'fi', 'ff', 'AA')
                if w >= 4:
                    c1 = c + 0.65
                    if c1 < dp[xe - 1]:
                        dp[xe - 1] = c1
                        choice[xe - 1] = (x, 1, w, idx_l[x])
                    # 2px overhang kerning for wide diagonal/underscore glyphs (e.g. '_V', '_t', 'VA')
                    if w >= 10:
                        c2 = c + 1.35
                        if c2 < dp[xe - 2]:
                            dp[xe - 2] = c2
                            choice[xe - 2] = (x, 1, w, idx_l[x])

            # Transition 3: Hangul syllable block (if candidate at x)
            if x in hangul_matches:
                h_ch, h_sse, h_ncc, _ = hangul_matches[x]
                xe = x + h_bw
                # Hangul single-syllable bias (comparable to 1 glyph, strongly beats splitting into 2-3 Latin chars)
                c_h = base + h_sse + 2.00
                if c_h < dp[xe]:
                    dp[xe] = c_h
                    choice[xe] = (x, 2, h_bw, x)  # k = x to look up in hangul_matches

        # Backtrack
        placements: List[GlyphPlacement] = []
        cur = W
        while cur > 0:
            px, ctype, w, k = choice[cur] if choice[cur] is not None else (-1, 0, 0, -1)
            if ctype == 1 and w > 0 and k >= 0:
                vt = self._width_groups[w][0][k]
                placements.append(
                    GlyphPlacement(
                        char=vt.char,
                        x0=px,
                        width=w,
                        ink_rgb=vt.ink_rgb,
                        is_calibrated=vt.is_calibrated,
                        is_hangul=False,
                    )
                )
            elif ctype == 2 and k in hangul_matches:
                h_ch, _, _, h_tmpl = hangul_matches[k]
                placements.append(
                    GlyphPlacement(
                        char=h_ch,
                        x0=px,
                        width=w,
                        ink_rgb=h_tmpl,
                        is_calibrated=True,  # GDI Hangul is exact for font-rendered docs
                        is_hangul=True,
                    )
                )
            cur = px
        placements.reverse()
        return float(dp[W]), placements

    def _best_variant_at(
        self, canvas_rgb: np.ndarray, ch: str, x_center_lo: int, x_center_hi: int
    ) -> Optional[Tuple[float, GlyphPlacement]]:
        """Find the best placement (x0, variant) for character `ch` in a small x range."""
        if ch not in self._char_variants:
            return None
        W = canvas_rgb.shape[1]
        best = None
        for vt in self._char_variants[ch]:
            w = vt.ink_rgb.shape[1]
            for x0 in range(max(0, x_center_lo), min(W - w, x_center_hi) + 1):
                patch = canvas_rgb[:, x0 : x0 + w, :]
                diff = patch - vt.ink_rgb
                sse = float((diff * diff).sum())
                if best is None or sse < best[0]:
                    best = (
                        sse,
                        GlyphPlacement(
                            char=ch,
                            x0=x0,
                            width=w,
                            ink_rgb=vt.ink_rgb,
                            is_calibrated=vt.is_calibrated,
                        ),
                    )
        return best

    def _i_l_twins(self) -> bool:
        """I and l have the same advance and, at the best sub-pixel phase, differ by at most one ClearType
        filter step (1/6) anywhere."""
        if not hasattr(self, "_il_twins_cache"):
            tI, tl = self.bank.templates["I"], self.bank.templates["l"]
            twins = getattr(tI, "advance", None) == getattr(tl, "advance", None)
            if twins:
                A, B = tI.ink_rgb, tl.ink_rgb
                w = max(A.shape[1], B.shape[1])
                A = np.pad(A, ((0, 0), (0, w - A.shape[1]), (0, 0)))
                B = np.pad(B, ((0, 0), (0, w - B.shape[1]), (0, 0)))
                twins = A.shape[0] == B.shape[0] and min(
                    float(np.abs(A - np.roll(B, s, axis=1)).max()) for s in (-1, 0, 1)
                ) <= 0.2
            self._il_twins_cache = twins
        return self._il_twins_cache

    def _pass2_verify_and_refine(
        self, canvas_rgb: np.ndarray, placements: List[GlyphPlacement]
    ) -> Tuple[List[GlyphPlacement], List[str]]:
        """
        Pass 2: True RGB composite verification!
          1. Fixes overlap pairs via true RGB compositing (no double-counting):
             - 'rn' / 'nn' <-> 'm'
             - '..' <-> '_'
             - '_I' / '_l' <-> '_t'
          2. Pure-pixel + advance-width 'I' vs 'l' verification (ZERO heuristic casing guessing!).
        Returns (refined_placements, low_margin_pairs).
        """
        if not placements:
            return placements, []

        W = canvas_rgb.shape[1]
        pls = list(placements)
        low_margins: List[str] = []

        # Helper: evaluate true RGB composite SSE on window [win_x0, win_x1)
        def window_sse(sub_pls: List[GlyphPlacement], wx0: int, wx1: int) -> float:
            recon = _composite_rgb(self.canvas_h, W, sub_pls)
            diff = canvas_rgb[:, wx0:wx1, :] - recon[:, wx0:wx1, :]
            return float((diff * diff).sum())

        # Step 2A: Pair merges ('rn'->'m', 'nn'->'m', '..'->'_', 'vv'->'w')
        merge_rules = {("r", "n"): "m", ("n", "n"): "m", (".", "."): "_", ("v", "v"): "w"}
        i = 0
        while i + 1 < len(pls):
            pair = (pls[i].char, pls[i + 1].char)
            if pair in merge_rules and not pls[i].is_hangul and not pls[i + 1].is_hangul:
                target_ch = merge_rules[pair]
                gap = pls[i + 1].x0 - (pls[i].x0 + pls[i].width)
                if gap <= 2 and target_ch in self._char_variants:
                    wx0 = max(0, pls[i].x0 - 1)
                    wx1 = min(W, pls[i + 1].x0 + pls[i + 1].width + 1)
                    # Current composite SSE (with immediate neighbors if any)
                    ctx_lo = max(0, i - 1)
                    ctx_hi = min(len(pls), i + 3)
                    cur_sse = window_sse(pls[ctx_lo:ctx_hi], wx0, wx1)

                    cand = self._best_variant_at(canvas_rgb, target_ch, pls[i].x0 - 2, pls[i].x0 + 2)
                    if cand is not None:
                        _, repl_pl = cand
                        alt_ctx = pls[ctx_lo:i] + [repl_pl] + pls[i + 2 : ctx_hi]
                        alt_sse = window_sse(alt_ctx, wx0, wx1)
                        # Merging 2 glyphs into 1 saves 1 full glyph complexity bias (2.6 in 3-channel RGB SSE)
                        if alt_sse < cur_sse + 2.8:
                            pls[i : i + 2] = [repl_pl]
                            continue
            i += 1

        # Step 2A-2: Remove any spurious narrow glyph (w <= 3) squeezed into an overlap gap
        # (e.g., 'tIDT2' -> 'tDT2') if true RGB compositing WITHOUT it has lower or comparable SSE!
        i = 1
        while i + 1 < len(pls):
            pl = pls[i]
            if not pl.is_hangul and pl.width <= 3 and pl.char in ("I", "l", "i", "|", "'", "`"):
                ov_left = pl.x0 < pls[i - 1].x0 + pls[i - 1].width
                ov_right = pl.x0 + pl.width > pls[i + 1].x0
                if ov_left or ov_right:
                    wx0 = max(0, pls[i - 1].x0)
                    wx1 = min(W, pls[i + 1].x0 + pls[i + 1].width)
                    cur_sse = window_sse(pls[i - 1 : i + 2], wx0, wx1)
                    alt_sse = window_sse([pls[i - 1], pls[i + 1]], wx0, wx1)
                    if alt_sse < cur_sse + 2.2:
                        pls.pop(i)
                        continue
            i += 1

        # Step 2B: Single-char confusion checks ('_I'/'_l' -> '_t', and pure-pixel+advance 'I' <-> 'l')
        for idx in range(len(pls)):
            if pls[idx].is_hangul:
                continue
            ch = pls[idx].char
            ctx_lo = max(0, idx - 1)
            ctx_hi = min(len(pls), idx + 2)
            wx0 = max(0, pls[idx].x0 - 2)
            wx1 = min(W, pls[idx].x0 + pls[idx].width + 2)

            # Check '_I' / '_l' vs '_t' (underscore overlapping left crossbar of 't')
            if ch in ("I", "l") and idx > 0 and pls[idx - 1].char == "_":
                cur_sse = window_sse(pls[ctx_lo:ctx_hi], wx0, wx1)
                cand_t = self._best_variant_at(canvas_rgb, "t", pls[idx].x0 - 2, pls[idx].x0 + 1)
                if cand_t is not None:
                    _, repl_t = cand_t
                    alt_ctx = pls[ctx_lo:idx] + [repl_t] + pls[idx + 1 : ctx_hi]
                    alt_sse = window_sse(alt_ctx, wx0, wx1)
                    if alt_sse < cur_sse - 0.2:
                        pls[idx] = repl_t
                        continue

            # Pure 3-channel ClearType RGB composite + fixed-window stem-mass verification for 'I' vs 'l'!
            # Evaluates BOTH full window_sse AND the phase-invariant RGB ink integral on the SAME
            # fixed 3-column stem peak window (so 'I' ~32.6..32.9 and 'l' ~29.1..30.7 separate cleanly!).
            if ch in ("I", "l") and "I" in self._char_variants and "l" in self._char_variants:
                y_m0 = max(0, self.baseline_y - 11)
                y_m1 = min(self.canvas_h, self.baseline_y - 4)
                # Find the single fixed 3-column peak window centered on this stem (IDENTICAL pixels for 'I' and 'l'!)
                peak_lo = max(0, pls[idx].x0 - 1)
                peak_hi = min(W - 3, pls[idx].x0 + 1)
                if peak_hi >= peak_lo:
                    peak_x = max(
                        range(peak_lo, peak_hi + 1),
                        key=lambda px: float(canvas_rgb[y_m0:y_m1, px : px + 3, :].sum()),
                    )
                    obs_fixed_m7 = float(canvas_rgb[y_m0:y_m1, peak_x : peak_x + 3, :].sum())
                else:
                    obs_fixed_m7 = float(canvas_rgb[y_m0:y_m1, pls[idx].x0 : pls[idx].x0 + pls[idx].width, :].sum())

                tmpl_I_m7 = float(self.bank.templates["I"].ink_rgb[y_m0:y_m1, :, :].sum())
                tmpl_l_m7 = float(self.bank.templates["l"].ink_rgb[y_m0:y_m1, :, :].sum())
                has_thick_diff = (tmpl_I_m7 - tmpl_l_m7) > 1.8
                is_cal_l = self.bank.templates["l"].source == "calibrated"
                # Apply calibrated Regular offset (+0.85) only on calibrated Regular templates;
                # GDI Bold/uncalibrated templates use their own exact reference mass directly.
                ref_I = tmpl_I_m7
                ref_l = (tmpl_l_m7 + 0.85) if (has_thick_diff and is_cal_l) else tmpl_l_m7

                scores: Dict[str, Tuple[float, GlyphPlacement]] = {}
                for cand_ch in ("I", "l"):
                    best_c = None
                    for vt in self._char_variants[cand_ch]:
                        w_v = vt.ink_rgb.shape[1]
                        for x0_v in range(max(0, pls[idx].x0 - 1), min(W - w_v, pls[idx].x0 + 1) + 1):
                            c_pl = GlyphPlacement(
                                char=cand_ch,
                                x0=x0_v,
                                width=w_v,
                                ink_rgb=vt.ink_rgb,
                                is_calibrated=vt.is_calibrated,
                            )
                            alt_ctx = pls[ctx_lo:idx] + [c_pl] + pls[idx + 1 : ctx_hi]
                            wsse = window_sse(alt_ctx, wx0, wx1)
                            if best_c is None or wsse < best_c[0]:
                                best_c = (wsse, c_pl)
                    if best_c is not None:
                        wsse, c_pl = best_c
                        if has_thick_diff:
                            ref_m = ref_I if cand_ch == "I" else ref_l
                            # Pure physical stroke-thickness RGB integral term (100% phase-invariant on fixed window!)
                            wsse = wsse + 1.50 * ((obs_fixed_m7 - ref_m) ** 2)
                        scores[cand_ch] = (wsse, c_pl)

                if "I" in scores and "l" in scores:
                    sI, plI = scores["I"]
                    sl, pll = scores["l"]
                    best_ch = "I" if sI < sl else "l"
                    pls[idx] = plI if best_ch == "I" else pll
                    margin = abs(sI - sl)
                    # some fonts draw I and l alike (Arial Bold 18: same advance, one ClearType step apart; the
                    # choice was wrong on 'MBOI'). If the other letter passes the gates too, nothing picks one: review
                    twins = False
                    if margin >= 0.25 and self._i_l_twins():
                        alt_pls = list(pls)
                        alt_pls[idx] = pll if best_ch == "I" else plI
                        twins = bool(self._evaluate_zero_trust(canvas_rgb, alt_pls, [])[6])
                    if margin < 0.25 or twins:
                        low_margins.append(f"I/l@{idx}(margin={margin:.2f})")

        # Look-alike readings below: if the other reading passes the gates too, nothing picks one. Nor does it when
        # this reading matched only approximately (browser text, another size: no glyph pixel-exact) and the other
        # one explains all the ink, failing on glyph shape alone: the shape fit is what is approximate there
        # (Calibri 15 px read at 14 px: true 'm' NCC 0.936, wrong 'rn' passed; the GT document's alternatives all
        # leave ink unexplained)
        approx = []

        def ambiguous(alt_pls):
            r = self._evaluate_zero_trust(canvas_rgb, alt_pls, [])
            if r[6]:
                return True
            if not all(x.split("=")[0] in ("worst_char_ncc", "worst_char_mae") for x in r[7]):
                return False
            if not approx:
                approx.append(self._evaluate_zero_trust(canvas_rgb, pls, [])[3] > PIXEL_EXACT_MAE)
            return approx[0]

        # '1' against a bare stem: the wider '1' can stand for 'l' plus the word space after it (Times New Roman
        # browser text: 'hBk7l = ' passed as 'hBk71= ')
        for idx in range(len(pls)):
            ch = pls[idx].char
            for alt in ("lI|" if ch == "1" else "1" if ch in "Il|" else ""):
                cand = self._best_variant_at(canvas_rgb, alt, pls[idx].x0 - 1, pls[idx].x0 + pls[idx].width)
                if cand is None:
                    continue
                alt_pls = list(pls)
                alt_pls[idx] = cand[1]
                if self._evaluate_zero_trust(canvas_rgb, alt_pls, [])[6]:  # shape-only misses: see ambiguous()
                    low_margins.append(f"{ch}/{alt}@{idx}")
                    break

        # the pair merges both ways ('rn' <-> 'm', 'vv' <-> 'w', ...)
        for idx in range(len(pls)):
            if pls[idx].is_hangul:
                continue
            alt_pls = None
            pair = (pls[idx].char, pls[idx + 1].char) if idx + 1 < len(pls) else None
            if pair in merge_rules and not pls[idx + 1].is_hangul:
                cand = self._best_variant_at(canvas_rgb, merge_rules[pair], pls[idx].x0 - 2, pls[idx].x0 + 2)
                if cand is not None:
                    alt_pls = pls[:idx] + [cand[1]] + pls[idx + 2 :]
            for (a, b), m in merge_rules.items():
                if alt_pls is None and pls[idx].char == m:
                    ca = self._best_variant_at(canvas_rgb, a, pls[idx].x0 - 1, pls[idx].x0 + 2)
                    if ca is None:
                        continue
                    end = ca[1].x0 + ca[1].width
                    cb = self._best_variant_at(canvas_rgb, b, end - 2, end + 2)
                    if cb is not None:
                        alt_pls = pls[:idx] + [ca[1], cb[1]] + pls[idx + 1 :]
                        # split: the gates alone ('m' -> 'rn' misses on shape only on the GT document's 'mA')
                        if self._evaluate_zero_trust(canvas_rgb, alt_pls, [])[6]:
                            low_margins.append(f"{m}~split@{idx}")
                            break
                        alt_pls = None
                    continue
            if alt_pls is not None and pair in merge_rules and ambiguous(alt_pls):
                low_margins.append(f"{pls[idx].char}~merge@{idx}")

        return pls, low_margins

    def _assemble_text(self, placements: List[GlyphPlacement]) -> str:
        """Assemble characters and reconstruct spaces using exact GDI sidebearings."""
        if not placements:
            return ""
        out: List[str] = [placements[0].char]
        for i in range(1, len(placements)):
            prev_pl = placements[i - 1]
            cur_pl = placements[i]
            gap = cur_pl.x0 - (prev_pl.x0 + prev_pl.width)
            if prev_pl.is_hangul or cur_pl.is_hangul:
                # Hangul box already includes its full advance width -> space if gap >= 0.55 * space_w
                if gap >= max(2.2, 0.55 * self._space_w):
                    out.append(" ")
            else:
                expected_nospace = self._rsb.get(prev_pl.char, 0.5) + self._lsb.get(cur_pl.char, 0.5)
                space_thresh = expected_nospace + 0.50 * self._space_w
                if gap >= max(2.2, space_thresh):
                    out.append(" ")
            out.append(cur_pl.char)
        return "".join(out)

    def _evaluate_zero_trust(
        self,
        canvas_rgb: np.ndarray,
        placements: List[GlyphPlacement],
        low_margins: List[str],
    ) -> Tuple[float, float, float, float, float, List[str], bool, List[str], np.ndarray]:
        """
        Strict 5-Way Per-Glyph Zero-Trust Verification Gate!
        Never hides a single wrong character behind a line-averaged confidence score.
        """
        W = canvas_rgb.shape[1]
        recon_rgb = _composite_rgb(self.canvas_h, W, placements)

        # Global line metrics
        active = (canvas_rgb.mean(axis=2) > 0.05) | (recon_rgb.mean(axis=2) > 0.05)
        if not active.any():
            return 0.0, 1.0, 1.0, 0.0, 0.0, [], True, [], recon_rgb

        line_mae = float(np.mean(np.abs(canvas_rgb[active] - recon_rgb[active])))
        p_all = canvas_rgb.ravel()
        r_all = recon_rgb.ravel()
        denom_all = float(np.linalg.norm(p_all) * np.linalg.norm(r_all))
        line_ncc = float(np.dot(p_all, r_all) / denom_all) if denom_all > 1e-6 else 0.0
        line_conf = float(np.clip(line_ncc * (1.0 - 0.5 * line_mae), 0.0, 1.0))

        # Per-character worst-case RGB NCC and MAE
        worst_ncc = 1.0
        worst_mae = 0.0
        uncal_chars: List[str] = []

        for pl in placements:
            x0 = max(0, pl.x0)
            x1 = min(W, pl.x0 + pl.width)
            if x1 <= x0:
                continue
            obs_p = canvas_rgb[:, x0:x1, :]
            rec_p = recon_rgb[:, x0:x1, :]
            pf = obs_p.ravel()
            rf = rec_p.ravel()
            d = float(np.linalg.norm(pf) * np.linalg.norm(rf))
            c_ncc = float(np.dot(pf, rf) / d) if d > 1e-6 else 0.0
            c_act = (obs_p.mean(axis=2) > 0.06) | (rec_p.mean(axis=2) > 0.06)
            c_mae = float(np.mean(np.abs(obs_p[c_act] - rec_p[c_act]))) if c_act.any() else 0.0
            pl.char_ncc = c_ncc
            pl.char_mae = c_mae
            # Tiny punctuation ('.', ',', '-', '\'') has very few pixels so 1/3px subpixel phase causes
            # mild NCC/MAE variance even on exact matches; gate tiny punctuation softly while gating all
            # letters/digits/symbols strictly by both NCC and MAE.
            is_tiny_punct = pl.char in (".", ",", "'", "`", "-") and float(obs_p.sum()) < 22.0
            if not is_tiny_punct:
                if c_ncc < worst_ncc:
                    worst_ncc = c_ncc
                if c_mae > worst_mae:
                    worst_mae = c_mae
            else:
                if c_ncc < 0.85 and c_ncc < worst_ncc:
                    worst_ncc = c_ncc
                if c_mae > 0.24 and c_mae > worst_mae:
                    worst_mae = c_mae
            if not pl.is_calibrated and pl.char not in uncal_chars:
                uncal_chars.append(pl.char)

        # Max unexplained dark luminance ink in any 3-column window (catches dropped '_', '.', '-', ',')
        pos_res = np.maximum(0.0, canvas_rgb.mean(axis=2) - recon_rgb.mean(axis=2) - 0.14)
        col_unexp = pos_res.sum(axis=0)
        if len(col_unexp) >= 3:
            win3 = np.convolve(col_unexp, np.ones(3, dtype=np.float32), mode="valid")
            max_unexp = float(win3.max())
        else:
            max_unexp = float(col_unexp.sum()) if len(col_unexp) else 0.0

        # Small punctuation: the window gate above is too lenient for a comma's 1-2px tail, so a ','
        # read as '.' (1,234 -> 1.234) could pass. Any clearly unexplained pixel next to it fails.
        # Measured: real '.'/',' peak residual <= 0.15; comma passed off as '.' = 0.54.
        punct_res = 0.0
        resid = canvas_rgb.mean(axis=2) - recon_rgb.mean(axis=2)
        for pl in placements:
            if pl.char in SMALL_PUNCT:
                x0, x1 = max(0, pl.x0 - 1), min(W, pl.x0 + pl.width + 1)
                if x1 > x0:
                    punct_res = max(punct_res, float(resid[:, x0:x1].max()))

        # Check Zero-Trust Gates
        reasons: List[str] = []
        if punct_res > PUNCT_RESIDUAL_GATE:
            reasons.append(f"punct_unexplained={punct_res:.2f}>{PUNCT_RESIDUAL_GATE:.2f}")
        if worst_ncc < self.ncc_gate:
            reasons.append(f"worst_char_ncc={worst_ncc:.3f}<{self.ncc_gate:.3f}")
        if worst_mae > self.mae_gate:
            reasons.append(f"worst_char_mae={worst_mae:.3f}>{self.mae_gate:.3f}")
        if max_unexp > self.unexplained_gate:
            reasons.append(f"unexplained_ink={max_unexp:.2f}>{self.unexplained_gate:.2f}")
        if self.require_calibrated and uncal_chars:
            reasons.append(f"uncalibrated_chars={uncal_chars}")
        if low_margins:
            reasons.append(f"low_margin={low_margins}")

        verified = len(reasons) == 0
        return line_mae, line_conf, worst_ncc, worst_mae, max_unexp, uncal_chars, verified, reasons, recon_rgb

    def _decode_trimmed_rgb(
        self, sub_rgb: np.ndarray, y_offsets: List[int]
    ) -> Optional[Tuple[float, int, np.ndarray, List[GlyphPlacement]]]:
        H_s, W_s, _ = sub_rgb.shape
        best = None
        for y_off in y_offsets:
            canvas = np.zeros((self.canvas_h, W_s, 3), dtype=np.float32)
            src_y0 = max(0, -y_off)
            dst_y0 = max(0, y_off)
            copy_h = min(H_s - src_y0, self.canvas_h - dst_y0)
            if copy_h <= 0:
                continue
            clipped_ink = float(
                sub_rgb[:src_y0, :, :].mean(axis=2).sum()
                + sub_rgb[src_y0 + copy_h :, :, :].mean(axis=2).sum()
            )
            if clipped_ink > 0.5:
                continue
            canvas[dst_y0 : dst_y0 + copy_h, :, :] = sub_rgb[src_y0 : src_y0 + copy_h, :, :]
            cost, placements = self._decode_canvas_rgb(canvas)
            if best is None or cost < best[0]:
                best = (cost, y_off, canvas, placements)
        return best

    @staticmethod
    def _find_duplicate_scanlines_rgb(sub_rgb: np.ndarray) -> List[int]:
        """Detect nearest-neighbor duplicated horizontal scanlines (vertical capture stretch)."""
        dups: List[int] = []
        luma = sub_rgb.mean(axis=2)
        for y in range(sub_rgb.shape[0] - 1):
            if luma[y].sum() < 1.0:
                continue
            if float(np.max(np.abs(sub_rgb[y] - sub_rgb[y + 1]))) < 0.03:
                dups.append(y)
        return dups

    @staticmethod
    def _find_duplicate_columns_rgb(sub_rgb: np.ndarray) -> List[int]:
        """
        Detect nearest-neighbor duplicated vertical pixel columns (horizontal capture stretch, e.g. P35 x~121).
        Requires >= 5 vertically active ink pixels so horizontal bars ('_', '–', '-', '=') are skipped!
        """
        dups: List[int] = []
        luma = sub_rgb.mean(axis=2)
        for x in range(sub_rgb.shape[1] - 1):
            if (luma[:, x] > 0.25).sum() < 5:
                continue
            if float(np.max(np.abs(sub_rgb[:, x, :] - sub_rgb[:, x + 1, :]))) < 0.035:
                dups.append(x)
        return dups

    def decode_line_rgb(
        self, strip_rgb: np.ndarray, hint_y_off: Optional[int] = None, keep_canvases: bool = False
    ) -> Tuple[DecodeResult, int]:
        """Decode a 3-channel ClearType RGB line strip with Pass 2 refinement & Zero-Trust Gate."""
        luma = strip_rgb.mean(axis=2)
        col_has = (luma > 0.08).any(axis=0)
        xs = np.where(col_has)[0]
        if len(xs) == 0:
            return DecodeResult(text="", residual_mae=0.0, confidence=1.0, num_chars=0, font_profile=self.bank.profile_name), 0

        pad_h = 4 if self.hangul_bank is not None else 2
        x_left = max(0, int(xs[0]) - pad_h)
        x_right = min(strip_rgb.shape[1], int(xs[-1]) + pad_h + 1)
        sub = strip_rgb[:, x_left:x_right, :]

        sub_luma = sub.mean(axis=2)
        ry = np.where((sub_luma > 0.30).any(axis=1))[0]
        if len(ry) == 0:
            ry = np.where((sub_luma > 0.12).any(axis=1))[0]
        if len(ry) == 0:
            return DecodeResult(text="", residual_mae=0.0, confidence=1.0, num_chars=0, font_profile=self.bank.profile_name), 0

        est_y0 = self.baseline_y - int(ry[-1])
        # Only trust row baseline hint if this cell's vertical alignment is within +-3px of the row hint
        # (prevents top-aligned cells like P10 C04 from inheriting a center-aligned C01 baseline!)
        # a lone dash, dot or underscore has no baseline of its own ('-' read '.' or '_'): the row's baseline decides
        flat = int(ry[-1] - ry[0]) + 1 <= 3
        if hint_y_off is not None and (abs(hint_y_off - est_y0) <= 3 or flat):
            fast_cands = [hint_y_off, hint_y_off - 1, hint_y_off + 1]
        else:
            # the lowest ink is the baseline, or a descender 2-4 px below it (p, g, y: 'Package')
            fast_cands = [est_y0, est_y0 + 1, est_y0 - 1, est_y0 + 2, est_y0 + 3, est_y0 + 4]

        best = self._decode_trimmed_rgb(sub, fast_cands)

        def _finalize(cand_tuple):
            _, y_off_c, canvas_c, pls_c = cand_tuple
            pls_ref, lm = self._pass2_verify_and_refine(canvas_c, pls_c)
            metrics = self._evaluate_zero_trust(canvas_c, pls_ref, lm)
            return y_off_c, canvas_c, pls_ref, lm, metrics

        if best is None:
            return DecodeResult(
                text="",
                residual_mae=1.0,
                confidence=0.0,
                num_chars=0,
                worst_char_ncc=0.0,
                worst_char_mae=1.0,
                verified=False,
                audit_reasons=["decode_failed"],
                font_profile=self.bank.profile_name,
            ), 0

        best_y, best_canvas, best_pls, best_lm, best_m = _finalize(best)
        # every glyph shape matched and only brightness (MAE) failed: the baseline is right, so the wide
        # baseline search and the stretched-scanline repair below cannot help - skip them (pass 1 speed)
        shape_ok = bool(best_m[7]) and all(r.startswith("worst_char_mae") for r in best_m[7])

        # Fallback 1: wider vertical baseline search if not verified (skipped during fast font probing)
        if not self.fast_probe and not best_m[6] and not shape_ok:
            tried = set(fast_cands)
            wide_cands = [y for y in range(est_y0 - 4, est_y0 + 7) if y not in tried]
            alt = self._decode_trimmed_rgb(sub, wide_cands)
            if alt is not None:
                ay, ac, apls, alm, am = _finalize(alt)
                if am[2] > best_m[2] + 0.01 or (am[6] and not best_m[6]):
                    best_y, best_canvas, best_pls, best_lm, best_m = ay, ac, apls, alm, am

        # Fallback 2: duplicate scanline removal if still not verified (e.g. 14px vertically stretched row!)
        if not self.fast_probe and not best_m[6] and not shape_ok:
            dups = self._find_duplicate_scanlines_rgb(sub)
            for dy in dups:
                sub_fixed = np.delete(sub, dy, axis=0)
                ry_f = np.where((sub_fixed.mean(axis=2) > 0.30).any(axis=1))[0]
                if len(ry_f) == 0:
                    continue
                est_f = self.baseline_y - int(ry_f[-1])
                cands_f = list(range(est_f - 2, est_f + 5))
                alt = self._decode_trimmed_rgb(sub_fixed, cands_f)
                if alt is not None:
                    ay, ac, apls, alm, am = _finalize(alt)
                    if am[2] > best_m[2] + 0.02 or (am[6] and not best_m[6]):
                        best_y, best_canvas, best_pls, best_lm, best_m = ay, ac, apls, alm, am

        # Fallback 3: duplicate vertical column removal if still not verified (e.g. P35 horizontal 1px stretch!)
        if not self.fast_probe and not best_m[6] and not shape_ok:
            dup_cols = self._find_duplicate_columns_rgb(sub)
            for dx in dup_cols[:12]:
                sub_fixed = np.delete(sub, dx, axis=1)
                alt = self._decode_trimmed_rgb(sub_fixed, [best_y, best_y - 1, best_y + 1])
                if alt is not None:
                    ay, ac, apls, alm, am = _finalize(alt)
                    # Accept if worst_char_ncc improves OR overall line MAE strictly drops (fixes P35 tIDT2 -> tDT2!)
                    if am[2] > best_m[2] + 0.015 or (am[0] < best_m[0] - 0.005 and am[2] >= best_m[2] - 0.005) or (am[6] and not best_m[6]):
                        best_y, best_canvas, best_pls, best_lm, best_m = ay, ac, apls, alm, am
                        if best_m[6]:
                            break

        # Fallback 4: 1px vertical shrink recovery (nearest-neighbor dropped scanline, e.g. P10 12px row!)
        if not self.fast_probe and not best_m[6] and best_m[2] < 0.88:
            ry_cur = np.where((sub.mean(axis=2) > 0.30).any(axis=1))[0]
            h_cur = int(ry_cur[-1] - ry_cur[0] + 1) if len(ry_cur) else 0
            if 10 <= h_cur <= 12:
                # Try inserting 1 interpolated scanline near the middle of the glyph (rows y0+2 .. y1-2)
                for ins_y in range(int(ry_cur[0]) + 2, int(ry_cur[-1]) - 1):
                    mid_row = 0.5 * (sub[ins_y - 1 : ins_y, :, :] + sub[ins_y : ins_y + 1, :, :])
                    sub_exp = np.concatenate([sub[:ins_y, :, :], mid_row, sub[ins_y:, :, :]], axis=0)
                    ry_e = np.where((sub_exp.mean(axis=2) > 0.30).any(axis=1))[0]
                    if len(ry_e) == 0:
                        continue
                    est_e = self.baseline_y - int(ry_e[-1])
                    alt = self._decode_trimmed_rgb(sub_exp, [est_e, est_e - 1, est_e + 1])
                    if alt is not None:
                        ay, ac, apls, alm, am = _finalize(alt)
                        if am[2] > best_m[2] + 0.05 or (am[6] and not best_m[6]):
                            best_y, best_canvas, best_pls, best_lm, best_m = ay, ac, apls, alm, am
                            if best_m[6]:
                                break

        line_mae, line_conf, worst_ncc, worst_mae, max_unexp, uncal, verified, reasons, recon_rgb = best_m
        text = self._assemble_text(best_pls)
        return (
            DecodeResult(
                text=text,
                residual_mae=line_mae,
                confidence=line_conf,
                num_chars=len(best_pls),
                worst_char_ncc=worst_ncc,
                worst_char_mae=worst_mae,
                max_unexplained_ink=max_unexp,
                uncalibrated_chars=uncal,
                low_margin_pairs=best_lm,
                verified=verified,
                audit_reasons=reasons,
                font_profile=self.bank.profile_name,
                obs_canvas_rgb=best_canvas if keep_canvases else None,
                recon_canvas_rgb=recon_rgb if keep_canvases else None,
                glyph_ncc=[(p.char, p.char_ncc) for p in best_pls],
            ),
            best_y,
        )

    def decode_table(
        self, grid: TableGrid, keep_audit_canvases: bool = False
    ) -> Tuple[List[List[str]], List[List[DecodeResult]]]:
        """Decode all cells in a detected TableGrid, returning texts and per-cell DecodeResult metadata."""
        texts: List[List[str]] = []
        details: List[List[DecodeResult]] = []

        for row in grid.rows:
            row_t: List[str] = []
            row_d: List[DecodeResult] = []
            row_base_y_in_cell: Optional[int] = None

            for cell in row:
                if cell.is_empty or not cell.lines:
                    row_t.append("")
                    row_d.append(
                        DecodeResult(
                            text="",
                            residual_mae=0.0,
                            confidence=1.0,
                            num_chars=0,
                            verified=True,
                            font_profile=self.bank.profile_name,
                        )
                    )
                    continue

                line_results: List[DecodeResult] = []
                is_single = len(cell.lines) == 1
                for strip in cell.lines:
                    hint = None
                    if is_single and row_base_y_in_cell is not None and not (_multi_line_row(row) and _flat(strip)):
                        hint = self.baseline_y - (row_base_y_in_cell - strip.y0)
                    res, used_y_off = self.decode_line_rgb(
                        strip.ink_rgb, hint_y_off=hint, keep_canvases=keep_audit_canvases
                    )
                    if is_single and row_base_y_in_cell is None and res.verified:
                        row_base_y_in_cell = strip.y0 + (self.baseline_y - used_y_off)
                    if res.text or not res.verified:
                        line_results.append(res)

                merged = _merge_line_results(line_results, self.bank.profile_name)
                row_t.append(merged.text)
                row_d.append(merged)
            texts.append(row_t)
            details.append(row_d)
        return texts, details


def _merge_line_results(line_results: List[DecodeResult], default_profile: str) -> DecodeResult:
    if not line_results:
        return DecodeResult(text="", residual_mae=0.0, confidence=1.0, num_chars=0, verified=True, font_profile=default_profile)
    text = "\n".join(r.text for r in line_results if r.text)
    worst_ncc = min(r.worst_char_ncc for r in line_results)
    worst_mae = max(r.worst_char_mae for r in line_results)
    max_unexp = max(r.max_unexplained_ink for r in line_results)
    uncal = sorted(set(c for r in line_results for c in r.uncalibrated_chars))
    low_m = [m for r in line_results for m in r.low_margin_pairs]
    reasons = sorted(set(rs for r in line_results for rs in r.audit_reasons))
    verified = all(r.verified for r in line_results)
    # A straight table rule and '___' are pixel-identical: a cell holding only underscores is far more
    # likely a ruling-line fragment (open-sided table) than text. Found on a real census PDF.
    # Same for a cell of only dots/commas/quotes: a speck or scan dust matches '.' (seen on a scanned PDF).
    # A lone '-' (common "n/a" mark) stays allowed.
    if text and set(text) <= set("_.,'`‘’\n"):
        verified = False
        reasons = sorted(set(reasons) | {"punct_only=rule_or_speck?"})
    # Keep worst line's canvases for visual HTML audit diff if cell failed verification
    worst_line = min(line_results, key=lambda r: r.worst_char_ncc)
    return DecodeResult(
        text=text,
        residual_mae=max(r.residual_mae for r in line_results),
        confidence=min(r.confidence for r in line_results),
        num_chars=sum(r.num_chars for r in line_results),
        worst_char_ncc=worst_ncc,
        worst_char_mae=worst_mae,
        max_unexplained_ink=max_unexp,
        uncalibrated_chars=uncal,
        low_margin_pairs=low_m,
        verified=verified,
        audit_reasons=reasons,
        font_profile=worst_line.font_profile or default_profile,
        obs_canvas_rgb=worst_line.obs_canvas_rgb if not verified else None,
        recon_canvas_rgb=worst_line.recon_canvas_rgb if not verified else None,
    )


# Characters never learned from the document: a mis-harvested look-alike would verify itself on pass 2.
LOOKALIKE_CHARS = "Il1|!O0"
PIXEL_TWINS = "Il|"


ONE_OFF_MIN_NCC = 0.88


def _one_glyph_off(res: "DecodeResult") -> bool:
    if not all(r.startswith(("worst_char_mae", "worst_char_ncc")) for r in res.audit_reasons):
        return False
    off = [(c, n) for c, n in res.glyph_ncc if n < 0.945]
    return len(off) == 1 and off[0][1] >= ONE_OFF_MIN_NCC and off[0][0] not in LOOKALIKE_CHARS


def refine_with_document_glyphs(
    dec: "MultiFontDecoder", line_log: List[tuple], max_lines: int = 400
) -> Optional["MultiFontDecoder"]:
    """Self-calibration pass: learn this document's own glyph pixels from lines whose shape is already proven.

    A line qualifies for a font profile when that profile decoded it and it failed no gate except per-glyph MAE
    (brightness), i.e. every glyph shape matched (NCC), nothing was left unexplained and no
    alternative was close. Learned pixels are added as extra variants next to the rendered templates;
    all verification gates on the second pass stay exactly as strict."""
    # every font profile (Regular, Bold, ...) learns only from lines it decoded itself
    learned_any = False
    rebuilt: List[LineDecoder] = []
    for d in [dec.primary] + dec.fallbacks:
        name = d.bank.profile_name
        mine = [(e[0], e[1], e[2] if len(e) > 2 else None) for e in line_log if e[1].text and e[1].font_profile == name]
        # brightness-only failures: shapes proven, but look-alikes (I l 1 | ! O 0) are not learned from them -
        # a mis-harvested look-alike would verify itself on the next pass
        mae_only = [
            (rgb, res.text, LOOKALIKE_CHARS, y)
            for rgb, res, y in mine
            if not res.verified and all(r.startswith("worst_char_mae") for r in res.audit_reasons)
        ]
        # fully verified lines (every gate incl. MAE and margin passed): 1 0 O ! may be learned there; I l | never,
        # they are pixel-identical at small sizes and only spacing tells them apart
        verified = [(rgb, res.text, PIXEL_TWINS, y) for rgb, res, y in mine if res.verified]
        # one glyph drawn differently in this document (e.g. a 'w' with thinner diagonals): every other glyph
        # matched, nothing unexplained, no close alternative, and that one glyph still fits fairly (NCC >= 0.88).
        # Without it such a glyph can never be learned and its cells stay in review forever.
        one_off = [
            (rgb, res.text, LOOKALIKE_CHARS, y)
            for rgb, res, y in mine
            if not res.verified and _one_glyph_off(res)
        ]
        # forced alignment is the slow part: cap the sets
        pairs = mae_only[:max_lines] + verified[: max_lines // 2] + one_off[: max_lines // 2]
        if pairs and d.bank.add_document_phases(pairs, exclude="", min_match_ncc=0.72):
            learned_any = True
            d = LineDecoder(d.bank, hangul_bank=d.hangul_bank, require_calibrated=d.require_calibrated)
        rebuilt.append(d)
    if not learned_any:
        return None
    return MultiFontDecoder(rebuilt[0], fallbacks=rebuilt[1:])


def _flat(strip) -> bool:
    """A dash, dot or underscore alone: the line has no baseline of its own (decode_line_rgb uses the row's)."""
    ry = np.where((strip.ink > 0.30).any(axis=1))[0]
    return len(ry) > 0 and int(ry[-1] - ry[0]) + 1 <= 3


def _multi_line_row(row) -> bool:
    """A wrapped cell in the row: single-line cells may then sit at other heights (top / middle / bottom)."""
    return any(len(c.lines) > 1 for c in row)


class MultiFontDecoder:
    """
    Wraps a primary LineDecoder plus automatic fallback decoders (e.g., Bold, Korean, other font families/sizes).
    Per-cell automatic switching: if primary decoder fails the strict Zero-Trust gate, automatically tries
    fallback profiles and picks the mathematically lowest-error profile!
    """

    def __init__(self, primary: LineDecoder, fallbacks: Optional[List[LineDecoder]] = None):
        self.primary = primary
        self.fallbacks: List[LineDecoder] = list(fallbacks) if fallbacks else []

    def decode_line_rgb(
        self, strip_rgb: np.ndarray, hint_y_off: Optional[int] = None, keep_canvases: bool = False
    ) -> Tuple[DecodeResult, int]:
        res, y_off = self.primary.decode_line_rgb(strip_rgb, hint_y_off=hint_y_off, keep_canvases=keep_canvases)
        # Fast path: skip fallback font trials unless primary genuinely shows wrong-font mismatch
        # (worst_char_ncc < 0.89 or residual_mae > 0.11). Saves ~10x compute on single-font pages!
        if res.verified or not self.fallbacks or (res.worst_char_ncc >= 0.89 and res.residual_mae <= 0.11):
            return res, y_off

        best_res, best_y = res, y_off
        for fb in self.fallbacks:
            alt_res, alt_y = fb.decode_line_rgb(strip_rgb, hint_y_off=None, keep_canvases=keep_canvases)
            if alt_res.verified and not best_res.verified:
                return alt_res, alt_y
            if alt_res.worst_char_ncc - 0.5 * alt_res.worst_char_mae > best_res.worst_char_ncc - 0.5 * best_res.worst_char_mae + 0.02:
                best_res, best_y = alt_res, alt_y
        return best_res, best_y

    def decode_table(
        self,
        grid: TableGrid,
        keep_audit_canvases: bool = False,
        line_log: Optional[List[tuple]] = None,  # (strip ink_rgb, DecodeResult, y offset used)
        only_cells: Optional[set] = None,
    ) -> Tuple[List[List[str]], List[List[DecodeResult]]]:
        """only_cells: decode just these (row, col) cells; others come back as ("", None)."""
        # rows are independent (the baseline hint is per row), so they are spread over worker processes
        # (threads gave nothing: the GIL). Decoding never changes a decoder, so a worker's copy reads the same.
        rows = list(enumerate(grid.rows))
        if only_cells is not None:
            rows = [(ri, r) for ri, r in rows if any((ri, ci) in only_cells for ci in range(len(r)))]
        with _pool_use(len(rows) >= POOL_MIN_ROWS) as pool:
            done = None
            if pool is not None:
                path = _decoder_file(self)
                n = max(1, -(-len(rows) // (3 * _POOL_WORKERS)))  # ~3 chunks per worker evens out slow rows
                try:
                    futs = [pool.submit(_decode_rows_worker, path, rows[i : i + n], keep_audit_canvases,
                                        line_log is not None, only_cells) for i in range(0, len(rows), n)]
                    done = dict(item for f in futs for item in f.result())
                except BrokenProcessPool:  # workers could not start (e.g. a script without a __main__ guard)
                    _disable_pool()
        if done is None:
            done = {ri: self._decode_row(ri, row, keep_audit_canvases, line_log is not None, only_cells) for ri, row in rows}
        out = [done.get(ri) or self._skipped_row(row) for ri, row in enumerate(grid.rows)]
        if line_log is not None:
            for _, _, log in out:
                line_log.extend(log)
        return [t for t, _, _ in out], [d for _, d, _ in out]

    def decode_lines(self, strips: List[np.ndarray]) -> List[DecodeResult]:
        """decode_line_rgb of each strip (no baseline hint), spread over the worker processes: same results."""
        with _pool_use(len(strips) >= POOL_MIN_ROWS) as pool:
            if pool is not None:
                path = _decoder_file(self)
                n = max(1, -(-len(strips) // (3 * _POOL_WORKERS)))
                try:
                    futs = [pool.submit(_decode_lines_worker, path, strips[i : i + n]) for i in range(0, len(strips), n)]
                    return [r for f in futs for r in f.result()]
                except BrokenProcessPool:
                    _disable_pool()
        return [self.decode_line_rgb(st)[0] for st in strips]

    @staticmethod
    def _skipped_row(row):
        return [""] * len(row), [None] * len(row), []

    def _decode_row(self, ri: int, row, keep_audit_canvases: bool, want_log: bool, only_cells: Optional[set]):
        line_log: Optional[list] = [] if want_log else None
        row_t: List[str] = []
        row_d: List[DecodeResult] = []
        row_base_y_in_cell: Optional[int] = None

        for ci, cell in enumerate(row):
            if only_cells is not None and (ri, ci) not in only_cells:
                row_t.append("")
                row_d.append(None)
                continue
            if cell.is_empty or not cell.lines:
                row_t.append("")
                row_d.append(
                    DecodeResult(
                        text="",
                        residual_mae=0.0,
                        confidence=1.0,
                        num_chars=0,
                        verified=True,
                        font_profile=self.primary.bank.profile_name,
                    )
                )
                continue

            line_results: List[DecodeResult] = []
            is_single = len(cell.lines) == 1
            for strip in cell.lines:
                hint = None
                if is_single and row_base_y_in_cell is not None and not (_multi_line_row(row) and _flat(strip)):
                    hint = self.primary.baseline_y - (row_base_y_in_cell - strip.y0)
                res, used_y_off = self.decode_line_rgb(
                    strip.ink_rgb, hint_y_off=hint, keep_canvases=keep_audit_canvases
                )
                if line_log is not None:
                    line_log.append((strip.ink_rgb, res, used_y_off))
                if is_single and row_base_y_in_cell is None and res.verified and res.font_profile == self.primary.bank.profile_name:
                    row_base_y_in_cell = strip.y0 + (self.primary.baseline_y - used_y_off)
                if res.text or not res.verified:
                    line_results.append(res)

            merged = _merge_line_results(line_results, self.primary.bank.profile_name)
            row_t.append(merged.text)
            row_d.append(merged)
        return row_t, row_d, line_log or []


# ---- worker processes for MultiFontDecoder.decode_table ----
POOL_MIN_ROWS = 2  # a task costs a few ms; one row is not worth sending
_POOL_WORKERS = max(1, min(6, (os.cpu_count() or 2) // 2))  # physical cores; each worker holds ~100 MB
_pool: Optional[ProcessPoolExecutor] = None
_pool_dir: Optional[str] = None
_worker_decoders: Dict[str, "MultiFontDecoder"] = {}
_DECODER_SEQ = itertools.count()


def _row_pool() -> Optional[ProcessPoolExecutor]:
    global _pool, _pool_dir
    if _pool is None and _POOL_WORKERS > 1 and os.environ.get("FINE_OCR_WORKERS") != "1":
        if _pool_dir is None:
            _pool_dir = tempfile.mkdtemp(prefix=f"fine_ocr_dec_{os.getpid()}_")  # pid: see web.remove_stale_temp_dirs
            atexit.register(shutil.rmtree, _pool_dir, True)
        _pool = ProcessPoolExecutor(_POOL_WORKERS, initializer=_watch_parent, initargs=(os.getpid(), _pool_dir))
        atexit.register(_pool.shutdown, cancel_futures=True)
    return _pool


POOL_IDLE_S = 120.0  # unused this long, the workers end (memory back); the next table starts them again (~1 s)
_pool_lock = threading.Lock()
_pool_busy = 0
_pool_timer: Optional[threading.Timer] = None


@contextmanager
def _pool_use(wanted: bool = True):
    """The worker pool for one batch, or None (decode in this process). Not shut down while any batch uses it."""
    global _pool_busy, _pool_timer
    pool = None
    if wanted:
        with _pool_lock:
            pool = _row_pool()
            if pool is not None:
                _pool_busy += 1
                if _pool_timer is not None:
                    _pool_timer.cancel()
                    _pool_timer = None
    try:
        yield pool
    finally:
        if pool is not None:
            with _pool_lock:
                _pool_busy -= 1
                if _pool_busy == 0 and _pool is not None:
                    _pool_timer = threading.Timer(POOL_IDLE_S, _idle_shutdown)
                    _pool_timer.daemon = True
                    _pool_timer.start()


def _idle_shutdown() -> None:
    global _pool, _pool_timer
    with _pool_lock:
        _pool_timer = None
        if _pool_busy == 0 and _pool is not None:
            _pool.shutdown(wait=False, cancel_futures=True)  # decoder files stay: a new pool reads them again
            _pool = None


def _watch_parent(parent_pid: int, pool_dir: str) -> None:
    """Worker start: when the app goes away without a clean exit (killed, crashed), its atexit cleanup never runs.
    Then each worker removes the decoder files (document glyphs) and exits instead of lingering."""
    import threading

    def wait():
        if os.name == "nt":
            import ctypes

            k32 = ctypes.windll.kernel32
            h = k32.OpenProcess(0x00100000, False, parent_pid)  # SYNCHRONIZE
            if h:
                k32.WaitForSingleObject(h, 0xFFFFFFFF)
        else:
            import time

            while os.getppid() == parent_pid:
                time.sleep(1.0)
        shutil.rmtree(pool_dir, ignore_errors=True)
        os._exit(0)

    threading.Thread(target=wait, daemon=True).start()


def _disable_pool() -> None:
    global _POOL_WORKERS, _pool
    _POOL_WORKERS = 1
    if _pool is not None:
        _pool.shutdown(wait=False, cancel_futures=True)
        _pool = None


def _decoder_file(dec: "MultiFontDecoder") -> str:
    """The decoder pickled once to a private temp file (it can hold glyphs learned from the document): workers
    load it once each instead of receiving 4 MB per task. Removed with the decoder, and at exit."""
    global _pool_dir
    path = getattr(dec, "_pool_path", None)
    if path is None:
        # never reused: workers cache decoders by path, and id() + a file count repeated once an old decoder's
        # file was removed (a later table was then read with an earlier table's font)
        path = os.path.join(_pool_dir, f"{os.getpid()}_{next(_DECODER_SEQ)}.pkl")
        with open(path, "wb") as f:
            pickle.dump(dec, f, protocol=pickle.HIGHEST_PROTOCOL)
        dec._pool_path = path
        weakref.finalize(dec, lambda p=path: os.path.exists(p) and os.remove(p))
    return path


def _worker_decoder(path: str) -> "MultiFontDecoder":
    dec = _worker_decoders.get(path)
    if dec is None:
        if len(_worker_decoders) >= 4:
            _worker_decoders.pop(next(iter(_worker_decoders)))
        with open(path, "rb") as f:
            dec = _worker_decoders[path] = pickle.load(f)
    return dec


def _decode_rows_worker(path: str, rows, keep: bool, want_log: bool, only_cells: Optional[set]):
    dec = _worker_decoder(path)
    return [(ri, dec._decode_row(ri, row, keep, want_log, only_cells)) for ri, row in rows]


def _decode_lines_worker(path: str, strips):
    dec = _worker_decoder(path)
    return [dec.decode_line_rgb(st)[0] for st in strips]
