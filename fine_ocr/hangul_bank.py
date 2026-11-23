"""2-Stage Hierarchical Korean (Hangul) ClearType RGB BLAS Bank (2,350 KS X 1001 + 11,172 full Unicode fallback)."""

from __future__ import annotations

import os
import re
from contextlib import contextmanager
from typing import Dict, List, Optional, Tuple

import numpy as np

from .font_backend import render_hangul_batch_rgb
from .glyph_bank import compute_canvas_geometry

DEFAULT_CACHE_DIR = os.path.join("data", "font_cache")

# Stage B (rare 8,822 syllables) renders for ~2s per font. Font detection compares many candidate fonts
# and the 2,350 common syllables are enough to tell them apart, so detection switches Stage B off.
_RARE_DISABLED = 0


@contextmanager
def no_rare_fallback():
    global _RARE_DISABLED
    _RARE_DISABLED += 1
    try:
        yield
    finally:
        _RARE_DISABLED -= 1


def get_ksx1001_hangul() -> List[str]:
    """Return the standard 2,350 KS X 1001 common Korean Hangul syllables."""
    syllables: List[str] = []
    for b1 in range(0xB0, 0xC9):
        for b2 in range(0xA1, 0xFF):
            try:
                ch = bytes([b1, b2]).decode("euc-kr")
                if "\uAC00" <= ch <= "\uD7A3":
                    syllables.append(ch)
            except UnicodeDecodeError:
                pass
    return syllables


def get_all_unicode_hangul() -> List[str]:
    """Return all 11,172 modern Hangul syllables (U+AC00..U+D7A3)."""
    return [chr(cp) for cp in range(0xAC00, 0xD7A4)]


def _safe_cache_name(font_face: str, weight: int, font_height: int) -> str:
    clean = re.sub(r"[^A-Za-z0-9가-힣_-]+", "_", font_face).strip("_")
    return f"hangul_{clean}_w{weight}_h{abs(font_height)}.npz"


def _render_hangul_batch(
    chars: List[str],
    font_face: str,
    weight: int,
    font_height: int,
    canvas_h: int,
    baseline_y: int,
    box_w: Optional[int] = None,
) -> Tuple[np.ndarray, int, float]:
    """Batch-render Hangul syllables cross-platform (Win32 GDI on Windows, FreeType on Linux)."""
    return render_hangul_batch_rgb(chars, font_face, weight, font_height, canvas_h, baseline_y, box_w=box_w)


class HangulBank:
    """
    Fast 2-stage Hangul ClearType RGB template matcher:
      - Stage A: KS X 1001 2,350 common syllables via single BLAS SGEMM (~0.08 ms/syllable)
      - Stage B: On-demand full 11,172 Unicode syllable fallback ONLY when Stage A fails strict gate
    """

    def __init__(
        self,
        chars: List[str],
        templates_rgb: np.ndarray,  # (N, canvas_h, box_w, 3) float32
        font_face: str,
        font_weight: int,
        font_height: int,
        canvas_h: int,
        baseline_y: int,
        advance: float,
    ):
        self.chars = chars
        self.templates_rgb = templates_rgb.astype(np.float32)
        self.font_face = font_face
        self.font_weight = font_weight
        self.font_height = font_height
        self.canvas_h = canvas_h
        self.baseline_y = baseline_y
        self.box_w = int(templates_rgb.shape[2])
        self.advance = advance

        # Flattened BLAS matrix (N, D)
        self.mat = np.ascontiguousarray(
            self.templates_rgb.reshape(len(chars), -1), dtype=np.float32
        )
        self.norms_sq = (self.mat * self.mat).sum(axis=1)
        self.norms = np.sqrt(np.maximum(self.norms_sq, 1e-8))
        self.min_energy = float(np.percentile(self.norms_sq, 5))

        # Lazy Stage B rare-syllable index (built ONLY if an unseen rare syllable appears!)
        self._rare_chars: Optional[List[str]] = None
        self._rare_mat: Optional[np.ndarray] = None
        self._rare_norms_sq: Optional[np.ndarray] = None
        self._rare_norms: Optional[np.ndarray] = None
        self._rare_rgb: Optional[np.ndarray] = None

    @classmethod
    def get_or_build(
        cls,
        font_face: str,
        font_height: int,
        weight: int = 400,
        cache_dir: str = DEFAULT_CACHE_DIR,
    ) -> "HangulBank":
        """Load cached 2,350-syllable Hangul ClearType bank, or synthesize & cache it once (~0.6s)."""
        canvas_h, baseline_y = compute_canvas_geometry(font_height)
        os.makedirs(cache_dir, exist_ok=True)
        cpath = os.path.join(cache_dir, _safe_cache_name(font_face, weight, font_height))
        if os.path.exists(cpath):
            d = np.load(cpath, allow_pickle=False)
            chars = list(d["chars"])
            # Stored as uint8 [0..255] to keep cache compact (~2MB!)
            tmpls = d["templates_u8"].astype(np.float32) / 255.0
            return cls(
                chars=chars,
                templates_rgb=tmpls,
                font_face=font_face,
                font_weight=weight,
                font_height=font_height,
                canvas_h=int(d["canvas_h"]),
                baseline_y=int(d["baseline_y"]),
                advance=float(d["advance"]),
            )

        chars = get_ksx1001_hangul()
        tmpls, box_w, adv = _render_hangul_batch(
            chars, font_face, weight, font_height, canvas_h, baseline_y
        )
        # Verify the font actually supports Hangul (not tofu boxes: '가' and '나' must differ!)
        if len(chars) >= 2 and float(np.mean(np.abs(tmpls[0] - tmpls[1]))) < 0.01:
            raise ValueError(f"Font {font_face!r} does not contain distinct Hangul glyphs.")

        np.savez_compressed(
            cpath,
            chars=np.array(chars),
            templates_u8=np.clip(np.round(tmpls * 255.0), 0, 255).astype(np.uint8),
            canvas_h=np.array(canvas_h),
            baseline_y=np.array(baseline_y),
            advance=np.array(adv),
        )
        return cls(
            chars=chars,
            templates_rgb=tmpls,
            font_face=font_face,
            font_weight=weight,
            font_height=font_height,
            canvas_h=canvas_h,
            baseline_y=baseline_y,
            advance=adv,
        )

    def _ensure_rare_index(self) -> None:
        if self._rare_chars is not None:
            return
        ks_set = set(self.chars)
        rare = [c for c in get_all_unicode_hangul() if c not in ks_set]
        tmpls, _, _ = _render_hangul_batch(
            rare,
            self.font_face,
            self.font_weight,
            self.font_height,
            self.canvas_h,
            self.baseline_y,
            box_w=self.box_w,
        )
        self._rare_chars = rare
        self._rare_rgb = tmpls
        self._rare_mat = np.ascontiguousarray(tmpls.reshape(len(rare), -1), dtype=np.float32)
        self._rare_norms_sq = (self._rare_mat * self._rare_mat).sum(axis=1)
        self._rare_norms = np.sqrt(np.maximum(self._rare_norms_sq, 1e-8))

    def match_positions(
        self,
        canvas_rgb: np.ndarray,
        positions: List[int],
        rare_ncc_trigger: float = 0.92,
    ) -> Dict[int, Tuple[str, float, float, np.ndarray]]:
        """
        Match candidate starting x positions against all 2,350 KS X 1001 Hangul syllables
        in a single BLAS call (~0.08ms/pos). Falls back to full 11,172 Unicode if NCC < rare_ncc_trigger.
        Returns {x0: (char, sse, ncc, template_rgb)}.
        """
        if not positions:
            return {}
        W = canvas_rgb.shape[1]
        valid_pos = [x for x in positions if 0 <= x and x + self.box_w <= W]
        if not valid_pos:
            return {}

        patches = np.stack(
            [canvas_rgb[:, x : x + self.box_w, :] for x in valid_pos], axis=0
        ).astype(np.float32)
        X = np.ascontiguousarray(patches.reshape(len(valid_pos), -1), dtype=np.float32)
        x_sq = (X * X).sum(axis=1)
        x_norm = np.sqrt(np.maximum(x_sq, 1e-8))

        dots = X @ self.mat.T  # (M, 2350) single BLAS SGEMM!
        sses = x_sq[:, None] + self.norms_sq[None, :] - 2.0 * dots
        best_k = np.argmin(sses, axis=1)

        out: Dict[int, Tuple[str, float, float, np.ndarray]] = {}
        for i, x0 in enumerate(valid_pos):
            k = int(best_k[i])
            sse = float(sses[i, k])
            ncc = float(dots[i, k] / (x_norm[i] * self.norms[k]))
            ch = self.chars[k]
            tmpl = self.templates_rgb[k]

            # Stage B: Rare Hangul syllable fallback (full 11,172 Unicode) if Stage A looks like a
            # square Hangul block (decent energy) yet didn't hit high NCC in KS X 1001!
            if _RARE_DISABLED == 0 and 0.65 <= ncc < rare_ncc_trigger and x_sq[i] >= 0.55 * self.min_energy:
                self._ensure_rare_index()
                assert self._rare_mat is not None and self._rare_norms_sq is not None
                assert self._rare_norms is not None and self._rare_chars is not None and self._rare_rgb is not None
                r_dots = X[i] @ self._rare_mat.T
                r_sses = x_sq[i] + self._rare_norms_sq - 2.0 * r_dots
                rk = int(np.argmin(r_sses))
                r_sse = float(r_sses[rk])
                if r_sse < sse:
                    sse = r_sse
                    ncc = float(r_dots[rk] / (x_norm[i] * self._rare_norms[rk]))
                    ch = self._rare_chars[rk]
                    tmpl = self._rare_rgb[rk]

            out[x0] = (ch, sse, ncc, tmpl)
        return out
