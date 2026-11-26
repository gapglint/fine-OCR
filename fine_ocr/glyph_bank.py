"""3-Channel ClearType RGB Font Glyph Bank with physical 1/3px subpixel phases & MultiFontBank."""

from __future__ import annotations

import json
import string
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .font_backend import render_charset_rgb
from .grid_detector import detect_table

# Default printable ASCII + datasheet symbols
DEFAULT_CHARSET = (
    string.digits
    + string.ascii_uppercase
    + string.ascii_lowercase
    + "._-,=()[]+/&:%<>~'\"*?!;:#@$"
    + "\u2013"  # en-dash –
    + "\u00b5"  # micro sign µ
    + "\u00b1"  # plus-minus ±
    + "\u00b0"  # degree °
    + "\u03a9"  # greek capital omega Ω
    + "’‘“”"  # typographic quotes (Office auto-format; without them a curly apostrophe was read as ')
)


def compute_canvas_geometry(font_height: int) -> Tuple[int, int]:
    """Compute canonical (canvas_h, baseline_y) for any GDI font height (e.g. -12..-36)."""
    ah = abs(font_height)
    if ah <= 18:
        return 24, 17
    canvas_h = int(round(ah * 1.35)) + 2
    baseline_y = int(round(canvas_h * 0.72))
    return canvas_h, baseline_y


def shift_cleartype_rgb(ink_rgb: np.ndarray, subpixels: int) -> np.ndarray:
    """
    Physical LCD RGB subpixel shift!
    In RGB-stripe ClearType, shifting horizontally by +1/3 px is literally shifting the
    flattened [R0, G0, B0, R1, G1, B1, ...] subpixel array right by 1 element!
    """
    if subpixels == 0:
        return ink_rgb.copy()
    h, w, _ = ink_rgb.shape
    flat = ink_rgb.reshape(h, w * 3)
    pad = abs(subpixels)
    # Pad extra pixel column so shifted ink isn't truncated
    out_w = w + 1
    out_flat = np.zeros((h, out_w * 3), dtype=np.float32)
    if subpixels > 0:
        # Shift right by `subpixels` subpixels (e.g., +1 = +1/3px, +2 = +2/3px)
        out_flat[:, subpixels : subpixels + w * 3] = flat
    else:
        # Shift left by `pad` subpixels (start from pixel offset 1 so nothing clips)
        start = 3 - pad
        out_flat[:, start : start + w * 3] = flat
    out = out_flat.reshape(h, out_w, 3)
    # Trim all-zero outer columns
    col_max = out.max(axis=(0, 2))
    xs = np.where(col_max > 0.14)[0]
    if len(xs) == 0:
        return ink_rgb.copy()
    return out[:, int(xs[0]) : int(xs[-1]) + 1, :].copy()


@dataclass
class GlyphTemplate:
    char: str
    ink_rgb: np.ndarray  # (canvas_h, w, 3) float32 in [0, 1] -- primary template
    lsb: float  # left sidebearing in pixels
    rsb: float  # right sidebearing in pixels
    advance: float  # exact advance width in pixels
    source: str = "gdi"  # 'gdi' or 'calibrated'
    sample_count: int = 0
    extra_phases: List[np.ndarray] = field(default_factory=list)  # additional calibrated RGB subpixel phases

    @property
    def width(self) -> int:
        return int(self.ink_rgb.shape[1])

    @property
    def ink(self) -> np.ndarray:
        return self.ink_rgb.mean(axis=2)


def _cluster_rgb_phases(patches: List[np.ndarray], max_clusters: int = 3) -> Tuple[np.ndarray, List[np.ndarray]]:
    """
    Cluster harvested RGB patches of a character into up to 3 exact ClearType subpixel phases
    (instead of blurring 0/3, 1/3, 2/3 phases into a single smeared average!).
    """
    if len(patches) <= 2:
        med = np.mean(np.stack(patches, axis=0), axis=0).astype(np.float32)
        return np.where(med < 0.025, 0.0, med).astype(np.float32), []

    stack = np.stack(patches, axis=0)  # (N, H, W, 3)
    # Compute subpixel horizontal center-of-mass across R, G, B subpixels for each patch
    n, h, w, _ = stack.shape
    sub = stack.reshape(n, h, w * 3)
    sx = np.arange(w * 3, dtype=np.float32)[None, None, :]
    mass = sub.sum(axis=(1, 2)) + 1e-6
    com = (sub * sx).sum(axis=(1, 2)) / mass  # in subpixel units (3 subpixels = 1 pixel)

    # Greedy phase clustering within +-0.45 subpixels (~0.15 px) so 0/3, 1/3, 2/3 phases stay sharp!
    order = np.argsort(com)
    clusters: List[List[int]] = []
    for idx in order:
        c_val = float(com[idx])
        placed = False
        for cl in clusters:
            mean_c = float(np.mean([com[i] for i in cl]))
            if abs(c_val - mean_c) <= 0.45:
                cl.append(int(idx))
                placed = True
                break
        if not placed:
            clusters.append([int(idx)])

    # Keep largest clusters up to max_clusters
    clusters.sort(key=len, reverse=True)
    kept = [cl for cl in clusters[:max_clusters] if len(cl) >= 2]
    if not kept:
        kept = [list(range(n))]

    phase_tmpls: List[np.ndarray] = []
    for cl in kept:
        sub_stack = stack[cl]
        med = (
            np.median(sub_stack, axis=0).astype(np.float32)
            if len(cl) >= 3
            else np.mean(sub_stack, axis=0).astype(np.float32)
        )
        med = np.where(med < 0.025, 0.0, med).astype(np.float32)
        phase_tmpls.append(med)

    return phase_tmpls[0], phase_tmpls[1:]


class GlyphBank:
    """Stores baseline-aligned 3-channel ClearType RGB glyph templates and sidebearing metrics."""

    def __init__(
        self,
        templates: Dict[str, GlyphTemplate],
        space_width: float = 5.0,
        font_face: str = "Arial",
        font_height: int = -18,
        font_weight: int = 400,
        canvas_h: int = 24,
        baseline_y: int = 17,
        quality: int = 6,
    ):
        self.templates = templates
        self.quality = quality  # GDI lfQuality: 6 ClearType natural, 5 ClearType (Excel, classic apps)
        self.space_width = space_width
        self.font_face = font_face
        self.font_height = font_height
        self.font_weight = font_weight
        self.canvas_h = canvas_h
        self.baseline_y = baseline_y

    @property
    def profile_name(self) -> str:
        w_str = "Bold" if self.font_weight >= 600 else "Regular"
        q = {5: " ClearType", 4: " Grayscale"}.get(getattr(self, "quality", 6), "")  # banks saved before quality: 6
        return f"{self.font_face} {w_str} ({abs(self.font_height)}px){q}"

    @classmethod
    def from_windows_gdi(
        cls,
        font_face: str = "Arial",
        font_height: int = -18,
        weight: int = 400,
        quality: int = 6,
        charset: str = DEFAULT_CHARSET,
    ) -> "GlyphBank":
        """Synthesize a baseline-aligned 3-channel RGB glyph bank (Win32 GDI ClearType on Windows, FreeType on Linux)."""
        canvas_h, baseline_y = compute_canvas_geometry(font_height)
        raw_map, space_w = render_charset_rgb(
            charset=charset,
            font_face=font_face,
            font_height=font_height,
            weight=weight,
            canvas_h=canvas_h,
            baseline_y=baseline_y,
            quality=quality,
        )
        templates: Dict[str, GlyphTemplate] = {}
        for ch, (ink_rgb, lsb, rsb, adv) in raw_map.items():
            templates[ch] = GlyphTemplate(
                char=ch,
                ink_rgb=ink_rgb,
                lsb=lsb,
                rsb=rsb,
                advance=adv,
                source="gdi",
                sample_count=0,
            )
        return cls(
            templates=templates,
            space_width=float(space_w),
            font_face=font_face,
            font_height=font_height,
            font_weight=weight,
            canvas_h=canvas_h,
            baseline_y=baseline_y,
            quality=quality,
        )

    def calibrate_from_ground_truth(
        self,
        pdf_path: str,
        gt_json_path: str,
        min_match_ncc: float = 0.72,
    ) -> Dict[str, int]:
        """Harvest multi-phase exact 3-channel ClearType RGB bitmaps from AI-Vision Ground Truth pages."""
        with open(gt_json_path, "r", encoding="utf-8") as f:
            gt_data = json.load(f)

        pairs: List[Tuple[np.ndarray, str]] = []

        from .pdf_loader import PDFImageLoader  # only calibration reads PDFs: keeps worker processes light

        with PDFImageLoader(pdf_path) as loader:
            for page_entry in gt_data["pages"]:
                pnum = int(page_entry["page"])
                gt_rows = page_entry["rows"]
                pimg = loader.get_page_image(pnum)
                if pimg is None:
                    continue
                grid = detect_table(pimg.rgb)
                if len(grid.rows) != len(gt_rows):
                    raise ValueError(
                        f"Page {pnum}: detected {len(grid.rows)} data rows, GT has {len(gt_rows)} rows."
                    )

                for cell_row, gt_row in zip(grid.rows, gt_rows):
                    for cell, gt_text in zip(cell_row, gt_row):
                        gt_text = gt_text.strip()
                        if not gt_text or cell.is_empty:
                            continue
                        gt_lines = [ln.strip() for ln in gt_text.split("\n") if ln.strip()]
                        if len(gt_lines) != len(cell.lines):
                            continue
                        for strip, line_str in zip(cell.lines, gt_lines):
                            pairs.append((strip.ink_rgb, line_str))

        return self.calibrate_from_pairs(pairs, min_match_ncc=min_match_ncc)

    def calibrate_from_pairs(
        self,
        pairs: List[Tuple[np.ndarray, str]],
        min_match_ncc: float = 0.72,
    ) -> Dict[str, int]:
        """Harvest multi-phase real-pixel RGB templates from (line ink_rgb strip, known text) pairs.

        Text may come from ground truth or from lines that already passed the pixel verification gates."""
        harvested = self._harvest_patches(pairs, min_match_ncc)

        stats: Dict[str, int] = {}
        for ch, patches in harvested.items():
            if not patches:
                continue
            primary_rgb, extras = _cluster_rgb_phases(patches, max_clusters=3)
            old = self.templates[ch]
            self.templates[ch] = GlyphTemplate(
                char=ch,
                ink_rgb=primary_rgb,
                lsb=old.lsb,
                rsb=old.rsb,
                advance=old.advance,
                source="calibrated",
                sample_count=len(patches),
                extra_phases=extras,
            )
            stats[ch] = len(patches)
        return stats

    def _harvest_patches(
        self, pairs: List[Tuple[np.ndarray, str]], min_match_ncc: float, exclude: str = ""
    ) -> Dict[str, List[np.ndarray]]:
        """pairs: (strip, text[, per-line exclude[, known y offset]]) - a per-line exclude overrides `exclude`;
        a known y offset (from the decode that produced the text) skips the vertical search."""
        harvested: Dict[str, List[np.ndarray]] = {}
        for pair in pairs:
            strip_rgb, line_str = pair[0], pair[1]
            excl = pair[2] if len(pair) > 2 else exclude
            y_hint = pair[3] if len(pair) > 3 else None
            aligned = self._forced_align_line_rgb(strip_rgb, line_str, y_hint=y_hint)
            if aligned is None:
                continue
            canvas_rgb, placements = aligned
            for ch, x0, w_c, ncc in placements:
                if ncc >= min_match_ncc and ch not in excl:
                    harvested.setdefault(ch, []).append(canvas_rgb[:, x0 : x0 + w_c, :].copy())
        return harvested

    def add_document_phases(
        self,
        pairs: List[Tuple[np.ndarray, str]],
        exclude: str,
        min_match_ncc: float = 0.95,
        min_samples: int = 3,
    ) -> Dict[str, int]:
        """Self-calibration: append the document's own glyph pixels as extra variants.

        Unlike calibrate_*, the rendered template stays primary and source stays 'gdi', so no
        decoder bias is added and characters without samples keep competing on equal terms.
        `exclude` (or a per-line third tuple element) lists characters not to learn from that line."""
        stats: Dict[str, int] = {}
        for ch, patches in self._harvest_patches(pairs, min_match_ncc, exclude).items():
            t = self.templates.get(ch)
            if t is None or len(patches) < min_samples or any(p.shape != t.ink_rgb.shape for p in patches):
                continue
            primary, extras = _cluster_rgb_phases(patches, max_clusters=3)
            t.extra_phases = list(t.extra_phases or []) + [primary] + extras
            stats[ch] = len(patches)
        return stats

    def _forced_align_line_rgb(
        self, strip_rgb: np.ndarray, text: str, y_hint: Optional[int] = None
    ) -> Optional[Tuple[np.ndarray, List[Tuple[str, int, int, float]]]]:
        """Forced-align a known ground-truth string onto a 3-channel ClearType RGB line strip."""
        chars = [c for c in text if c != " "]
        if not chars or any(c not in self.templates for c in chars):
            return None
        has_space_before: List[bool] = []
        saw_space = False
        for ch in text:
            if ch == " ":
                saw_space = True
            else:
                has_space_before.append(saw_space)
                saw_space = False

        luma = strip_rgb.mean(axis=2)
        col_has = (luma > 0.08).any(axis=0)
        xs = np.where(col_has)[0]
        if len(xs) == 0:
            return None
        x_left = max(0, int(xs[0]) - 2)
        x_right = min(strip_rgb.shape[1], int(xs[-1]) + 3)
        sub = strip_rgb[:, x_left:x_right, :]
        H_s, W_s, _ = sub.shape

        row_ink = (sub.mean(axis=2) > 0.30).any(axis=1)
        ry = np.where(row_ink)[0]
        if len(ry) == 0:
            return None
        est_y0 = self.baseline_y - int(ry[-1])
        # 3 instead of 10 offsets when the decoder already found the line's baseline (most of the learning time)
        y_offsets = range(y_hint - 1, y_hint + 2) if y_hint is not None else range(est_y0 - 4, est_y0 + 6)

        best_overall = None
        for y_off in y_offsets:
            canvas = np.zeros((self.canvas_h, W_s, 3), dtype=np.float32)
            src_y0 = max(0, -y_off)
            dst_y0 = max(0, y_off)
            copy_h = min(H_s - src_y0, self.canvas_h - dst_y0)
            if copy_h <= 0:
                continue
            canvas[dst_y0 : dst_y0 + copy_h, :, :] = sub[src_y0 : src_y0 + copy_h, :, :]
            res = self._dp_forced_align_canvas_rgb(canvas, chars, has_space_before)
            if res is None:
                continue
            total_cost, placements = res
            if best_overall is None or total_cost < best_overall[0]:
                best_overall = (total_cost, canvas, placements)

        if best_overall is None:
            return None
        return best_overall[1], best_overall[2]

    def _dp_forced_align_canvas_rgb(
        self,
        canvas: np.ndarray,
        chars: List[str],
        has_space_before: List[bool],
    ) -> Optional[Tuple[float, List[Tuple[str, int, int, float]]]]:
        """Align `chars` onto 3-channel RGB `canvas` using exact DP."""
        W = canvas.shape[1]
        N = len(chars)
        col_energy = np.cumsum(np.concatenate([[0.0], (canvas * canvas).sum(axis=(0, 2))]))

        # plain Python lists: numpy scalar indexing made this loop most of the learning time (same arithmetic
        # in the same order, so the alignment is unchanged)
        INF = 1e18
        dp = [[INF] * (W + 1) for _ in range(N)]
        back_x0 = [[-1] * (W + 1) for _ in range(N)]
        back_prev = [[-1] * (W + 1) for _ in range(N)]
        ce = col_energy.tolist()

        for i, ch in enumerate(chars):
            tmpl = self.templates[ch]
            tw = tmpl.width
            if tw > W:
                return None
            # sliding_window_view on axis=1 -> (H, W-tw+1, 3, tw)
            windows = np.lib.stride_tricks.sliding_window_view(canvas, tw, axis=1)
            # Transpose to (W-tw+1, H, tw, 3)
            patches = windows.transpose(1, 0, 3, 2)
            diff = patches - tmpl.ink_rgb[None, :, :, :]
            sse = (diff * diff).sum(axis=(1, 2, 3)).tolist()

            if i == 0:
                for x0 in range(min(5, W - tw + 1)):
                    dp[0][x0 + tw] = ce[x0] + sse[x0]
                    back_x0[0][x0 + tw] = x0
            else:
                prev_tmpl = self.templates[chars[i - 1]]
                exp_gap = prev_tmpl.rsb + tmpl.lsb + (self.space_width if has_space_before[i] else 0.0)
                min_gap = int(np.floor(exp_gap)) - 2
                max_gap = int(np.ceil(exp_gap)) + 3
                min_gap = max(1, min_gap) if has_space_before[i] else max(-2, min_gap)

                prev, cur, bx, bp = dp[i - 1], dp[i], back_x0[i], back_prev[i]
                for xp in range(W + 1):
                    base_c = prev[xp]
                    if base_c >= INF * 0.5:
                        continue
                    x0_lo = max(0, xp + min_gap)
                    x0_hi = min(W - tw, xp + max_gap)
                    for x0 in range(x0_lo, x0_hi + 1):
                        gap_bg = ce[x0] - ce[xp] if x0 > xp else 0.0
                        gap_pen = 0.10 * ((x0 - xp - exp_gap) ** 2)
                        cand = base_c + gap_bg + sse[x0] + gap_pen
                        xe = x0 + tw
                        if cand < cur[xe]:
                            cur[xe] = cand
                            bx[xe] = x0
                            bp[xe] = xp

        best_end = -1
        best_cost = INF
        for xe in range(max(0, W - 5), W + 1):
            if dp[N - 1][xe] < INF * 0.5:
                c = dp[N - 1][xe] + (ce[W] - ce[xe])
                if c < best_cost:
                    best_cost = c
                    best_end = xe
        if best_end < 0:
            return None

        placements: List[Tuple[str, int, int, float]] = []
        xe = best_end
        for i in range(N - 1, -1, -1):
            ch = chars[i]
            tmpl = self.templates[ch]
            x0 = back_x0[i][xe]
            patch = canvas[:, x0 : x0 + tmpl.width, :]
            p_flat = patch.ravel()
            t_flat = tmpl.ink_rgb.ravel()
            denom = float(np.linalg.norm(p_flat) * np.linalg.norm(t_flat))
            ncc = float(np.dot(p_flat, t_flat) / denom) if denom > 1e-6 else 0.0
            placements.append((ch, x0, tmpl.width, ncc))
            xe = back_prev[i][xe]
        placements.reverse()
        return best_cost, placements

    def to_npz_dict(self, prefix: str = "") -> Tuple[dict, Dict[str, np.ndarray]]:
        chars = sorted(self.templates.keys())
        meta = {
            "space_width": self.space_width,
            "font_face": self.font_face,
            "font_height": self.font_height,
            "font_weight": self.font_weight,
            "canvas_h": self.canvas_h,
            "baseline_y": self.baseline_y,
            "quality": getattr(self, "quality", 6),
            "chars": [],
        }
        arrays: Dict[str, np.ndarray] = {}
        for idx, ch in enumerate(chars):
            t = self.templates[ch]
            key = f"{prefix}g_{idx}"
            arrays[key] = t.ink_rgb.astype(np.float32)
            extra_keys = []
            for e_i, ep in enumerate(t.extra_phases):
                ek = f"{prefix}g_{idx}_e{e_i}"
                arrays[ek] = ep.astype(np.float32)
                extra_keys.append(ek)
            meta["chars"].append(
                {
                    "key": key,
                    "extra_keys": extra_keys,
                    "char": t.char,
                    "lsb": t.lsb,
                    "rsb": t.rsb,
                    "advance": t.advance,
                    "source": t.source,
                    "sample_count": t.sample_count,
                }
            )
        return meta, arrays

    @classmethod
    def from_npz_dict(cls, meta: dict, data) -> "GlyphBank":
        templates: Dict[str, GlyphTemplate] = {}
        for item in meta["chars"]:
            arr = data[item["key"]].astype(np.float32)
            if arr.ndim == 2:
                # Backward compatibility with v1 grayscale .npz
                arr = np.repeat(arr[:, :, None], 3, axis=2)
            extras = [data[ek].astype(np.float32) for ek in item.get("extra_keys", [])]
            templates[item["char"]] = GlyphTemplate(
                char=item["char"],
                ink_rgb=arr,
                lsb=float(item["lsb"]),
                rsb=float(item["rsb"]),
                advance=float(item["advance"]),
                source=item["source"],
                sample_count=int(item["sample_count"]),
                extra_phases=extras,
            )
        return cls(
            templates=templates,
            space_width=float(meta["space_width"]),
            font_face=str(meta["font_face"]),
            font_height=int(meta["font_height"]),
            font_weight=int(meta.get("font_weight", 400)),
            canvas_h=int(meta.get("canvas_h", 24)),
            baseline_y=int(meta.get("baseline_y", 17)),
            quality=int(meta.get("quality", 6)),
        )

    def save(self, path: str) -> None:
        meta, arrays = self.to_npz_dict()
        arrays["meta_json"] = np.array(json.dumps(meta, ensure_ascii=False))
        np.savez_compressed(path, **arrays)

    @classmethod
    def load(cls, path: str) -> "GlyphBank":
        data = np.load(path, allow_pickle=False)
        meta = json.loads(str(data["meta_json"]))
        return cls.from_npz_dict(meta, data)


class MultiFontBank:
    """Container managing a primary GlyphBank plus automatic fallback font profiles (e.g. Bold, Korean, other sizes)."""

    def __init__(self, primary: GlyphBank, fallbacks: Optional[List[GlyphBank]] = None):
        self.primary = primary
        self.fallbacks: List[GlyphBank] = list(fallbacks) if fallbacks else []

    @property
    def all_banks(self) -> List[GlyphBank]:
        return [self.primary] + self.fallbacks

    def save(self, path: str) -> None:
        all_metas = []
        all_arrays: Dict[str, np.ndarray] = {}
        for idx, b in enumerate(self.all_banks):
            m, arrs = b.to_npz_dict(prefix=f"b{idx}_")
            all_metas.append(m)
            all_arrays.update(arrs)
        all_arrays["multi_meta_json"] = np.array(json.dumps({"banks": all_metas}, ensure_ascii=False))
        np.savez_compressed(path, **all_arrays)

    @classmethod
    def load(cls, path: str) -> "MultiFontBank":
        data = np.load(path, allow_pickle=False)
        if "multi_meta_json" in data:
            meta = json.loads(str(data["multi_meta_json"]))
            banks = [GlyphBank.from_npz_dict(m, data) for m in meta["banks"]]
            return cls(primary=banks[0], fallbacks=banks[1:])
        return cls(primary=GlyphBank.load(path))
