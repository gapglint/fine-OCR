"""Generalized deterministic table grid, multi-table, colored-cell, and 3-channel ClearType RGB strip detector."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Tuple

import numpy as np


# Empirically measured Windows ClearType gamma transfer exponent for bg=128 vs bg=255
GRAY_BG_GAMMA = 1.10
LIGHT_BG_GAMMA = 1.20  # light grey header fills (~229): without it bold headers miss the MAE gate by ~0.01


@dataclass
class TextLineStrip:
    """A single horizontal line of text cropped from inside a cell."""
    y0: int  # relative to cell top
    y1: int  # exclusive, relative to cell top
    rgb: np.ndarray  # (h, w, 3) uint8
    ink_rgb: np.ndarray  # (h, w, 3) float32 in [0, 1], 0=background, 1=ink (gamma-normalized!)
    ink: np.ndarray  # (h, w) float32 in [0, 1], luminance average of ink_rgb
    bg_luma: float = 255.0


@dataclass
class CellBox:
    row_idx: int
    col_idx: int
    x0: int
    y0: int
    x1: int
    y1: int
    is_shaded: bool
    is_empty: bool
    rgb: np.ndarray
    bg_rgb: Tuple[float, float, float] = (255.0, 255.0, 255.0)
    lines: List[TextLineStrip] = field(default_factory=list)


@dataclass
class TableGrid:
    h_lines: List[int]
    v_lines: List[int]
    header_row_count: int
    num_data_rows: int
    num_cols: int
    section_region_y1: int
    rows: List[List[CellBox]]  # data rows only, shape [num_data_rows][num_cols]
    header_rows: List[List[CellBox]] = field(default_factory=list)
    review: Dict[Tuple[int, int], str] = field(default_factory=dict)  # (data row, col) -> why it needs review
    two_col_borderless: bool = False  # may still be a sidebar beside body text: checked once the text is read


def _cluster_indices(idx: np.ndarray, max_gap: int = 2) -> List[int]:
    if len(idx) == 0:
        return []
    groups: List[List[int]] = [[int(idx[0])]]
    for v in idx[1:]:
        iv = int(v)
        if iv <= groups[-1][-1] + max_gap:
            groups[-1].append(iv)
        else:
            groups.append([iv])
    return [int(round(float(np.mean(g)))) for g in groups]


def normalize_cleartype_rgb(inner_rgb: np.ndarray) -> Tuple[np.ndarray, Tuple[float, float, float]]:
    """
    Convert an arbitrary-background RGB cell crop into gamma-normalized 3-channel ClearType ink in [0, 1].
    Handles white (255), gray shaded (128), light gray header (229), and colored Excel fills (yellow/green/blue).
    """
    arr = inner_rgb.astype(np.float32)
    # Per-channel median gives true cell background even when text covers 20-30% of the cell
    bg_rgb = np.median(arr, axis=(0, 1))  # (3,)
    bg_luma = float(bg_rgb.mean())

    # Light text on dark background (e.g. white/red text on black header)
    if bg_luma < 50.0:
        # Invert: ink is brighter than dark background
        denom = np.maximum(255.0 - bg_rgb, 1.0)
        ink_rgb = np.clip((arr - bg_rgb[None, None, :]) / denom[None, None, :], 0.0, 1.0)
        return ink_rgb.astype(np.float32), (float(bg_rgb[0]), float(bg_rgb[1]), float(bg_rgb[2]))

    # Standard dark text on light/gray/colored background
    # Apply ClearType gamma correction when background is significantly darker than white (e.g., bg=128)
    gamma = GRAY_BG_GAMMA if bg_luma < 200.0 else LIGHT_BG_GAMMA if bg_luma < 245.0 else 1.0
    valid_ch = bg_rgb >= 55.0
    ink_rgb = np.zeros_like(arr, dtype=np.float32)

    for c in range(3):
        if valid_ch[c]:
            ratio = np.clip(arr[:, :, c] / float(bg_rgb[c]), 0.0, 1.0)
            if gamma != 1.0:
                ink_rgb[:, :, c] = np.clip(1.0 - np.power(ratio, gamma), 0.0, 1.0)
            else:
                ink_rgb[:, :, c] = np.clip(1.0 - ratio, 0.0, 1.0)

    # For saturated colored fills (e.g. pure yellow RGB(255,255,0) where B=0),
    # copy average contrast from valid channels into the zero-contrast channel
    if valid_ch.any() and not valid_ch.all():
        mean_valid = ink_rgb[:, :, valid_ch].mean(axis=2)
        for c in range(3):
            if not valid_ch[c]:
                ink_rgb[:, :, c] = mean_valid

    # Handle genuinely colored text (e.g. red text RGB(255,0,0) on white/yellow background in Excel tables):
    # Unlike black ClearType text (which always has many pure-black core pixels where ch_min > 0.50),
    # genuinely colored ink has ZERO pure-black core pixels ((ch_min > 0.50).sum() < 3)!
    ch_max = ink_rgb.max(axis=2)
    ch_min = ink_rgb.min(axis=2)
    colored_ink_mask = (ch_max > 0.60) & ((ch_max - ch_min) > 0.45)
    if colored_ink_mask.sum() > 15 and (ch_min > 0.50).sum() < 3:
        ink_rgb = np.repeat(ch_max[:, :, None], 3, axis=2)

    # grey text (#555 on a web page): no pixel reaches full ink. A stroke pixel the text covers fully has the text
    # colour, so coverage = ink / that pixel's ink. Black text (core ~1) and empty cells (core < 0.3) are unchanged.
    core = float(ink_rgb.mean(axis=2).max()) if ink_rgb.size else 0.0
    if 0.3 < core < 0.8:
        ink_rgb = np.clip(ink_rgb / core, 0.0, 1.0)

    return ink_rgb, (float(bg_rgb[0]), float(bg_rgb[1]), float(bg_rgb[2]))


def split_cell_lines(cell_rgb: np.ndarray, pad: int = 2) -> Tuple[List[TextLineStrip], Tuple[float, float, float]]:
    """Split a cell image into horizontal 3-channel ClearType RGB text line strips."""
    h, w, _ = cell_rgb.shape
    if h <= 2 * pad + 2 or w <= 2 * pad + 2:
        return [], (255.0, 255.0, 255.0)
    inner = cell_rgb[pad : h - pad, pad : w - pad]
    ink_rgb, bg_rgb = normalize_cleartype_rgb(inner)
    ink = ink_rgb.mean(axis=2).astype(np.float32)
    bg_luma = float(sum(bg_rgb) / 3.0)

    # Zero out any thick vertical/horizontal solid border bars along inner edges (e.g. Excel thick dividers!)
    if inner.shape[1] > 8:
        for side in (0, 1):
            rng = range(0, min(10, inner.shape[1] // 3)) if side == 0 else range(inner.shape[1] - 1, max(0, inner.shape[1] - 11), -1)
            for edge_c in rng:
                if (ink[:, edge_c] > 0.65).mean() > 0.72:
                    ink[:, edge_c] = 0.0
                    ink_rgb[:, edge_c, :] = 0.0
                else:
                    break
    if inner.shape[0] > 4:
        for edge_r in (0, inner.shape[0] - 1):
            if (ink[edge_r, :] > 0.65).mean() > 0.7:
                ink[edge_r, :] = 0.0
                ink_rgb[edge_r, :, :] = 0.0

    # A row has text ink if any pixel has ink > 0.14
    row_has_ink = (ink > 0.14).any(axis=1)
    ys = np.where(row_has_ink)[0]
    if len(ys) == 0:
        return [], bg_rgb

    # Merge vertical ink runs separated by <= 3 pixels (keeps 'i'/'j' dots, '=', Hangul jamo intact)
    spans: List[Tuple[int, int]] = []
    s = int(ys[0])
    prev = s
    for y in ys[1:]:
        iy = int(y)
        if iy <= prev + 3:
            prev = iy
        else:
            spans.append((s, prev + 1))
            s = iy
            prev = iy
    spans.append((s, prev + 1))

    # Split abnormally tall spans (> 25px when text lines touch vertically) at minimum horizontal projection
    refined_spans: List[Tuple[int, int]] = []
    for y0, y1 in spans:
        if y1 - y0 > 26:
            stack = [(y0, y1)]
            while stack:
                a, b = stack.pop()
                if b - a <= 26:
                    refined_spans.append((a, b))
                    continue
                proj = ink[a:b, :].sum(axis=1)
                lo = max(8, (b - a) // 4)
                hi = min((b - a) - 8, (3 * (b - a)) // 4)
                if lo >= hi:
                    refined_spans.append((a, b))
                    continue
                split_rel = lo + int(np.argmin(proj[lo:hi]))
                split_y = a + split_rel
                stack.append((split_y + 1, b))
                stack.append((a, split_y))
        else:
            refined_spans.append((y0, y1))

    refined_spans.sort(key=lambda t: t[0])

    # Merge tiny floating underscore/descender slivers (height <= 3px, e.g. '_' in 'WR_DLT_LotID')
    # that sit <= 6px below a normal text line back into that text line!
    merged_spans: List[Tuple[int, int]] = []
    for y0, y1 in refined_spans:
        if merged_spans and (y1 - y0) <= 3 and (y0 - merged_spans[-1][1]) <= 6 and (y1 - merged_spans[-1][0]) <= 22:
            merged_spans[-1] = (merged_spans[-1][0], y1)
        else:
            merged_spans.append((y0, y1))

    strips: List[TextLineStrip] = []
    for y0, y1 in merged_spans:
        sub_ink = ink[y0:y1, :]
        if sub_ink.sum() < 1.2:
            continue
        ya = max(0, y0 - 2)
        yb = min(inner.shape[0], y1 + 2)
        strips.append(
            TextLineStrip(
                y0=ya + pad,
                y1=yb + pad,
                rgb=inner[ya:yb, :].copy(),
                ink_rgb=ink_rgb[ya:yb, :].copy(),
                ink=ink[ya:yb, :].copy(),
                bg_luma=bg_luma,
            )
        )
    return strips, bg_rgb


def _find_grid_lines_in_band(
    gray: np.ndarray,
    y_start: int,
    y_end: int,
    dark_thresh: float = 55.0,
) -> Tuple[List[int], List[int]]:
    """Detect horizontal and vertical border lines inside a vertical slice [y_start, y_end)."""
    band = gray[y_start:y_end, :]
    bh, bw = band.shape

    # Horizontal borders: > 60% of band width is dark (or strong horizontal edge for gray Excel borders)
    h_idx = np.where((band < dark_thresh).mean(axis=1) > 0.60)[0]
    if len(h_idx) < 2:
        # Fallback for gray borders (e.g. RGB(180,180,180) Excel gridlines): sharp vertical derivative
        dy = np.abs(np.diff(band.astype(np.float32), axis=0))
        h_idx = np.where((dy > 18.0).mean(axis=1) > 0.60)[0]
    h_lines = [y_start + y for y in _cluster_indices(h_idx, max_gap=2)]
    if len(h_lines) < 2:
        return [], []

    # Vertical borders spanning [h_lines[0], h_lines[-1]]
    tbl = gray[h_lines[0] : h_lines[-1] + 1, :]
    v_idx = np.where((tbl < dark_thresh).mean(axis=0) > 0.48)[0]
    if len(v_idx) < 2:
        dx = np.abs(np.diff(tbl.astype(np.float32), axis=1))
        v_idx = np.where((dx > 18.0).mean(axis=0) > 0.48)[0]
    v_lines = _cluster_indices(v_idx, max_gap=2)
    return h_lines, v_lines


def _build_table_grid(rgb: np.ndarray, h_lines: List[int], v_lines: List[int], check_clipped: bool = True,
                      header_fill: bool = True) -> TableGrid:
    H, W, _ = rgb.shape
    gray = rgb.mean(axis=2)

    if check_clipped:
        # Handle top border clipped off by screenshot
        if h_lines[0] > 40:
            top_med = float(np.median(gray[max(0, h_lines[0] - 30) : h_lines[0] - 2, W // 4 : 3 * W // 4]))
            if 215 <= top_med <= 242:
                h_lines = [0] + h_lines

        # Handle bottom border clipped off by screenshot (e.g. P35 last row 350.2),
        # while NEVER swallowing a schematic/diagram below a finished table (e.g. P15)!
        rem_h = H - h_lines[-1]
        if 18 < rem_h <= 140:
            rem = gray[h_lines[-1] + 3 : H - 1, :]
            # Confirm vertical table borders actually continue into the clipped bottom row
            v_check_cols = [x for x in v_lines if 0 <= x < W]
            v_cont = float((rem[:, v_check_cols] < 85).mean()) if v_check_cols else 0.0
            if (rem < 120).sum() > 40 and v_cont > 0.35:
                h_lines = h_lines + [H - 1]

        # Re-detect vertical borders with updated [h_lines[0], h_lines[-1]]
        tbl_gray = gray[h_lines[0] : h_lines[-1] + 1, :]
        v_idx = _continuous_columns(tbl_gray < 55, np.where((tbl_gray < 55).mean(axis=0) > 0.48)[0])
        if len(v_idx) >= 2:
            v_lines = _cluster_indices(v_idx, max_gap=2)

        if len(v_lines) >= 2:
            if v_lines[0] > 40:
                left_strip = tbl_gray[:, 2 : v_lines[0] - 2]
                if (left_strip < 120).sum() > 40:
                    v_lines = [0] + v_lines
            if W - v_lines[-1] > 40:
                right_strip = tbl_gray[:, v_lines[-1] + 2 : W - 2]
                if (right_strip < 120).sum() > 40:
                    v_lines = v_lines + [W - 1]

    # Classify leading header rows (light gray / colored header fill distinct from white body)
    header_row_count = 0
    for r in range(len(h_lines) - 1 if header_fill else 0):
        y0, y1 = h_lines[r], h_lines[r + 1]
        if y1 - y0 < 8:
            continue
        band = gray[y0 + 2 : y1 - 2, v_lines[0] + 2 : v_lines[-1] - 2]
        med = float(np.median(band))
        if 205 <= med <= 243:
            header_row_count = r + 1
        else:
            break

    num_cols = len(v_lines) - 1

    def _extract_row(r_h_idx: int, out_r_idx: int) -> List[CellBox]:
        y0, y1 = h_lines[r_h_idx], h_lines[r_h_idx + 1]
        row_cells: List[CellBox] = []
        for c in range(num_cols):
            x0, x1 = v_lines[c], v_lines[c + 1]
            cell_rgb = rgb[y0:y1, x0:x1]
            inner_gray = (
                cell_rgb[2:-2, 2:-2].mean(axis=2)
                if (y1 - y0 > 6 and x1 - x0 > 6)
                else cell_rgb.mean(axis=2)
            )
            med = float(np.median(inner_gray))
            is_shaded = med < 245.0
            lines, bg_rgb = split_cell_lines(cell_rgb, pad=2)
            row_cells.append(
                CellBox(
                    row_idx=out_r_idx,
                    col_idx=c,
                    x0=x0,
                    y0=y0,
                    x1=x1,
                    y1=y1,
                    is_shaded=is_shaded,
                    is_empty=(len(lines) == 0),
                    rgb=cell_rgb,
                    bg_rgb=bg_rgb,
                    lines=lines,
                )
            )
        return row_cells

    header_rows: List[List[CellBox]] = []
    for r in range(header_row_count):
        if h_lines[r + 1] - h_lines[r] >= 12:
            header_rows.append(_extract_row(r, len(header_rows)))

    data_rows: List[List[CellBox]] = []
    for r in range(header_row_count, len(h_lines) - 1):
        if h_lines[r + 1] - h_lines[r] < 12:
            continue
        data_rows.append(_extract_row(r, len(data_rows)))

    return TableGrid(
        h_lines=h_lines,
        v_lines=v_lines,
        header_row_count=header_row_count,
        num_data_rows=len(data_rows),
        num_cols=num_cols,
        section_region_y1=h_lines[0],
        rows=data_rows,
        header_rows=header_rows,
    )


def _detect_excel_colored_table(rgb: np.ndarray) -> Optional[TableGrid]:
    """
    Generalized Excel / colored-spreadsheet table detector (e.g. P68 '8.0 Trim').
    Detects light gray Excel gridlines (RGB ~204..230), black borders, and sharp colored-cell transitions!
    """
    H, W, _ = rgb.shape
    arr = rgb.astype(np.float32)
    gray = arr.mean(axis=2)
    chroma = arr.max(axis=2) - arr.min(axis=2)

    is_grid = (gray < 60) | ((gray >= 185) & (gray <= 238) & (chroma < 14))
    dy = np.zeros_like(gray)
    dy[1:] = np.abs(arr[1:] - arr[:-1]).max(axis=2)
    dx = np.zeros_like(gray)
    dx[:, 1:] = np.abs(arr[:, 1:] - arr[:, :-1]).max(axis=2)

    h_sig = is_grid | (dy > 35.0)
    v_sig = is_grid | (dx > 35.0)

    h_lines = _cluster_indices(np.where(h_sig.mean(axis=1) > 0.45)[0], max_gap=3)
    if len(h_lines) < 3:
        return None
    y0, y1 = h_lines[0], h_lines[-1]
    v_cand = np.where(v_sig[y0 : y1 + 1, :].mean(axis=0) > 0.38)[0]
    v_lines = _cluster_indices(_continuous_columns(v_sig[y0 : y1 + 1, :], v_cand), max_gap=4)
    if len(v_lines) < 3:
        return None

    if v_lines[0] > 30 and (gray[y0 : y1 + 1, 2 : v_lines[0] - 2] < 150).sum() > 20:
        v_lines = [0] + v_lines
    if W - v_lines[-1] > 30 and (gray[y0 : y1 + 1, v_lines[-1] + 2 : W - 2] < 150).sum() > 20:
        v_lines = v_lines + [W - 1]

    valid_col_spans = [
        (v_lines[c], v_lines[c + 1])
        for c in range(len(v_lines) - 1)
        if (v_lines[c + 1] - v_lines[c]) >= 14
    ]
    if len(valid_col_spans) < 2:
        return None

    data_rows: List[List[CellBox]] = []
    for r in range(len(h_lines) - 1):
        ry0, ry1 = h_lines[r], h_lines[r + 1]
        if ry1 - ry0 < 12:
            continue
        row_cells: List[CellBox] = []
        any_text = False
        for ci, (cx0, cx1) in enumerate(valid_col_spans):
            cell_rgb = rgb[ry0:ry1, cx0:cx1]
            inner_gray = (
                cell_rgb[2:-2, 2:-2].mean(axis=2)
                if (ry1 - ry0 > 6 and cx1 - cx0 > 6)
                else cell_rgb.mean(axis=2)
            )
            med = float(np.median(inner_gray))
            lines, bg_rgb = split_cell_lines(cell_rgb, pad=1)
            if lines:
                any_text = True
            row_cells.append(
                CellBox(
                    row_idx=len(data_rows),
                    col_idx=ci,
                    x0=cx0,
                    y0=ry0,
                    x1=cx1,
                    y1=ry1,
                    is_shaded=(med < 245.0),
                    is_empty=(len(lines) == 0),
                    rgb=cell_rgb,
                    bg_rgb=bg_rgb,
                    lines=lines,
                )
            )
        if any_text:
            data_rows.append(row_cells)

    if not data_rows:
        return None
    flat_v = [valid_col_spans[0][0]] + [s[1] for s in valid_col_spans]
    return TableGrid(
        h_lines=h_lines,
        v_lines=flat_v,
        header_row_count=0,
        num_data_rows=len(data_rows),
        num_cols=len(valid_col_spans),
        section_region_y1=h_lines[0],
        rows=data_rows,
        header_rows=[],
    )


def detect_tables(rgb: np.ndarray) -> List[TableGrid]:
    """
    Detect one or more tables on a page (supports black-bordered Word/PPT tables, multi-table pages like P02,
    mixed JPEG+diagram pages like P15, AND colored Excel screenshots with light-gray gridlines like P68!).
    """
    H, W, _ = rgb.shape
    gray = rgb.mean(axis=2)

    # Find all horizontal full-width dark borders across the page
    h_idx = np.where((gray < 55).mean(axis=1) > 0.55)[0]
    all_h = _cluster_indices(h_idx, max_gap=2)

    max_h_gap = max((all_h[i + 1] - all_h[i] for i in range(len(all_h) - 1)), default=0)
    # If <= 3 black horizontal lines (or huge >140px gap with no black inner row borders, e.g. Excel screenshot P68),
    # try generalized Excel colored-gridline detector when it finds a much richer grid!
    excel_tbl = None
    if len(all_h) <= 3 or (len(all_h) <= 6 and max_h_gap > 140):
        excel_tbl = _detect_excel_colored_table(rgb)
        if excel_tbl is None or excel_tbl.num_data_rows < 4 or excel_tbl.num_cols < 6:
            excel_tbl = None
    # A black-bordered table with tall rows (8-line cells) also trips the "big gap" test: use the Excel
    # result only when the bordered path fails or finds fewer rows (it merged header + first row otherwise).
    try:
        tables = _detect_bordered_tables(rgb, gray, all_h)
    except ValueError:
        if excel_tbl is not None:
            return [excel_tbl]
        loose = _detect_borderless_table(rgb)  # only on pages without any ruled table
        if loose is not None:
            return [loose]
        raise
    if excel_tbl is not None and excel_tbl.num_data_rows > max(t.num_data_rows for t in tables):
        return [excel_tbl]
    return tables


BORDERLESS_MIN_ROWS = 3
BORDERLESS_MIN_COLS = 3
BORDERLESS_TWO_COL_MIN_ROWS = 4  # two columns need more evidence (two-column prose leaves the same blank band)
BORDERLESS_FILL = 0.6  # each row has text in at least this share of the columns, each column in this share of rows
BORDERLESS_SPILL_SHARE = 0.25  # at most this share of a table's lines may run across a column gap


def _detect_borderless_table(rgb: np.ndarray) -> Optional[TableGrid]:
    """A table without rules (idea from img2table, MIT: columns from whitespace that persists down the rows,
    rows from text lines). Cell text is still proven pixel by pixel like any other.
    - A line whose text runs across a column gap does not end the table: its cells are joined into the leftmost
      one and sent to review ("spans_columns"), since it could also be two cells set too close together.
    - A wrapped cell: a line closer to the one above than rows are to each other, with text only in columns the
      row already uses, joins that row; the joined cell goes to review ("wrapped_cell_joined"), since a real row
      set tightly would look the same.
    - Two columns only when neither column reads like prose (many words, lines filling the column)."""
    gray = rgb.mean(axis=2)
    bg = float(np.median(gray))
    if bg < 200:
        return None  # dark or coloured page: the ink threshold below assumes dark text on a light background
    ink = gray < bg - 60
    rows_ink = ink.any(axis=1)
    lines = []  # (y0, y1) text lines
    y = 0
    H, W = ink.shape
    while y < H:
        if rows_ink[y]:
            y1 = y
            while y1 < H and rows_ink[y1]:
                y1 += 1
            if y1 - y >= 5:
                lines.append((y, y1))
            y = y1
        else:
            y += 1
    if len(lines) < BORDERLESS_MIN_ROWS:
        return None
    lh = float(np.median([b - a for a, b in lines]))
    gap_min = max(8, int(round(lh * 1.0)))
    narrow_min = max(3, round(0.25 * lh))  # narrower than this at a column gap: the text runs across it

    def gaps(blank: np.ndarray) -> List[Tuple[int, int]]:
        """Interior blank runs at least gap_min wide (between the leftmost and rightmost ink)."""
        cols = np.where(~blank)[0]
        if len(cols) == 0:
            return []
        out, x, x_end = [], cols[0], cols[-1]
        while x < x_end:
            if blank[x]:
                x1 = x
                while x1 < x_end and blank[x1]:
                    x1 += 1
                if x1 - x >= gap_min:
                    out.append((x, x1))
                x = x1
            else:
                x += 1
        return out

    line_blank = [~ink[a:b].any(axis=0) for a, b in lines]

    def longest(k: int, a: int, b: int) -> int:
        """Widest blank run of line k inside [a, b)."""
        d = np.diff(np.concatenate([[0], line_blank[k][a:b].astype(np.int8), [0]]))
        return int((np.where(d == -1)[0] - np.where(d == 1)[0]).max(initial=0))

    def run_at(k: int, x: int) -> int:
        """Width of line k's blank run through x (0 on ink)."""
        lb = line_blank[k]
        if not lb[x]:
            return 0
        a = x
        while a > 0 and lb[a - 1]:
            a -= 1
        b = x
        while b + 1 < len(lb) and lb[b + 1]:
            b += 1
        return b - a + 1

    def best_run(min_cols: int, min_rows: int):
        best = None
        for i in range(len(lines)):
            blank = line_blank[i].copy()
            j = k = i  # j: last line whose blanks shaped the column gaps
            pending: List[int] = []  # lines across a gap, kept only if the table goes on after them
            spill = 0
            while k + 1 < len(lines) and lines[k + 1][0] - lines[k][1] < 2.5 * lh:
                k += 1
                nb = blank & line_blank[k]
                cur = gaps(blank)
                ng = len(gaps(nb))
                if j > i and ng < len(cur):  # gaps settled over 2+ lines: this line narrows or crosses one of them
                    w = [longest(k, a, b) for a, b in cur]
                    if min(w) >= narrow_min:  # only narrower (Excel AutoFit): the line belongs, the gaps stay
                        j = k
                        spill += len(pending)
                        pending = []
                        continue
                    if (2 * sum(v >= narrow_min for v in w) >= len(cur)
                            and spill + len(pending) < max(1, int(BORDERLESS_SPILL_SHARE * (k - i + 1)))):
                        pending.append(k)
                        continue
                if ng < min_cols - 1:
                    break
                blank, j = nb, k
                spill += len(pending)
                pending = []
            g = gaps(blank)
            n = j - i + 1
            if n >= min_rows and len(g) >= min_cols - 1 and (best is None or n > best[1] - best[0]):
                best = (i, j + 1, g)
        return best

    two_col = False
    best = best_run(BORDERLESS_MIN_COLS, BORDERLESS_MIN_ROWS)
    if best is None:
        best = best_run(2, BORDERLESS_TWO_COL_MIN_ROWS)
        two_col = True
    if best is None:
        return None
    i0, i1, g = best
    if two_col and len(g) != 1:
        return None
    ks = list(range(i0, i1))

    def place(a: int, b: int) -> int:
        """The separator inside a gap: middle of the widest stretch blank in the most lines (a longest cell may
        reach into the gap the other lines leave)."""
        cnt = np.sum([line_blank[k][a:b] for k in ks], axis=0)
        d = np.diff(np.concatenate([[0], (cnt == cnt.max()).astype(np.int8), [0]]))
        st, en = np.where(d == 1)[0], np.where(d == -1)[0]
        t = int(np.argmax(en - st))
        return int(a + (st[t] + en[t] - 1) // 2)

    seps = [place(a, b) for a, b in g]
    sel = [lines[k] for k in ks]
    xs = [x for a, b in sel for x in np.where(ink[a:b].any(axis=0))[0][[0, -1]]]
    left, right = max(0, min(xs) - 6), min(W - 1, max(xs) + 6)
    # a blank band narrower than a column gap at the same x in every line, with text on both sides in 2+ lines:
    # from 0.75 line height it is a column gap (Excel AutoFit columns). Narrower, aligned word spaces
    # ('전원 전압' / '대기 전류') look the same: split there and send every cell whose column depends on it to review.
    edges_x = [left] + seps + [right]
    # measured: word spaces <= 0.55 line height (Malgun 7 px at 13), Excel AutoFit gaps >= 0.9 (15 px at 16)
    sure_gap = 0.75 * lh
    narrow, sure = [], []
    for c in range(len(edges_x) - 1):
        x0, x1 = edges_x[c] + 1, edges_x[c + 1]
        band = np.stack([line_blank[k][x0:x1] for k in ks]).all(axis=0)
        d = np.diff(np.concatenate([[0], band.astype(np.int8), [0]]))
        for a, b in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
            if b - a >= max(3, 0.25 * lh) and sum(
                    (~line_blank[k][x0 : x0 + a]).any() and (~line_blank[k][x0 + b : x1]).any() for k in ks) >= 2:
                (sure if b - a >= sure_gap else narrow).append(int(x0 + (a + b) // 2))
    wide = set(seps) | set(sure)
    # a narrow band with text on its right in every line but the top one, whose text is only on its left: a word
    # space in the first column's entries ('항목' over '전원 전압'). Not split; that column goes to review
    spaces = []
    for x in narrow:
        bounds = sorted(seps + sure + narrow)
        lo = max([left] + [v for v in bounds if v < x])
        hi = min([right] + [v for v in bounds if v > x])
        top = ink[sel[0][0] : sel[0][1]]
        if top[:, lo + 1 : x].any() and not top[:, x:hi].any() and all(ink[a:b, x:hi].any() for a, b in sel[1:]):
            spaces.append(x)
    narrow = [x for x in narrow if x not in spaces]
    seps = sorted(seps + sure + narrow)
    v_lines = [left] + seps + [right]
    ncols = len(v_lines) - 1
    unsure_from = min((seps.index(x) for x in narrow), default=ncols)  # columns from here on may be shifted
    crossed = [{s for s, x in enumerate(seps) if x in wide and run_at(k, x) < narrow_min} for k in ks]
    narrow_at = [{s for s, x in enumerate(seps) if x in wide and narrow_min <= run_at(k, x) < sure_gap} for k in ks]
    occ = [{c for c in range(ncols) if ink[a:b, v_lines[c] + 1 : v_lines[c + 1]].any()} for a, b in sel]

    if two_col:  # two-column prose or a bullet list also leaves one blank band down the lines
        for c in range(2):
            widths, words = [], []
            for a, b in sel:
                prof = ink[a:b, v_lines[c] + 1 : v_lines[c + 1]].any(axis=0)
                on = np.where(prof)[0]
                if len(on) == 0:
                    continue
                prof = prof[on[0] : on[-1] + 1]
                widths.append(len(prof))
                edges = np.diff(np.concatenate([[1], prof.astype(np.int8), [1]]))
                runs = np.where(edges == 1)[0] - np.where(edges == -1)[0]
                words.append(1 + int((runs >= max(3, round(0.25 * lh))).sum()))
            if not widths:
                return None
            # a prose first column: two-column prose. A prose second column is a key / long value table (a sidebar
            # with as many items as body lines would pass too; the text is still proven, only the layout differs)
            if c == 0 and np.median(words) >= 4 and np.mean(np.array(widths) >= 0.8 * max(widths)) >= 0.6:
                return None
            if c == 0 and np.median(widths) < 1.5 * lh:
                return None  # bullets or numbers in front of text

    # wrapped cells: line spacing inside a cell is tighter than the spacing between rows
    spacing = [sel[t + 1][0] - sel[t][1] for t in range(len(sel) - 1)]
    thr = None
    srt = sorted(spacing)
    if len(srt) >= 3:
        t = max(range(1, len(srt)), key=lambda t: srt[t] / max(1, srt[t - 1]))
        if srt[t] / max(1, srt[t - 1]) >= 1.6 and srt[t] - srt[t - 1] >= 3 and len(srt) - t >= 2:
            thr = srt[t]
    groups: List[List[int]] = [[0]]
    for t in range(1, len(sel)):
        used = set().union(*(occ[u] for u in groups[-1]))
        # no spacing evidence (rows set at line pitch): a line shaped like a continuation still joins (in review),
        # except in two columns, where a sidebar beside body text has the same shape
        tight = spacing[t - 1] < thr if thr is not None else ncols >= 3
        if (tight and occ[t] and len(occ[t]) <= max(1, ncols // 2)
                and occ[t] <= used and not crossed[t] and not any(crossed[u] for u in groups[-1])):
            groups[-1].append(t)
        else:
            groups.append([t])
    if len(groups) < (BORDERLESS_TWO_COL_MIN_ROWS if two_col else BORDERLESS_MIN_ROWS):
        return None
    pad = max(3, int(lh * 0.4))
    h_lines = [max(0, sel[groups[0][0]][0] - pad)]
    h_lines += [(sel[groups[r][-1]][1] + sel[groups[r + 1][0]][0]) // 2 for r in range(len(groups) - 1)]
    h_lines.append(min(H - 1, sel[groups[-1][-1]][1] + pad))
    # a real table: text in most cells of each row and of each column (prose with aligned gaps fails this)
    filled = np.array([[ink[h_lines[r] + 1 : h_lines[r + 1], v_lines[c] + 1 : v_lines[c + 1]].any()
                        for c in range(ncols)] for r in range(len(h_lines) - 1)])
    if (filled.mean(axis=1) < BORDERLESS_FILL).any() or (filled.mean(axis=0) < BORDERLESS_FILL).any():
        return None
    # plain ints: cell boxes go to the browser as JSON
    h_lines, v_lines = [int(v) for v in h_lines], [int(v) for v in v_lines]
    # a grey window background is not a header fill
    grid = _build_table_grid(rgb, h_lines, v_lines, check_clipped=False, header_fill=bg >= 244)
    grid.two_col_borderless = two_col
    data_row_at = {row[0].y0: ri for ri, row in enumerate(grid.rows) if row}
    for r, grp in enumerate(groups):
        ri = data_row_at.get(h_lines[r])
        if ri is None:
            continue
        for c in range(unsure_from, ncols):  # empty ones too: an empty cell may stand where a shifted one belongs
            grid.review[(ri, c)] = "narrow_column_gap"
        for x in spaces:  # read as one cell across a word space: it could still be a column with an empty header
            grid.review[(ri, max(c for c in range(ncols) if v_lines[c] < x))] = "narrow_column_gap"
        for t in grp:  # this line is split at a gap narrower than a column gap: maybe a word space
            for sp in narrow_at[t]:
                grid.review[(ri, sp)] = grid.review[(ri, sp + 1)] = "narrow_column_gap"
        # joined wrapped lines: the text is proven, that they belong to one cell (not a row of their own) is not.
        # Lines touching (descenders on ascenders, Excel's wrapped Arial) were one line above; split in the cell
        y0, y1 = h_lines[r] + 1, h_lines[r + 1]
        col_rows = [np.where(ink[y0:y1, v_lines[c] + 1 : v_lines[c + 1]].any(axis=1))[0] for c in range(ncols)]

        def one_row(c):
            # every place a row border could pass between this cell's lines is crossed by a one-line cell of the
            # same row, no taller than one line (Excel's labels sit between a wrapped cell's lines): no two-row layout
            # draws this (Excel clips text at the row border, a browser row grows to its text)
            gaps = [(a, b) for a, b in zip(col_rows[c][:-1], col_rows[c][1:]) if b > a + 1]
            return bool(gaps) and all(any(len(o) and o[-1] - o[0] + 1 == len(o) <= 1.3 * lh and o[0] <= a and o[-1] >= b
                                          for k, o in enumerate(col_rows) if k != c) for a, b in gaps)

        for c in set().union(*(occ[u] for u in grp[1:])) | {c for c, cell in enumerate(grid.rows[ri]) if len(cell.lines) > 1}:
            if not one_row(c):
                grid.review[(ri, c)] = "wrapped_cell_joined"
        cut = set().union(*(crossed[u] for u in grp))
        if not cut:
            continue
        row = grid.rows[ri]
        c0 = 0
        while c0 < ncols:  # join each run of columns the text crosses into its leftmost cell
            c1 = c0
            while c1 in cut:
                c1 += 1
            if c1 > c0:
                cell = row[c0]
                crop = rgb[cell.y0 : cell.y1, cell.x0 : row[c1].x1]
                sl, bgc = split_cell_lines(crop, pad=2)
                row[c0] = replace(cell, x1=row[c1].x1, rgb=crop, bg_rgb=bgc, lines=sl, is_empty=not sl)
                for c in range(c0 + 1, c1 + 1):
                    row[c] = replace(row[c], lines=[], is_empty=True)
                grid.review[(ri, c0)] = "spans_columns"
            c0 = c1 + 1
    return grid


def _detect_bordered_tables(rgb: np.ndarray, gray: np.ndarray, all_h: List[int]) -> List[TableGrid]:
    if len(all_h) < 3:
        dy = np.abs(np.diff(gray.astype(np.float32), axis=0))
        h_idx = np.where((dy > 18.0).mean(axis=1) > 0.55)[0]
        all_h = _cluster_indices(h_idx, max_gap=2)

    if len(all_h) < 2:
        # Tables narrower than half the image (a small table in a window screenshot) have no
        # "full-width" rule: find rules by their longest continuous dark run instead.
        small = _detect_small_tables(rgb, gray)
        if small:
            return small
        raise ValueError(f"Could not detect table horizontal gridlines (found {len(all_h)}).")

    # Partition all_h into separate vertical table groups when a gap between consecutive h_lines
    # has NO vertical borders spanning it (e.g. P02's 2 stacked tables).
    groups: List[List[int]] = [[all_h[0]]]
    for y in all_h[1:]:
        prev_y = groups[-1][-1]
        gap = y - prev_y
        is_table_break = False
        if gap > 55:
            mid = gray[prev_y + 3 : y - 3, :]
            if mid.shape[0] > 10:
                v_span = (mid < 60).mean(axis=0)
                if (v_span > 0.70).sum() < 2:
                    is_table_break = True
        if is_table_break:
            groups.append([y])
        else:
            groups[-1].append(y)

    tables: List[TableGrid] = []
    single_table = len(groups) == 1
    for g_h in groups:
        if len(g_h) < 2:
            continue
        tbl = gray[g_h[0] : g_h[-1] + 1, :]
        v_idx = np.where((tbl < 55).mean(axis=0) > 0.48)[0]
        if len(v_idx) < 2:
            dx = np.abs(np.diff(tbl.astype(np.float32), axis=1))
            v_idx = np.where((dx > 18.0).mean(axis=0) > 0.48)[0]
        v_idx = _continuous_columns(tbl < 55, v_idx)
        v_lines = _cluster_indices(v_idx, max_gap=2)
        if len(v_lines) < 2:
            continue
        tables.append(_build_table_grid(rgb, g_h, v_lines, check_clipped=single_table))

    if not tables:
        excel_tbl = _detect_excel_colored_table(rgb)
        if excel_tbl is not None:
            return [excel_tbl]
        raise ValueError("Could not detect any valid table grid on page.")
    return tables


def _continuous_columns(dark: np.ndarray, cols: np.ndarray, min_run: int = 60) -> np.ndarray:
    """Keep columns whose longest continuous dark run is a real rule. Stacked text strokes (the '[' ']' of
    '[Ax]' repeated on 8 lines) fill >48% of a column too, but break at every line gap (seen on a
    test-spec page whose 10 columns were split into 14)."""
    keep = []
    for x in cols:
        d = np.diff(np.concatenate([[0], dark[:, x].astype(np.int8), [0]]))
        runs = np.where(d == -1)[0] - np.where(d == 1)[0]
        if len(runs) and runs.max() >= min(min_run, dark.shape[0] // 2):
            keep.append(x)
    return np.array(keep, dtype=int)


def _detect_small_tables(rgb: np.ndarray, gray: np.ndarray) -> List[TableGrid]:
    """Bordered tables of any width: a rule is a row whose longest continuous dark run is long
    (text never makes one); stacked rules sharing the same left/right ends form one table."""
    H, W = gray.shape
    dark = gray < 110
    min_len = max(60, int(0.15 * W))
    segs = []  # (y, x0, x1) longest dark run per qualifying row
    for y in np.where(dark.sum(axis=1) >= min_len)[0]:
        d = np.diff(np.concatenate([[0], dark[y].astype(np.int8), [0]]))
        starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
        k = int(np.argmax(ends - starts))
        if ends[k] - starts[k] >= min_len:
            segs.append((int(y), int(starts[k]), int(ends[k]) - 1))
    # merge adjacent rows of one thick rule
    rules: List[Tuple[int, int, int]] = []
    for y, x0, x1 in segs:
        if rules and y - rules[-1][0] <= 2 and abs(x0 - rules[-1][1]) <= 3 and abs(x1 - rules[-1][2]) <= 3:
            continue
        rules.append((y, x0, x1))
    # group rules with the same horizontal extent whose left border joins them vertically
    groups: List[List[Tuple[int, int, int]]] = []
    for r in rules:
        g = groups[-1] if groups else None
        if g and abs(r[1] - g[-1][1]) <= 4 and abs(r[2] - g[-1][2]) <= 4 and dark[g[-1][0] : r[0] + 1, max(0, r[1] - 1) : r[1] + 2].any(axis=1).all():
            g.append(r)
        else:
            groups.append([r])
    tables: List[TableGrid] = []
    for g in groups:
        if len(g) < 2:
            continue
        y0, y1 = g[0][0], g[-1][0]
        x0, x1 = min(r[1] for r in g), max(r[2] for r in g)
        sub = dark[y0 : y1 + 1, x0 : x1 + 1]
        v_lines = [x0 + v for v in _cluster_indices(np.where(sub.mean(axis=0) > 0.9)[0], max_gap=2)]
        if len(v_lines) < 2:
            continue
        try:
            t = _build_table_grid(rgb, [r[0] for r in g], v_lines, check_clipped=False)
        except ValueError:
            continue
        # a lone box (1x1) or empty frame is a figure border, not a table (seen on a scanned report)
        if t.num_data_rows >= 1 and t.num_data_rows * t.num_cols >= 2:
            tables.append(t)
    return tables


def detect_table(rgb: np.ndarray) -> TableGrid:
    """Detect the primary (largest) table on a page."""
    tables = detect_tables(rgb)
    return max(tables, key=lambda t: t.num_data_rows * t.num_cols)
