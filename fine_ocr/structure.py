"""Recover a bordered table's real layout: multi-level header rows and merged cells (row/column spans).

A cell edge is a border only if a rule is drawn along it; where none is drawn, the cells on both sides
are one merged cell. Merged regions are read again as a whole, so a spanning header such as
'Test Conditions +' is not sliced into pieces by the column lines."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

from .grid_detector import TableGrid, _cluster_indices, split_cell_lines

RULE_GRAY = 160  # rules are dark on any cell background used in these tables
EDGE_COVER = 0.8  # share of an edge that must be drawn for it to count as a border


@dataclass
class Region:
    r0: int
    c0: int
    r1: int  # exclusive
    c1: int  # exclusive
    y0: int
    x0: int
    y1: int
    x1: int
    is_header: bool


def table_regions(rgb: np.ndarray, grid: TableGrid) -> Tuple[List[int], List[int], List[Region]]:
    """Fine grid (row and column rule positions) and the merged regions covering it."""
    gray = rgb.mean(axis=2)
    xs = list(grid.v_lines)
    ys = list(grid.h_lines)
    # rule colour follows the table's own outer border (black ruled tables vs light Excel gridlines)
    border = gray[ys[0] : ys[-1], max(0, xs[0] - 1) : xs[0] + 2].min(axis=1)
    rule = gray < min(220.0, float(np.median(border)) + 50.0) if border.size else gray < RULE_GRAY
    header_bottom = ys[grid.header_row_count] if grid.header_row_count else ys[0]
    # partial rules inside the header band (under 'Test Conditions +', under '+25' / '+25 PAT', ...)
    extra = []
    for y in range(ys[0] + 3, header_bottom - 2):
        for c in range(len(xs) - 1):
            seg = rule[y, xs[c] + 2 : xs[c + 1] - 2]
            if seg.size and seg.mean() > 0.9:
                extra.append(y)
                break
    ys = sorted(set(ys) | set(_cluster_indices(np.array(extra, dtype=int), max_gap=2)))
    nr, nc = len(ys) - 1, len(xs) - 1

    parent = list(range(nr * nc))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a, b):
        parent[find(a)] = find(b)

    for r in range(nr):
        for c in range(nc):
            if c + 1 < nc:  # vertical edge on the right
                x = xs[c + 1]
                seg = rule[ys[r] + 2 : ys[r + 1] - 1, max(0, x - 1) : x + 2].any(axis=1)
                if seg.size and seg.mean() < EDGE_COVER:
                    union(r * nc + c, r * nc + c + 1)
            if r + 1 < nr:  # horizontal edge below
                y = ys[r + 1]
                seg = rule[max(0, y - 1) : y + 2, xs[c] + 2 : xs[c + 1] - 1].any(axis=0)
                if seg.size and seg.mean() < EDGE_COVER:
                    union(r * nc + c, (r + 1) * nc + c)

    groups = {}
    for r in range(nr):
        for c in range(nc):
            groups.setdefault(find(r * nc + c), []).append((r, c))
    # most borders "missing" means the rules were not found, not that the table is one big cell
    if len(groups) < 0.5 * nr * nc:
        groups = {r * nc + c: [(r, c)] for r in range(nr) for c in range(nc)}
    regions = []
    for cells in groups.values():
        r0 = min(r for r, _ in cells); r1 = max(r for r, _ in cells) + 1
        c0 = min(c for _, c in cells); c1 = max(c for _, c in cells) + 1
        regions.append(Region(r0, c0, r1, c1, ys[r0], xs[c0], ys[r1], xs[c1], ys[r0] < header_bottom))
    regions.sort(key=lambda g: (g.r0, g.c0))
    return ys, xs, regions


def region_lines(rgb: np.ndarray, g: Region):
    return split_cell_lines(rgb[g.y0 : g.y1, g.x0 : g.x1], pad=2)[0]
