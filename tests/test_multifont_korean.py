"""Automated Zero-Shot Multi-Font & Korean (Hangul) Table Benchmark (NO human font config!)."""

from __future__ import annotations

import os
import sys
import time
from typing import List, Tuple

import numpy as np
import win32gui
import win32ui
from PIL import Image

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from fine_ocr.font_detector import build_auto_decoder_for_grid
from fine_ocr.grid_detector import detect_tables


def render_synthetic_table_png(
    rows: List[List[str]],
    font_face: str,
    font_height: int = -18,
    weight: int = 400,
    col_widths: List[int] | None = None,
    row_bg_colors: List[Tuple[int, int, int]] | None = None,
    bold_cols: set[int] | None = None,
) -> np.ndarray:
    """Render a realistic Windows ClearType table screenshot (just like Word/Excel/PPT capture)."""
    num_rows = len(rows)
    num_cols = len(rows[0])
    if col_widths is None:
        col_widths = [240] * num_cols
    row_h = max(34, abs(font_height) + 16)
    margin = 16
    W = sum(col_widths) + 2 * margin + 2
    H = (num_rows + 1) * row_h + 2 * margin + 2  # +1 header row

    hdc_screen = win32gui.GetDC(0)
    hdc = win32ui.CreateDCFromHandle(hdc_screen)
    memdc = hdc.CreateCompatibleDC()
    bmp = win32ui.CreateBitmap()
    bmp.CreateCompatibleBitmap(hdc, W, H)
    memdc.SelectObject(bmp)
    memdc.FillSolidRect((0, 0, W, H), 0xFFFFFF)

    def make_font(w: int):
        lf = win32gui.LOGFONT()
        lf.lfHeight = font_height
        lf.lfWeight = w
        lf.lfQuality = 6
        lf.lfFaceName = font_face
        return win32gui.CreateFontIndirect(lf)

    hf_reg = make_font(weight)
    hf_bold = make_font(700)
    hdc_raw = memdc.GetSafeHdc()

    # Draw header row (light gray RGB(229,229,229))
    y_top = margin
    x_left = margin
    memdc.FillSolidRect((x_left, y_top, x_left + sum(col_widths), y_top + row_h), 0xE5E5E5)
    old = win32gui.SelectObject(hdc_raw, hf_bold)
    memdc.SetTextColor(0x000000)
    memdc.SetBkMode(1)  # TRANSPARENT
    cx = x_left
    for c in range(num_cols):
        memdc.TextOut(cx + 10, y_top + 8, f"Col {c+1}")
        cx += col_widths[c]

    # Draw data rows
    for r_idx, row in enumerate(rows):
        ry0 = y_top + (r_idx + 1) * row_h
        bg = row_bg_colors[r_idx] if row_bg_colors else (255, 255, 255)
        bgr = (bg[2] << 16) | (bg[1] << 8) | bg[0]
        memdc.FillSolidRect((x_left, ry0, x_left + sum(col_widths), ry0 + row_h), bgr)
        cx = x_left
        for c_idx, txt in enumerate(row):
            use_f = hf_bold if (bold_cols and c_idx in bold_cols) else hf_reg
            win32gui.SelectObject(hdc_raw, use_f)
            memdc.TextOut(cx + 10, ry0 + 8, txt)
            cx += col_widths[c_idx]

    # Draw pure black 1px table borders
    x_end = x_left + sum(col_widths)
    y_end = y_top + (num_rows + 1) * row_h
    for r in range(num_rows + 2):
        yy = y_top + r * row_h
        memdc.FillSolidRect((x_left, yy, x_end + 1, yy + 1), 0x000000)
    cx = x_left
    for c in range(num_cols + 1):
        memdc.FillSolidRect((cx, y_top, cx + 1, y_end + 1), 0x000000)
        if c < num_cols:
            cx += col_widths[c]

    bits = bmp.GetBitmapBits(True)
    arr = np.frombuffer(bits, dtype=np.uint8).reshape(H, W, 4)[:, :, [2, 1, 0]].copy()

    win32gui.SelectObject(hdc_raw, old)
    win32gui.DeleteObject(hf_reg)
    win32gui.DeleteObject(hf_bold)
    memdc.DeleteDC()
    win32gui.DeleteObject(bmp.GetHandle())
    win32gui.ReleaseDC(0, hdc_screen)
    return arr


def run_benchmark() -> None:
    test_cases = [
        (
            "Korean + English + Symbols (Malgun Gothic -18)",
            "Malgun Gothic",
            -18,
            400,
            [240, 260, 140, 140],
            None,
            None,
            [
                ["절연 저항 시험", "V_ISO = 5.0kV (1초)", "-0.5 ~ 0.5", "합격"],
                ["누설 전류 측정", "Pin = 0.2V, 온도 +25", "12.34 uA", "정상"],
                ["데드타임 불일치", "tDT1_20K - tDT2_20K", "-27.2 ns", "기준 내"],
                ["최종 트리밍 코드", "TrimCodeFinal_REFl1", "±2.5%", "완료"],
            ],
        ),
        (
            "Korean Gulim -16 (Traditional Office Doc)",
            "Gulim",
            -16,
            400,
            [220, 240, 140, 120],
            None,
            None,
            [
                ["입력 전압 범위", "VDD = 5.0V ±10%", "4.5 ~ 5.5", "V"],
                ["출력 상승 시간", "CLOAD = 1.8 nF", "12.5", "ns"],
                ["소비 전류 규격", "무부하 조건 대기전류", "150.0", "uA"],
            ],
        ),
        (
            "Calibri -17 + Gray Shaded & Colored Cells",
            "Calibri",
            -17,
            400,
            [180, 220, 140, 120],
            [(255, 255, 255), (128, 128, 128), (255, 255, 180)],
            None,
            [
                ["Pre_OPEN1_INB", "Pin=-100uA", "-0.70", "Pass"],
                ["Delta_LEAK3", "Pre_IDDQ - Post_IDDQ", "-400", "nA"],
                ["Trim_Vref", "Target = 1.244V", "0.006", "LSB"],
            ],
        ),
        (
            "Segoe UI -18 Mixed Bold + Regular Columns",
            "Segoe UI",
            -18,
            400,
            [220, 200, 140],
            None,
            {0},  # Col 0 is Bold, Col 1 & 2 are Regular!
            [
                ["NCP51561ABDWR2G", "See MBOI", "UL1577, CQC"],
                ["NCV51561DADWR2G", "751G-03", "Pass 100%"],
            ],
        ),
    ]

    all_passed = True
    for name, face, fh, wt, cws, bgs, bcols, gt_rows in test_cases:
        img = render_synthetic_table_png(gt_rows, face, fh, wt, cws, bgs, bcols)
        t0 = time.perf_counter()
        tables = detect_tables(img)
        assert len(tables) == 1
        grid = tables[0]
        # ZERO-SHOT: pass primary_bank=None so font, size, weight, and Korean are ALL discovered automatically!
        decoder, prof = build_auto_decoder_for_grid(grid, primary_bank=None)
        pred_rows, details = decoder.decode_table(grid)
        ms = (time.perf_counter() - t0) * 1000.0

        total = 0
        exact = 0
        mismatches = []
        for ri, (pr, gr, dr) in enumerate(zip(pred_rows, gt_rows, details)):
            for ci, (pt, gt, det) in enumerate(zip(pr, gr, dr)):
                total += 1
                if pt.strip() == gt.strip():
                    exact += 1
                else:
                    mismatches.append((ri + 1, ci + 1, gt, pt, det.worst_char_ncc, det.verified))

        status = "PASS" if exact == total else "FAIL"
        if exact != total:
            all_passed = False
        print(
            f"[{status}] {name}\n"
            f"       Auto-Detected: {prof.font_face} w={prof.weight} h={prof.font_height} "
            f"hangul={prof.has_hangul} (tier={prof.tier_used}, ncc={prof.score_ncc:.3f})\n"
            f"       Accuracy: {exact}/{total} ({100.0*exact/total:.2f}%), time={ms:.1f} ms"
        )
        for m in mismatches:
            print(f"       MISMATCH R{m[0]} C{m[1]} (ncc={m[4]:.3f}, ver={m[5]}): GT={m[2]!r} != PRED={m[3]!r}")

    if not all_passed:
        sys.exit(1)
    print("\nALL MULTI-FONT & KOREAN ZERO-SHOT TESTS PASSED 100%!")


if __name__ == "__main__":
    run_benchmark()
