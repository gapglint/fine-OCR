"""Zero-Trust Audit Report Generator: visual HTML diff heatmaps & JSON queue for any cell failing strict gates."""

from __future__ import annotations

import base64
import html
import io
import json
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image


@dataclass
class AuditItem:
    page: int
    table_idx: int
    row: int  # 1-based
    col: int  # 1-based
    decoded_text: str
    font_profile: str
    worst_char_ncc: float
    worst_char_mae: float
    max_unexplained_ink: float
    reasons: List[str]
    orig_cell_rgb: Optional[np.ndarray] = None  # uint8 (H, W, 3)
    obs_canvas_rgb: Optional[np.ndarray] = None  # float32 [0,1] (H, W, 3)
    recon_canvas_rgb: Optional[np.ndarray] = None  # float32 [0,1] (H, W, 3)


def _array_to_b64_png(arr_u8: np.ndarray, scale: int = 2) -> str:
    img = Image.fromarray(arr_u8)
    if scale > 1:
        img = img.resize((img.width * scale, img.height * scale), Image.NEAREST)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _make_diff_heatmap(obs_rgb: np.ndarray, recon_rgb: np.ndarray) -> np.ndarray:
    """
    Create a visual residual heatmap:
      - White: exact match
      - Red: unexplained observed ink (something in image was missed!)
      - Blue: excess reconstructed ink (template placed ink where image was white!)
    """
    h, w, _ = obs_rgb.shape
    diff = obs_rgb.mean(axis=2) - recon_rgb.mean(axis=2)  # positive = missed ink, negative = extra ink
    vis = np.full((h, w, 3), 255, dtype=np.uint8)
    pos = np.clip(diff, 0.0, 1.0)
    neg = np.clip(-diff, 0.0, 1.0)
    # Red channel stays 255 on missed ink, G/B drop to 0
    vis[:, :, 1] = np.clip(255.0 * (1.0 - pos * 1.4 - neg * 0.7), 0, 255).astype(np.uint8)
    vis[:, :, 2] = np.clip(255.0 * (1.0 - pos * 1.4), 0, 255).astype(np.uint8)
    vis[:, :, 0] = np.clip(255.0 * (1.0 - neg * 1.4), 0, 255).astype(np.uint8)
    return vis


def write_audit_report(
    items: List[AuditItem],
    total_nonempty_cells: int,
    out_dir: str,
    prefix: str = "audit",
) -> Dict[str, str]:
    """Write self-contained audit_report.html (with embedded 2x zoomed PNGs) and audit_queue.json."""
    os.makedirs(out_dir, exist_ok=True)
    json_path = os.path.join(out_dir, f"{prefix}_queue.json")
    html_path = os.path.join(out_dir, f"{prefix}_report.html")

    json_rows: List[Dict[str, Any]] = []
    for it in items:
        json_rows.append(
            {
                "page": it.page,
                "table_idx": it.table_idx,
                "row": it.row,
                "col": it.col,
                "decoded_text": it.decoded_text,
                "font_profile": it.font_profile,
                "worst_char_ncc": round(it.worst_char_ncc, 4),
                "worst_char_mae": round(it.worst_char_mae, 4),
                "max_unexplained_ink": round(it.max_unexplained_ink, 3),
                "reasons": it.reasons,
            }
        )
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "total_nonempty_cells": total_nonempty_cells,
                "verified_exact_cells": total_nonempty_cells - len(items),
                "audit_queue_count": len(items),
                "items": json_rows,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    verified_cnt = total_nonempty_cells - len(items)
    verified_pct = 100.0 * verified_cnt / max(1, total_nonempty_cells)

    rows_html: List[str] = []
    for idx, it in enumerate(items, 1):
        orig_img = ""
        if it.orig_cell_rgb is not None:
            b64 = _array_to_b64_png(it.orig_cell_rgb, scale=2)
            orig_img = f'<img src="data:image/png;base64,{b64}" alt="orig">'

        diff_html = ""
        if it.obs_canvas_rgb is not None and it.recon_canvas_rgb is not None:
            obs_u8 = np.clip((1.0 - it.obs_canvas_rgb) * 255.0, 0, 255).astype(np.uint8)
            rec_u8 = np.clip((1.0 - it.recon_canvas_rgb) * 255.0, 0, 255).astype(np.uint8)
            dif_u8 = _make_diff_heatmap(it.obs_canvas_rgb, it.recon_canvas_rgb)
            diff_html = (
                f'<div><small>Observed:</small><br><img src="data:image/png;base64,{_array_to_b64_png(obs_u8, 2)}"></div>'
                f'<div><small>Reconstructed:</small><br><img src="data:image/png;base64,{_array_to_b64_png(rec_u8, 2)}"></div>'
                f'<div><small>Diff (Red=Missed, Blue=Extra):</small><br><img src="data:image/png;base64,{_array_to_b64_png(dif_u8, 2)}"></div>'
            )

        reasons_str = "<br>".join(html.escape(r) for r in it.reasons)
        text_esc = html.escape(it.decoded_text).replace("\n", "<br>")
        rows_html.append(
            f"<tr>"
            f"<td>{idx}</td>"
            f"<td><b>P{it.page:02d}</b> T{it.table_idx+1}<br>R{it.row:02d} C{it.col:02d}</td>"
            f"<td><code>{text_esc}</code><br><small>{html.escape(it.font_profile)}</small></td>"
            f"<td>NCC: {it.worst_char_ncc:.3f}<br>MAE: {it.worst_char_mae:.3f}<br>Unexp: {it.max_unexplained_ink:.2f}<br><span class='reason'>{reasons_str}</span></td>"
            f"<td>{orig_img}</td>"
            f"<td>{diff_html}</td>"
            f"</tr>"
        )

    doc_html = f"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="utf-8">
<title>fine_ocr Zero-Trust Audit Report</title>
<style>
  body {{ font-family: 'Segoe UI', 'Malgun Gothic', sans-serif; margin: 24px; background: #fafafa; color: #222; }}
  .summary {{ background: #fff; border: 1px solid #ddd; padding: 16px; border-radius: 8px; margin-bottom: 20px; }}
  .ok {{ color: #0a7f2e; font-weight: bold; }}
  .warn {{ color: #c0392b; font-weight: bold; }}
  table {{ border-collapse: collapse; width: 100%; background: #fff; }}
  th, td {{ border: 1px solid #ddd; padding: 8px 10px; vertical-align: top; text-align: left; }}
  th {{ background: #f0f2f5; }}
  code {{ background: #f4f4f4; padding: 2px 5px; border-radius: 4px; font-size: 13px; }}
  .reason {{ color: #b71c1c; font-size: 12px; }}
  img {{ image-rendering: pixelated; border: 1px solid #ccc; margin: 2px 0; max-width: 520px; }}
</style>
</head>
<body>
<h1>fine_ocr Zero-Trust Audit Report</h1>
<div class="summary">
  <p>Total Non-Empty Cells: <b>{total_nonempty_cells}</b> |
     <span class="ok">VERIFIED_EXACT: {verified_cnt} ({verified_pct:.2f}%)</span> |
     <span class="warn">AUDIT_QUEUE: {len(items)}</span></p>
</div>
{"<p class='ok'>ALL CELLS PASSED STRICT PER-GLYPH ZERO-TRUST VERIFICATION (0 AUDIT ITEMS)!</p>" if not items else ""}
<table>
  <thead>
    <tr><th>#</th><th>Location</th><th>Decoded Text &amp; Font</th><th>Zero-Trust Metrics</th><th>Original Cell (2x)</th><th>RGB Reconstruction &amp; Diff</th></tr>
  </thead>
  <tbody>
    {"".join(rows_html)}
  </tbody>
</table>
</body>
</html>
"""
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(doc_html)
    return {"html": html_path, "json": json_path}
