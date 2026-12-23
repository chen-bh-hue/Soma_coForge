"""Write a self-contained HTML dashboard for training progress (double-click to open in browser)."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List


def _svg_series(values: List[float], width: int, height: int, stroke: str, pad: int = 8) -> str:
    if not values:
        return ""
    lo, hi = min(values), max(values)
    if hi - lo < 1e-12:
        lo, hi = lo - 0.05, hi + 0.05
    w, h = width - 2 * pad, height - 2 * pad
    pts: List[str] = []
    n = len(values)
    for i, v in enumerate(values):
        x = pad + (i / max(1, n - 1)) * w
        y = pad + (1.0 - (v - lo) / (hi - lo)) * h
        pts.append(f"{x:.1f},{y:.1f}")
    d = "M " + " L ".join(pts)
    return f'<path fill="none" stroke="{stroke}" stroke-width="2" d="{d}"/>'


def write_training_progress_html(
    out_path: Path,
    history: Dict[str, List[float]],
    meta: Dict[str, Any],
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = len(history.get("train_loss", []))
    epochs = list(range(1, n + 1))
    rows_html = ""
    lr_list = history.get("lr", [0.0] * n)
    for i in range(n):
        lr = lr_list[i] if i < len(lr_list) else 0.0
        rows_html += (
            f"<tr><td>{epochs[i]}</td>"
            f"<td>{history['train_loss'][i]:.4f}</td><td>{history['val_loss'][i]:.4f}</td>"
            f"<td>{history['train_dice'][i]:.4f}</td><td>{history['val_dice'][i]:.4f}</td>"
            f"<td>{history['train_iou'][i]:.4f}</td><td>{history['val_iou'][i]:.4f}</td>"
            f"<td>{lr:.2e}</td></tr>"
        )

    w, h = 640, 180
    svg_loss = (
        f'<svg class="chart" viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg">'
        f"{_svg_series(history.get('train_loss', []), w, h, '#3b82f6')}"
        f"{_svg_series(history.get('val_loss', []), w, h, '#f97316')}"
        f"</svg>"
        '<div class="legend"><span class="b"></span> train_loss <span class="o"></span> val_loss</div>'
    )
    svg_dice = (
        f'<svg class="chart" viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg">'
        f"{_svg_series(history.get('train_dice', []), w, h, '#22c55e')}"
        f"{_svg_series(history.get('val_dice', []), w, h, '#a855f7')}"
        f"</svg>"
        '<div class="legend"><span class="g"></span> train_dice <span class="p"></span> val_dice</div>'
    )

    payload = {"history": history, "meta": meta}
    json_blob = json.dumps(payload, ensure_ascii=False)

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>岩石分割 · 训练进度</title>
  <style>
    body {{ font-family: "Segoe UI", "Microsoft YaHei", sans-serif; margin: 0; padding: 24px;
      background: #0f172a; color: #e2e8f0; }}
    h1 {{ font-size: 1.35rem; margin: 0 0 8px 0; }}
    .sub {{ color: #94a3b8; font-size: 0.9rem; margin-bottom: 20px; }}
    .cards {{ display: flex; flex-wrap: wrap; gap: 12px; margin-bottom: 20px; }}
    .card {{ background: #1e293b; border-radius: 10px; padding: 14px 18px; min-width: 140px; }}
    .card b {{ display: block; color: #94a3b8; font-size: 0.75rem; font-weight: 600; }}
    .card span {{ font-size: 1.25rem; }}
    table {{ border-collapse: collapse; width: 100%; font-size: 0.85rem; background: #1e293b;
      border-radius: 10px; overflow: hidden; }}
    th, td {{ padding: 8px 10px; text-align: right; border-bottom: 1px solid #334155; }}
    th {{ background: #334155; color: #cbd5e1; text-align: right; }}
    td:first-child, th:first-child {{ text-align: center; }}
    tr:last-child td {{ border-bottom: none; }}
    .chart {{ width: 100%; max-width: 640px; height: auto; display: block; }}
    .legend {{ font-size: 0.8rem; color: #94a3b8; margin: 6px 0 16px; }}
    .legend span {{ display: inline-block; width: 12px; height: 12px; border-radius: 2px; margin: 0 6px 0 12px; vertical-align: middle; }}
    .legend .b {{ background: #3b82f6; margin-left: 0; }}
    .legend .o {{ background: #f97316; }}
    .legend .g {{ background: #22c55e; margin-left: 0; }}
    .legend .p {{ background: #a855f7; }}
    .hint {{ margin-top: 24px; padding: 12px; background: #1e3a5f; border-radius: 8px; color: #93c5fd; font-size: 0.85rem; }}
    h2 {{ font-size: 1rem; color: #94a3b8; margin: 24px 0 8px; }}
  </style>
</head>
<body>
  <h1>岩石分割 · 训练进度</h1>
  <p class="sub">更新于 {meta.get("updated", "")} · 刷新本页即可看到最新（训练每轮结束会重写此文件）</p>
  <div class="cards">
    <div class="card"><b>已完成 epoch</b><span>{meta.get("epoch_done", 0)} / {meta.get("epochs_total", "?")}</span></div>
    <div class="card"><b>最佳 val_loss</b><span>{meta.get("best_val_loss", "—")}</span></div>
    <div class="card"><b>连续未提升</b><span>{meta.get("no_improve", 0)} / {meta.get("patience", "?")}</span></div>
    <div class="card"><b>模型</b><span style="font-size:0.95rem">{meta.get("arch", "")}</span></div>
  </div>
  <h2>Loss 曲线</h2>
  {svg_loss}
  <h2>Dice 曲线</h2>
  {svg_dice}
  <h2>按轮指标</h2>
  <table>
    <thead><tr>
      <th>epoch</th><th>train_loss</th><th>val_loss</th><th>train_dice</th><th>val_dice</th>
      <th>train_iou</th><th>val_iou</th><th>lr</th>
    </tr></thead>
    <tbody>{rows_html or '<tr><td colspan="8">尚无数据</td></tr>'}</tbody>
  </table>
  <div class="hint">
    <strong>找不到本页时：</strong><br/>
    1）在 Cursor 按 <strong>Ctrl+P</strong>，输入 <code>OPEN_TRAINING</code>，打开 <strong>OPEN_TRAINING_PROGRESS.html</strong>；<br/>
    2）或在资源管理器中打开项目文件夹 <code>d:\\rock_cnn_seg</code>，双击 <strong>OPEN_IN_BROWSER.bat</strong> 用浏览器打开看板；<br/>
    3）中文文件名：<strong>查看训练进度.html</strong>（与上面内容相同）。<br/>
    权重目录：<code style="color:#fcd34d">{meta.get("checkpoint_dir", "")}</code>
  </div>
  <script type="application/json" id="raw">{json_blob}</script>
</body>
</html>"""
    out_path.write_text(html, encoding="utf-8")


def sync_root_progress_file(repo_root: Path, checkpoint_dir: Path, history: Dict[str, List[float]], meta: Dict[str, Any]) -> None:
    """Write dashboard to repo root (Chinese + ASCII names) and under checkpoint_dir."""
    meta = {**meta, "checkpoint_dir": str(checkpoint_dir.resolve())}
    write_training_progress_html(repo_root / "查看训练进度.html", history, meta)
    # ASCII name: easy to find with Ctrl+P → type OPEN_TRAINING
    write_training_progress_html(repo_root / "OPEN_TRAINING_PROGRESS.html", history, meta)
    write_training_progress_html(checkpoint_dir / "training_progress.html", history, meta)
