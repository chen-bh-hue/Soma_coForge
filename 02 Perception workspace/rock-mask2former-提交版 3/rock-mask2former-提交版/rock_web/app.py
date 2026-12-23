"""
岩石 Mask2Former 可视化：上传图片 → 与本地
与 `rock_predict_main.run_routed_predict` 共用分块/整图路由及参数逻辑。

默认 checkpoint：在项目根下查找 out_mask2former_new / out_mask2former（与脚本内逻辑一致）。

启动（建议在项目根目录下）:
  cd second
  python -m uvicorn rock_web.app:app --host 127.0.0.1 --port 8765
  # 或: bash rock_web/run_lan_server.sh
  # Windows: rock_web\run_server.bat

可选环境变量（与 predict 子命令默认值对齐，前缀 ROCK_）:
  ROCK_CHECKPOINT=…
  ROCK_DEVICE=cuda|mps|cpu          （默认 cuda，按 resolve_predict_device 解析）
  ROCK_IMAGE_HEIGHT=512            ROCK_IMAGE_WIDTH=512
  ROCK_THRESHOLD=0.58
  ROCK_EDGE_THICKNESS=0
  ROCK_MASK_CLOSE_PX=0
  ROCK_CONTOUR_SMOOTH_SIGMA=0
  ROCK_OVERLAY_ALPHA=0.55
  ROCK_RECALL_IOU_THRESHOLD=0.5
  ROCK_NO_SLOPE_HATCH=0            （1/true 关闭斜线填充）
  ROCK_NO_COUNT_LABEL=0            （1/true 关闭角标）
  ROCK_NO_AUTO_GT_MASK=0          （1/true 则不上传 GT 时也不自动找 masks/）
  ROCK_WEB_BASE_PATH=/rock1.0     （网站路径前缀；设为 / 则仍用 http://IP:8765/）
  ROCK_PIXEL_PITCH_MM=1.0         （面积统计：假定正方形像素边长，毫米；≤0 关闭）
  ROCK_NO_AREA_HISTOGRAM=0        （1/true 不生成直方图 PNG 字节，仍可有均值/中位数）
  ROCK_TILE_SIZE=1024             （标准分块边长）
  ROCK_TILE_MIN_SIDE=768          （长边≥此值且≤tile_size 时也分块）
  ROCK_DROP_NESTED_INSIDE_RATIO=0.9（分块内含过滤阈值）
  ROCK_STRIDE=768                   （分块步长；Web 默认 768 比 512 块数更少、更快）
  ROCK_MERGE_IOU=0.2                （分块 IoU 合并阈值）
  ROCK_WEB_PREVIEW_MAX=1536         （Web JSON 预览图最长边；0=不压缩，交互查看器同步缩小）
  ROCK_SPLIT_DISJOINT=1             （1/true 连通域拆分异常圈选）
  ROCK_FORCE_TILED=1                （1/true 强制分块；Web 表单默认勾选）
  ROCK_FORCE_WHOLE=0                （1/true 强制整图）
  ROCK_SEMANTIC_WEIGHTS=…         （语义过滤：CNN 权重路径，默认 语义识别/best.pth）
  ROCK_FILTER_DROP_RATIO=0.2      （语义过滤默认丢弃阈值，仅作文档；表单可覆盖）
"""

from __future__ import annotations

import base64
import io
import json
import logging
import os
import shutil
import sys
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import APIRouter, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.encoders import jsonable_encoder
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response
from PIL import Image, ImageOps

_SECOND = Path(__file__).resolve().parent.parent
if str(_SECOND) not in sys.path:
    sys.path.insert(0, str(_SECOND))

from rock_mask2former import resolve_predict_device  # noqa: E402
from filter_instances_by_semantic import (  # noqa: E402
    _default_semantic_weights,
    _json_safe_meta,
)
from rock_predict_main import (  # noqa: E402
    predict_run_config_from_web_state,
    run_routed_predict,
    run_semantic_filter_for_web,
)

logger = logging.getLogger("rock_web")

_state: dict = {}


def web_base_path() -> str:
    """
    URL 路径前缀，默认 /rock1.0 → 访问 http://IP:8765/rock1.0/
    环境变量 ROCK_WEB_BASE_PATH：设为 / 表示仍挂在站点根路径。
    """
    raw = os.environ.get("ROCK_WEB_BASE_PATH", "/rock1.0")
    if raw is None:
        raw = "/rock1.0"
    s = str(raw).strip()
    if s in ("", "/"):
        return ""
    if not s.startswith("/"):
        s = "/" + s
    s = s.rstrip("/")
    if ".." in s or "\n" in s or "\r" in s:
        return "/rock1.0"
    return s


def default_checkpoint_under_second(root: Path | None = None) -> Path | None:
    from rock_predict_main import default_checkpoint as _main_default_ckpt

    return _main_default_ckpt(root or _SECOND)


def _resolve_checkpoint_path(ckpt_raw: str) -> Path:
    p = Path(ckpt_raw).expanduser()
    if not p.is_absolute():
        p = (_SECOND / p).resolve()
    else:
        p = p.resolve()
    return p


def _env_truthy(raw: str | None) -> bool:
    if raw is None:
        return False
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _parse_force_route_forms(force_tiled: str, force_whole: str) -> tuple[bool, bool]:
    ft = _env_truthy(force_tiled)
    fw = _env_truthy(force_whole)
    if ft and fw:
        raise HTTPException(400, "强制分块与强制整图不能同时勾选")
    return ft, fw


def _web_preview_max_side() -> int:
    return max(0, int(_state.get("web_preview_max", 1536)))


_PX_METRIC_KEYS_LINEAR = (
    "major_axis_x1_px",
    "major_axis_y1_px",
    "major_axis_x2_px",
    "major_axis_y2_px",
    "major_axis_px",
    "minor_axis_px",
)


def _scale_shape_metrics_for_preview(rows: list, scale: float) -> list:
    if not rows or scale >= 0.9999:
        return rows
    out: list = []
    for row in rows:
        r = dict(row)
        for k in _PX_METRIC_KEYS_LINEAR:
            if r.get(k) is not None:
                r[k] = float(r[k]) * scale
        if r.get("area_px") is not None:
            r["area_px"] = int(round(float(r["area_px"]) * scale * scale))
        out.append(r)
    return out


def _downscale_bytes_for_web(
    raw: bytes,
    *,
    max_side: int,
    is_label: bool = False,
    jpeg_quality: int = 82,
) -> tuple[bytes, float, str]:
    """缩小 Web 预览图。标签图用 NEAREST 保留实例 ID；叠图用 PNG 保证浏览器解码一致。"""
    if max_side <= 0:
        return raw, 1.0, "png"
    im = Image.open(io.BytesIO(raw))
    w, h = im.size
    scale = min(1.0, max_side / max(w, h))
    if scale >= 0.9999:
        return raw, 1.0, "png"
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    resample = Image.Resampling.NEAREST if is_label else Image.Resampling.LANCZOS
    im = im.resize((nw, nh), resample)
    buf = io.BytesIO()
    if is_label:
        im.save(buf, format="PNG", optimize=True)
    else:
        im.convert("RGB").save(buf, format="PNG", optimize=True)
    return buf.getvalue(), nw / w, "png"


def _b64_preview_field(
    raw_b64: str | None,
    *,
    max_side: int,
    is_label: bool = False,
) -> tuple[str | None, float, str]:
    if not raw_b64:
        return None, 1.0, "png"
    out_bytes, scale, mime = _downscale_bytes_for_web(
        base64.b64decode(raw_b64),
        max_side=max_side,
        is_label=is_label,
    )
    return base64.b64encode(out_bytes).decode("ascii"), scale, mime


def guess_b64_image_mime(b64: str) -> str:
    """根据 base64 前缀判断 PNG / JPEG，避免 Web 端 data URL mime 与真实格式不一致。"""
    if not b64:
        return "png"
    try:
        head = base64.b64decode(b64[:24])
    except Exception:
        return "png"
    if len(head) >= 2 and head[0] == 0x89 and head[1] == 0x50:
        return "png"
    if len(head) >= 2 and head[0] == 0xFF and head[1] == 0xD8:
        return "jpeg"
    return "png"


def _apply_web_preview_payload(payload: dict) -> dict:
    max_side = _web_preview_max_side()
    label_keys = {"instance_label_png_b64"}
    preview_scale = 1.0
    preview_mime: dict[str, str] = {}
    if max_side <= 0:
        payload["preview_scale"] = 1.0
        for key in list(payload.keys()):
            if not key.endswith("_b64"):
                continue
            val = payload.get(key)
            if not val:
                continue
            preview_mime[key] = "png" if key in label_keys else guess_b64_image_mime(val)
        payload["preview_mime"] = preview_mime
        return payload

    for key in list(payload.keys()):
        if not key.endswith("_b64"):
            continue
        val = payload.get(key)
        if not val:
            continue
        new_b64, scale, mime = _b64_preview_field(
            val,
            max_side=max_side,
            is_label=(key in label_keys),
        )
        payload[key] = new_b64
        preview_mime[key] = mime
        if key in ("slope_png_b64", "filtered_slope_png_b64", "instance_label_png_b64"):
            preview_scale = scale

    payload["preview_scale"] = preview_scale
    payload["preview_mime"] = preview_mime

    stats = payload.get("stats")
    if isinstance(stats, dict):
        rows = stats.get("instance_shape_metrics")
        if isinstance(rows, list):
            stats["instance_shape_metrics"] = _scale_shape_metrics_for_preview(rows, preview_scale)

    rep = payload.get("filter_report")
    if isinstance(rep, dict):
        far = rep.get("filtered_rock_area_mm2")
        if isinstance(far, dict):
            rows = far.get("instance_shape_metrics")
            if isinstance(rows, list):
                far["instance_shape_metrics"] = _scale_shape_metrics_for_preview(rows, preview_scale)
        rows2 = rep.get("filtered_instance_shape_metrics")
        if isinstance(rows2, list):
            rep["filtered_instance_shape_metrics"] = _scale_shape_metrics_for_preview(
                rows2,
                preview_scale,
            )

    return payload


def _slim_mask2former_meta_for_report(m2f: dict) -> dict:
    """报告中 mask2former_meta 仅保留 pred_n / 路由 / 是否启用双次预测。"""
    return {
        k: m2f[k]
        for k in ("pred_n", "predict_mode", "route_reason", "dual_pass_flip180")
        if k in m2f
    }


def _web_filter_report_payload(rep: dict, *, full: bool) -> dict:
    """精简模式只保留摘要字段；完整模式保留明细，但 mask2former_meta 不含双次统计细节。"""
    if not isinstance(rep, dict):
        return rep
    if full:
        out = dict(rep)
    else:
        out = {k: v for k, v in rep.items() if k != "instances"}
        for keep in (
            "filtered_instance_shape_metrics",
            "filtered_rock_area_mm2",
            "filtered_rock_area_note",
            "post_split_disjoint",
            "post_split_src_count",
            "post_split_added_count",
            "instances_area_ratio",
            "vis_min_area_ratio",
        ):
            if keep in rep:
                out[keep] = rep[keep]
    m2f = out.get("mask2former_meta")
    if isinstance(m2f, dict):
        out["mask2former_meta"] = _slim_mask2former_meta_for_report(m2f)
    return out


def load_predict_settings_from_env() -> dict:
    """与 rock_mask2former.py predict 的 argparse 默认值一致。"""
    return {
        "device": resolve_predict_device(os.environ.get("ROCK_DEVICE", "cuda")),
        "image_height": int(os.environ.get("ROCK_IMAGE_HEIGHT", "512")),
        "image_width": int(os.environ.get("ROCK_IMAGE_WIDTH", "512")),
        "threshold": float(os.environ.get("ROCK_THRESHOLD", "0.58")),
        "edge_thickness": int(os.environ.get("ROCK_EDGE_THICKNESS", "0")),
        "mask_close_px": int(os.environ.get("ROCK_MASK_CLOSE_PX", "0")),
        "contour_smooth_sigma": float(os.environ.get("ROCK_CONTOUR_SMOOTH_SIGMA", "0")),
        "overlay_alpha": float(os.environ.get("ROCK_OVERLAY_ALPHA", "0.55")),
        "vis_min_area_ratio": float(os.environ.get("ROCK_VIS_MIN_AREA_RATIO", "0.0015")),
        "slope_hatch": not _env_truthy(os.environ.get("ROCK_NO_SLOPE_HATCH")),
        "annotate_label": not _env_truthy(os.environ.get("ROCK_NO_COUNT_LABEL")),
        "recall_iou_threshold": float(os.environ.get("ROCK_RECALL_IOU_THRESHOLD", "0.5")),
        "no_auto_gt_mask": _env_truthy(os.environ.get("ROCK_NO_AUTO_GT_MASK")),
        "pixel_pitch_mm": float(os.environ.get("ROCK_PIXEL_PITCH_MM", "1.0")),
        "area_histogram": not _env_truthy(os.environ.get("ROCK_NO_AREA_HISTOGRAM")),
        "tile_size": int(os.environ.get("ROCK_TILE_SIZE", "1024")),
        "stride": int(os.environ.get("ROCK_STRIDE", "768")),
        "merge_iou": float(os.environ.get("ROCK_MERGE_IOU", "0.2")),
        "dual_pass_merge_iou": float(os.environ.get("ROCK_DUAL_PASS_MERGE_IOU", "0.5")),
        "dual_pass_merge_iomin": float(os.environ.get("ROCK_DUAL_PASS_MERGE_IOMIN", "0.4")),
        "split_disjoint": not _env_truthy(os.environ.get("ROCK_SPLIT_DISJOINT", "0")),
        "tile_min_side": int(os.environ.get("ROCK_TILE_MIN_SIDE", "768")),
        "drop_nested_inside_ratio": float(os.environ.get("ROCK_DROP_NESTED_INSIDE_RATIO", "0.9")),
        "force_tiled": _env_truthy(os.environ.get("ROCK_FORCE_TILED", "1")),
        "force_whole": _env_truthy(os.environ.get("ROCK_FORCE_WHOLE")),
        "web_preview_max": int(os.environ.get("ROCK_WEB_PREVIEW_MAX", "1536")),
    }


def _safe_client_filename(name: str | None, default: str = "upload") -> str:
    if not name or not str(name).strip():
        return default
    base = Path(str(name)).name.strip()
    if not base or base in (".", ".."):
        return default
    return base


def _sniff_image_magic(head: bytes) -> bool:
    """不依赖 Content-Type，识别常见图片文件头（部分相册会传 octet-stream）。"""
    if len(head) < 12:
        return False
    b = head[:32]
    if b[:2] == b"\xff\xd8":
        return True
    if b[:8] == b"\x89PNG\r\n\x1a\n":
        return True
    if b[:6] in (b"GIF87a", b"GIF89a"):
        return True
    if len(b) >= 12 and b[:4] == b"RIFF" and b[8:12] == b"WEBP":
        return True
    if b[:2] in (b"II", b"MM"):
        return True
    if len(b) >= 12 and b[4:8] == b"ftyp":
        return True  # HEIC / HEIF / 部分 MP4 容器
    return False


def _parse_pixel_pitch_mm_form(form_val: str, server_default_mm: float) -> float | None:
    """单次请求像素边长：表单留空用服务端默认；≤0 关闭面积统计。"""
    s = (form_val or "").strip().replace(",", ".")
    if not s:
        return None if server_default_mm <= 0 else float(server_default_mm)
    try:
        v = float(s)
    except ValueError:
        raise HTTPException(400, "「单个像素边长」须为数字（单位 mm）") from None
    if v <= 0:
        return None
    return v


def _parse_threshold_form(form_val: str, server_default: float) -> float:
    """Mask2Former 实例置信度阈值：表单留空用服务端默认（ROCK_THRESHOLD）。"""
    s = (form_val or "").strip().replace(",", ".")
    if not s:
        return float(server_default)
    try:
        v = float(s)
    except ValueError:
        raise HTTPException(400, "threshold 须为数字（建议 0~1，默认 0.58）") from None
    if not (0.0 <= v <= 1.0):
        raise HTTPException(400, "threshold 须在 0~1 之间") from None
    return v


@asynccontextmanager
async def lifespan(app: FastAPI):
    ckpt_raw = (os.environ.get("ROCK_CHECKPOINT") or "").strip()
    if ckpt_raw:
        ckpt_path = _resolve_checkpoint_path(ckpt_raw)
    else:
        auto = default_checkpoint_under_second()
        if auto is None:
            logger.error(
                "未设置 ROCK_CHECKPOINT，且在 %s 下未找到 "
                "out_mask2former_new 或 out_mask2former 中的有效 checkpoint-*（需含 config.json）",
                _SECOND,
            )
            _state.clear()
            yield
            return
        ckpt_path = auto
        logger.info("未设置 ROCK_CHECKPOINT，使用项目内默认权重: %s", ckpt_path)

    if not ckpt_path.is_dir():
        logger.error("checkpoint 不是有效目录: %s", ckpt_path)
        _state.clear()
        yield
        return

    cfg = load_predict_settings_from_env()
    dev = cfg["device"]
    h, w = cfg["image_height"], cfg["image_width"]

    logger.info("加载 checkpoint=%s device=%s", ckpt_path, dev)
    from transformers import AutoImageProcessor, AutoModelForUniversalSegmentation

    image_processor = AutoImageProcessor.from_pretrained(
        str(ckpt_path),
        do_resize=True,
        size={"height": h, "width": w},
        do_reduce_labels=False,
    )
    model = AutoModelForUniversalSegmentation.from_pretrained(str(ckpt_path))
    model.to(dev)
    model.eval()

    _state["checkpoint"] = ckpt_path
    _state["model"] = model
    _state["image_processor"] = image_processor
    _state.update(cfg)
    logger.info("模型就绪（predict 参数与 CLI 默认对齐；BASE=%s）", web_base_path() or "/")
    yield
    _state.clear()


_INDEX = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>岩石分割可视化</title>
  <style>
    body { font-family: system-ui, sans-serif; max-width: 980px; margin: 2rem auto; padding: 0 1rem; color: #1a1a1a; background: #fff; }
    h1 { font-size: 1.25rem; }
    p { color: #444; line-height: 1.5; }
    .legacy-note { font-size: 1.25rem; color: #c62828; line-height: 1.5; margin: 0.35rem 0 1rem; font-weight: normal; }
    input[type=file] { margin: 0.5rem 0; display: block; }
    button { padding: 0.5rem 1rem; cursor: pointer; }
    #out { margin-top: 1.5rem; }
    #fout { margin-top: 1rem; }
    .img-preview { margin: 1rem 0 1.5rem; }
    .img-preview-thumb { display: block; max-width: 100%; height: auto; border: 1px solid #ccc; border-radius: 4px; cursor: zoom-in; }
    .img-preview-bar { display: flex; align-items: center; gap: 0.75rem; margin: 0.35rem 0; flex-wrap: wrap; }
    .img-preview-hint { font-size: 0.85rem; color: #666; }
    .btn-img-dl { font-size: 0.85rem; padding: 0.35rem 0.75rem; }
    .img-lightbox { position: fixed; inset: 0; z-index: 9999; background: rgba(0,0,0,0.88); display: flex; align-items: center; justify-content: center; padding: 2rem; box-sizing: border-box; }
    .img-lightbox.hidden { display: none; }
    .img-lightbox img { max-width: min(96vw, 1400px); max-height: 92vh; width: auto; height: auto; object-fit: contain; border-radius: 4px; box-shadow: 0 4px 24px rgba(0,0,0,0.4); }
    .img-lightbox-close { position: fixed; top: 1rem; right: 1rem; z-index: 10001; padding: 0.5rem 1rem; font-size: 0.95rem; }
    .img-lightbox-dl { position: fixed; top: 1rem; right: 6.5rem; z-index: 10001; padding: 0.5rem 1rem; font-size: 0.95rem; }
    .err { color: #b00020; margin-top: 0.5rem; }
    .meta { font-size: 0.9rem; color: #555; margin-top: 0.5rem; }
    code { font-size: 0.85em; }
    .report-box { margin: 1rem 0; padding: 0.75rem 1rem; background: #f6f7f9; border: 1px solid #dde1e6; border-radius: 6px; }
    .report-box h3 { margin: 0 0 0.5rem; font-size: 0.95rem; }
    .report-dl { margin: 0; display: grid; grid-template-columns: auto 1fr; gap: 0.25rem 1rem; font-size: 0.88rem; }
    .report-dl dt { color: #666; }
    .report-dl dd { margin: 0; word-break: break-all; }
    .report-table-wrap { overflow-x: auto; margin: 0.5rem 0 1rem; }
    table.report-table { width: 100%; border-collapse: collapse; font-size: 0.82rem; }
    table.report-table th, table.report-table td { border: 1px solid #ccc; padding: 0.35rem 0.5rem; text-align: left; }
    table.report-table th { background: #eef1f4; }
    table.report-table tr.dropped td { background: #fdecea; color: #8a1c13; }
    .shape-metrics-box { border-color: #7aafd4; background: #eef6fc; }
    .shape-metrics-box h3 { color: #1a5276; }
    .report-json { font-size: 0.75rem; max-height: 320px; overflow: auto; background: #fff; border: 1px solid #ccc; padding: 0.5rem; border-radius: 4px; white-space: pre-wrap; word-break: break-all; }
    .report-actions { margin: 0.5rem 0; }
    .report-actions button { margin-right: 0.5rem; font-size: 0.85rem; }
    #ff .field { margin-bottom: 1.1rem; }
    #ff .field > label { display: block; margin-bottom: 0.35rem; font-size: 0.95rem; }
    #ff .field input[type=file],
    #ff .field input[type=number] { display: block; width: 100%; max-width: 22rem; box-sizing: border-box; }
    #ff .field-check label { display: inline; margin-bottom: 0; }
    #ff .field-hint { font-size: 0.85rem; color: #666; margin: 0.35rem 0 0; line-height: 1.45; font-weight: normal; }
    #ff > button[type=submit] { margin-top: 0.5rem; }
    .instance-hover-viewer { margin: 1.25rem 0 1.75rem; }
    .ihv-box { border-color: #5c8a3c; background: #f4faf0; }
    .ihv-box h3 { color: #2d5016; margin-bottom: 0.35rem; }
    .ihv-body { display: block; }
    .ihv-main { width: 100%; }
    .ihv-canvas { display: block; width: 100%; height: auto; border: 2px solid #5c8a3c; border-radius: 6px; cursor: crosshair; background: #111; }
    .ihv-status { min-height: 1.2rem; margin-top: 0.35rem; color: #444; }
    .ihv-status.active { color: #2d5016; font-weight: 600; }
    .ihv-status.err { color: #b00020; font-weight: 600; }
    .ihv-detail { display: none; margin-top: 0.5rem; padding: 0.55rem 0.75rem; background: #fff; border: 1px solid #c5ddb8; border-radius: 4px; font-size: 0.88rem; line-height: 1.55; color: #222; white-space: pre-line; }
    .ihv-detail.visible { display: block; }
    .hidden { display: none !important; }
    .fimg-preview { margin-top: 0.35rem; }
    .fimg-preview-thumb { display: block; max-width: 100%; max-height: 12rem; border: 1px solid #ccc; border-radius: 4px; }
  </style>
</head>
<body>
  <h1>岩石实例分割</h1>
  <p class="meta">对岩石图片进行 Mask2Former 实例分割；可选语义过滤去除误检。</p>
  <form id="ff">
    <div class="field">
      <label>岩石原图（必填）</label>
      <input type="file" id="fimg" accept="image/*" />
      <p class="field-hint hidden" id="fimg-hint"></p>
      <div id="fimg-preview" class="fimg-preview hidden"></div>
    </div>
    <div class="field">
      <label>GT 掩码（可选，与本地 <code>masks/同名.png</code> 相当，用于识别率/召回）</label>
      <input type="file" id="fgt" accept="image/*,.png,.tif,.tiff" />
      <p class="field-hint hidden" id="fgt-hint"></p>
    </div>
    <div class="field">
      <label>threshold（Mask2Former 实例置信度，默认为0.58，建议慎重调整）</label>
      <input type="number" id="fth" step="any" min="0" max="1" value="__THRESHOLD_DEFAULT__" placeholder="默认 __THRESHOLD_DEFAULT__" />
    </div>
    <div class="field">
      <label>vis_min_area_ratio（实例面积占整图比例下限，建议在0.0015附近根据尝试结果作调整，可以去除面积小的错误掩码）</label>
      <input type="number" id="fvmr" step="any" min="0" value="0.0015" />
    </div>
    <div class="field">
      <label>单个像素边长（mm）</label>
      <input type="number" id="fpitch" step="any" min="0" placeholder="留空=服务端默认，0=关闭面积统计" />
    </div>
    <div class="field field-check">
      <label><input type="checkbox" id="fnoah" /> 不生成面积直方图</label>
    </div>
    <div class="field field-check">
      <label><input type="checkbox" id="fforce_tiled" checked /> 强制分块预测</label>
      <p class="field-hint">勾选后忽略尺寸路由，一律分块推理并合并；与「强制整图」互斥。</p>
    </div>
    <div class="field field-check">
      <label><input type="checkbox" id="fforce_whole" /> 强制整图预测</label>
      <p class="field-hint">勾选后忽略尺寸路由，整图一次性推理；两者均不勾选时由系统按图幅自动选择。</p>
    </div>
    <div class="field field-check">
      <label><input type="checkbox" id="fdual_pass" /> 双次识别（旋转 180° 合并）</label>
      <p class="field-hint">对原图与旋转 180° 后的图像各预测一次，按 IoU 合并实例以减少漏检；推理时间约翻倍，合并后再进行语义过滤。</p>
    </div>
    <div class="field field-check">
      <label><input type="checkbox" id="fwith_semantic" checked /> 进行语义过滤</label>
      <p class="field-hint">开启后使用 CNN 语义掩码剔除落在背景上的实例；关闭则仅输出 Mask2Former 分割结果。</p>
    </div>
    <div id="semantic-fields">
      <div class="field">
        <label>语义掩码（可选，二值图；留空则服务端 CNN 自动生成）</label>
        <input type="file" id="fsem" accept="image/*" />
        <p class="field-hint hidden" id="fsem-hint"></p>
      </div>
      <div class="field">
        <label>drop_ratio（实例落在语义背景比例≥此值则丢弃）</label>
        <input type="number" id="fdr" step="any" min="0" max="1" value="0.2" />
      </div>
      <div class="field field-check">
        <label><input type="checkbox" id="ffull_output" /> 生成完整输出</label>
        <p class="field-hint">默认仅展示过滤摘要、交互实例查看与过滤后 slope 图；勾选后额外输出过滤前叠图、面积直方图、CNN 语义预览、实例标签图、逐实例详情与形态指标表。</p>
      </div>
    </div>
    <button type="submit" id="fsubmit">运行语义过滤</button>
  </form>
  <div id="ferr" class="err"></div>
  <div id="fout"></div>
  <div id="imgLightbox" class="img-lightbox hidden" role="dialog" aria-modal="true">
    <button type="button" class="img-lightbox-close" id="imgLightboxClose">关闭</button>
    <button type="button" class="img-lightbox-dl" id="imgLightboxDl">下载</button>
    <img id="imgLightboxImg" alt="" />
  </div>
  <script>
    const API_BASE = __API_JSON__;
    let _lightboxDlName = 'image.png';
    function esc(s) {
      return String(s == null ? '' : s)
        .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
    }
    function downloadImage(src, filename) {
      const a = document.createElement('a');
      a.href = src;
      a.download = filename || 'image.png';
      document.body.appendChild(a);
      a.click();
      a.remove();
    }
    function openLightbox(src, alt, downloadName) {
      const lb = document.getElementById('imgLightbox');
      const img = document.getElementById('imgLightboxImg');
      if (!lb || !img) return;
      img.src = src;
      img.alt = alt || '';
      _lightboxDlName = downloadName || 'image.png';
      lb.classList.remove('hidden');
    }
    function closeLightbox() {
      const lb = document.getElementById('imgLightbox');
      if (lb) lb.classList.add('hidden');
    }
    function previewImageHtml(src, title, downloadName) {
      if (!src) return '';
      const t = esc(title);
      const dn = esc(downloadName || 'image.png');
      return '<div class="img-preview"><p class="meta">' + t + '</p>'
        + '<div class="img-preview-bar"><button type="button" class="btn-img-dl">下载 PNG</button>'
        + '<span class="img-preview-hint">点击图片放大预览</span></div>'
        + '<img class="img-preview-thumb" src="' + src + '" alt="' + t + '" data-dl-name="' + dn + '" /></div>';
    }
    function initImagePreviews(root) {
      if (!root) return;
      root.querySelectorAll('.img-preview-thumb').forEach(function(img) {
        const bar = img.closest('.img-preview');
        const btn = bar && bar.querySelector('.btn-img-dl');
        const dn = img.getAttribute('data-dl-name') || 'image.png';
        img.onclick = function() { openLightbox(img.src, img.alt || '', dn); };
        if (btn) btn.onclick = function(e) {
          e.preventDefault();
          downloadImage(img.src, dn);
        };
      });
    }
    (function() {
      const lb = document.getElementById('imgLightbox');
      document.getElementById('imgLightboxClose').onclick = closeLightbox;
      document.getElementById('imgLightboxDl').onclick = function() {
        const img = document.getElementById('imgLightboxImg');
        if (img && img.src) downloadImage(img.src, _lightboxDlName);
      };
      if (lb) lb.onclick = function(e) { if (e.target === lb) closeLightbox(); };
      document.addEventListener('keydown', function(e) {
        if (e.key === 'Escape') closeLightbox();
      });
    })();
    function fmtNum(v, digits) {
      if (v == null || v === '' || Number.isNaN(Number(v))) return '—';
      return Number(v).toFixed(digits == null ? 4 : digits);
    }
    function renderShapeMetricsTable(rows, title, pitchMm) {
      if (!Array.isArray(rows) || !rows.length) {
        return '<div class="report-box shape-metrics-box"><h3>' + esc(title) + '</h3>'
          + '<p class="meta">暂无保留实例，无法计算主轴/短轴/朝向/磨圆度。</p></div>';
      }
      const hasMm = pitchMm != null && Number(pitchMm) > 0;
      const lenUnit = hasMm ? 'mm' : 'px';
      let html = '<div class="report-box shape-metrics-box"><h3>' + esc(title) + '（共 ' + rows.length + ' 块）</h3>'
        + '<p class="meta">长轴 = 最小外接圆直径（轮廓最远两点）；短轴 = 最大内接圆直径；磨圆度 = 4πA/P²（完美圆=1）；朝向为长轴相对水平轴逆时针角度（0°~180°）。'
        + (hasMm ? '' : ' 未设置像素边长，长度单位为 px。') + '</p>'
        + '<div class="report-table-wrap"><table class="report-table"><thead><tr>'
        + '<th>ID</th><th>主轴长度(' + lenUnit + ')</th><th>短轴长度(' + lenUnit + ')</th>'
        + '<th>主轴朝向(°)</th><th>磨圆度</th></tr></thead><tbody>';
      for (const row of rows) {
        const major = hasMm ? row.major_axis_mm : row.major_axis_px;
        const minor = hasMm ? row.minor_axis_mm : row.minor_axis_px;
        html += '<tr><td>' + esc(row.instance_id) + '</td><td>' + fmtNum(major, hasMm ? 3 : 1)
          + '</td><td>' + fmtNum(minor, hasMm ? 3 : 1) + '</td><td>'
          + fmtNum(row.major_axis_orientation_deg, 1) + '</td><td>'
          + fmtNum(row.roundness, 4) + '</td></tr>';
      }
      html += '</tbody></table></div></div>';
      return html;
    }
    function extractFilterShapeMetrics(rep) {
      if (!rep || typeof rep !== 'object') return { rows: [], pitch: null };
      const rows = (rep.filtered_instance_shape_metrics && rep.filtered_instance_shape_metrics.length)
        ? rep.filtered_instance_shape_metrics
        : ((rep.filtered_rock_area_mm2 && rep.filtered_rock_area_mm2.instance_shape_metrics) || []);
      const pitch = (rep.filtered_rock_area_mm2 && rep.filtered_rock_area_mm2.pixel_pitch_mm != null)
        ? rep.filtered_rock_area_mm2.pixel_pitch_mm
        : rep.pixel_pitch_mm;
      return { rows: rows, pitch: pitch };
    }
    function renderInstanceHoverViewerShell(uid, title) {
      return '<div class="instance-hover-viewer" data-ihv-id="' + esc(uid) + '">'
        + '<div class="report-box ihv-box"><h3>' + esc(title) + '</h3>'
        + '<p class="meta">将鼠标移到各块石头上：背景暗化、选中石头高亮；数据标注于空白处，并绘制长轴直线（最小外接圆直径方向）。</p>'
        + '<div class="ihv-body"><div class="ihv-main">'
        + '<canvas class="ihv-canvas"></canvas>'
        + '<p class="ihv-status">正在加载交互预览…</p>'
        + '<div class="ihv-detail"></div>'
        + '</div></div></div></div>';
    }
    function loadImageFromSrc(src) {
      return new Promise(function(resolve, reject) {
        const img = new Image();
        function finish() {
          if (!(img.naturalWidth > 0 && img.naturalHeight > 0)) {
            reject(new Error('图片尺寸为 0'));
            return;
          }
          resolve(img);
        }
        img.onload = function() {
          if (img.decode) {
            img.decode().then(finish).catch(reject);
          } else {
            finish();
          }
        };
        img.onerror = function() { reject(new Error('图片加载失败')); };
        img.src = src;
      });
    }
    function previewB64Src(b64, mime) {
      const m = mime || guessB64ImageMime(b64);
      return 'data:image/' + m + ';base64,' + b64;
    }
    function guessB64ImageMime(b64) {
      if (!b64) return 'png';
      try {
        const head = atob(b64.slice(0, 16));
        if (head.charCodeAt(0) === 0x89 && head.charCodeAt(1) === 0x50) return 'png';
        if (head.charCodeAt(0) === 0xff && head.charCodeAt(1) === 0xd8) return 'jpeg';
      } catch (e) { /* ignore */ }
      return 'png';
    }
    function overlayMimeFromCfg(cfg) {
      const pm = cfg.previewMime || {};
      if (pm.filtered_slope_png_b64) return pm.filtered_slope_png_b64;
      if (pm.slope_png_b64) return pm.slope_png_b64;
      return guessB64ImageMime(cfg.overlayB64);
    }
    function buildLabelIndexFromImage(labelImg) {
      const w = labelImg.naturalWidth || labelImg.width;
      const h = labelImg.naturalHeight || labelImg.height;
      const c = document.createElement('canvas');
      c.width = w;
      c.height = h;
      const ctx = c.getContext('2d', { willReadFrequently: true });
      ctx.drawImage(labelImg, 0, 0);
      const rgba = ctx.getImageData(0, 0, w, h).data;
      const ids = new Uint8Array(w * h);
      const bboxes = {};
      for (let y = 0; y < h; y++) {
        const row = y * w;
        for (let x = 0; x < w; x++) {
          const idx = row + x;
          const id = rgba[idx * 4];
          ids[idx] = id;
          if (!id) continue;
          let bb = bboxes[id];
          if (!bb) {
            bb = bboxes[id] = { minX: x, minY: y, maxX: x, maxY: y };
          } else {
            if (x < bb.minX) bb.minX = x;
            if (y < bb.minY) bb.minY = y;
            if (x > bb.maxX) bb.maxX = x;
            if (y > bb.maxY) bb.maxY = y;
          }
        }
      }
      return { ids: ids, w: w, h: h, bboxes: bboxes };
    }
    function buildOverlayBuffers(overlayImg, labelIndex) {
      const w = labelIndex.w;
      const h = labelIndex.h;
      const c = document.createElement('canvas');
      c.width = w;
      c.height = h;
      const ctx = c.getContext('2d', { willReadFrequently: true });
      ctx.drawImage(overlayImg, 0, 0, w, h);
      let overlayData;
      try {
        overlayData = ctx.getImageData(0, 0, w, h);
      } catch (err) {
        return null;
      }
      const dimmedData = new ImageData(w, h);
      const src = overlayData.data;
      const dst = dimmedData.data;
      for (let i = 0, n = w * h * 4; i < n; i += 4) {
        dst[i] = (src[i] * 0.28) | 0;
        dst[i + 1] = (src[i + 1] * 0.28) | 0;
        dst[i + 2] = (src[i + 2] * 0.28) | 0;
        dst[i + 3] = 255;
      }
      return { overlayData: overlayData, dimmedData: dimmedData };
    }
    function composeHoverFrame(buffers, labelIndex, hoverId) {
      const w = labelIndex.w;
      const h = labelIndex.h;
      const out = new ImageData(w, h);
      const ids = labelIndex.ids;
      const od = buffers.overlayData.data;
      const dd = buffers.dimmedData.data;
      const dst = out.data;
      for (let i = 0; i < w * h; i++) {
        const o = i * 4;
        const srcArr = (hoverId && ids[i] === hoverId) ? od : dd;
        dst[o] = srcArr[o];
        dst[o + 1] = srcArr[o + 1];
        dst[o + 2] = srcArr[o + 2];
        dst[o + 3] = 255;
      }
      if (hoverId) {
        const bb = labelIndex.bboxes[hoverId];
        const x0 = bb ? Math.max(0, bb.minX - 1) : 0;
        const y0 = bb ? Math.max(0, bb.minY - 1) : 0;
        const x1 = bb ? Math.min(w - 1, bb.maxX + 1) : w - 1;
        const y1 = bb ? Math.min(h - 1, bb.maxY + 1) : h - 1;
        for (let y = y0; y <= y1; y++) {
          const row = y * w;
          for (let x = x0; x <= x1; x++) {
            const i = row + x;
            if (ids[i] !== hoverId) continue;
            let edge = (x === 0 || y === 0 || x === w - 1 || y === h - 1);
            if (!edge) {
              edge = ids[i - 1] !== hoverId || ids[i + 1] !== hoverId
                || ids[i - w] !== hoverId || ids[i + w] !== hoverId;
            }
            if (edge) {
              const o = i * 4;
              dst[o] = 255;
              dst[o + 1] = 214;
              dst[o + 2] = 0;
            }
          }
        }
      }
      return out;
    }
    function instanceCentroid(labelIndex, id) {
      const bb = labelIndex.bboxes[id];
      if (!bb) return null;
      const w = labelIndex.w;
      let sx = 0;
      let sy = 0;
      let n = 0;
      for (let y = bb.minY; y <= bb.maxY; y++) {
        for (let x = bb.minX; x <= bb.maxX; x++) {
          if (labelIndex.ids[y * w + x] === id) {
            sx += x;
            sy += y;
            n++;
          }
        }
      }
      if (!n) {
        return { cx: (bb.minX + bb.maxX + 1) / 2, cy: (bb.minY + bb.maxY + 1) / 2 };
      }
      return { cx: sx / n, cy: sy / n };
    }
    function buildAnnotationLines(row, pitchMm) {
      const hasMm = pitchMm != null && Number(pitchMm) > 0;
      const lenUnit = hasMm ? 'mm' : 'px';
      const major = hasMm ? row.major_axis_mm : row.major_axis_px;
      const minor = hasMm ? row.minor_axis_mm : row.minor_axis_px;
      let areaStr = '—';
      if (row.area_px != null) {
        areaStr = hasMm
          ? fmtNum(row.area_px * pitchMm * pitchMm, 2) + ' mm²'
          : String(row.area_px) + ' px';
      }
      return [
        'ID #' + row.instance_id,
        '面积 ' + areaStr,
        '主轴 ' + fmtNum(major, hasMm ? 2 : 1) + ' ' + lenUnit,
        '短轴 ' + fmtNum(minor, hasMm ? 2 : 1) + ' ' + lenUnit,
        '朝向 ' + fmtNum(row.major_axis_orientation_deg, 1) + '°',
        '磨圆度 ' + fmtNum(row.roundness, 3),
      ];
    }
    function scoreLabelRect(labelIndex, hoverId, x, y, boxW, boxH) {
      const W = labelIndex.w;
      const H = labelIndex.h;
      let bg = 0;
      let overlap = 0;
      for (let py = y; py < y + boxH; py++) {
        for (let px = x; px < x + boxW; px++) {
          if (px < 0 || py < 0 || px >= W || py >= H) return -1;
          const id = labelIndex.ids[py * W + px];
          if (id === 0) bg++;
          else if (id === hoverId) overlap++;
        }
      }
      if (overlap > boxW * boxH * 0.06) return -1;
      return bg - overlap * 80;
    }
    function findAnnotationPosition(labelIndex, hoverId, boxW, boxH) {
      const W = labelIndex.w;
      const H = labelIndex.h;
      const bb = labelIndex.bboxes[hoverId];
      const margin = Math.max(10, Math.round(Math.min(W, H) * 0.025));
      const candidates = [
        [margin, margin],
        [W - boxW - margin, margin],
        [margin, H - boxH - margin],
        [W - boxW - margin, H - boxH - margin],
      ];
      if (bb) {
        candidates.push(
          [Math.max(margin, bb.minX - boxW - margin), bb.minY],
          [Math.min(W - boxW - margin, bb.maxX + margin), bb.minY],
          [bb.minX, Math.max(margin, bb.minY - boxH - margin)],
          [bb.minX, Math.min(H - boxH - margin, bb.maxY + margin)],
          [Math.max(margin, (W - boxW) / 2), margin],
          [Math.max(margin, (W - boxW) / 2), H - boxH - margin]
        );
      }
      const step = Math.max(24, Math.round(Math.min(W, H) / 24));
      if (W * H <= 900000) {
        for (let y = margin; y <= H - boxH - margin; y += step) {
          for (let x = margin; x <= W - boxW - margin; x += step) {
            candidates.push([x, y]);
          }
        }
      }
      let best = null;
      let bestScore = -1;
      candidates.forEach(function(c) {
        const x = Math.round(c[0]);
        const y = Math.round(c[1]);
        if (x < margin || y < margin || x + boxW > W - margin || y + boxH > H - margin) return;
        const s = scoreLabelRect(labelIndex, hoverId, x, y, boxW, boxH);
        if (s > bestScore) {
          bestScore = s;
          best = { x: x, y: y };
        }
      });
      return best || { x: margin, y: margin };
    }
    function strokeRoundRect(ctx, x, y, w, h, r) {
      const rr = Math.min(r, w / 2, h / 2);
      ctx.beginPath();
      ctx.moveTo(x + rr, y);
      ctx.lineTo(x + w - rr, y);
      ctx.quadraticCurveTo(x + w, y, x + w, y + rr);
      ctx.lineTo(x + w, y + h - rr);
      ctx.quadraticCurveTo(x + w, y + h, x + w - rr, y + h);
      ctx.lineTo(x + rr, y + h);
      ctx.quadraticCurveTo(x, y + h, x, y + h - rr);
      ctx.lineTo(x, y + rr);
      ctx.quadraticCurveTo(x, y, x + rr, y);
      ctx.closePath();
    }
    function drawMajorAxisLine(ctx, labelIndex, hoverId, row) {
      const lw = Math.max(2, labelIndex.w / 380);
      const capR = Math.max(2.5, labelIndex.w / 450);
      let x1, y1, x2, y2;
      if (row.major_axis_x1_px != null && row.major_axis_y1_px != null
          && row.major_axis_x2_px != null && row.major_axis_y2_px != null) {
        x1 = Number(row.major_axis_x1_px);
        y1 = Number(row.major_axis_y1_px);
        x2 = Number(row.major_axis_x2_px);
        y2 = Number(row.major_axis_y2_px);
      } else {
        const cent = instanceCentroid(labelIndex, hoverId);
        if (!cent || row.major_axis_px == null || row.major_axis_orientation_deg == null) return;
        const half = Number(row.major_axis_px) / 2;
        const rad = Number(row.major_axis_orientation_deg) * Math.PI / 180;
        x1 = cent.cx - Math.cos(rad) * half;
        y1 = cent.cy + Math.sin(rad) * half;
        x2 = cent.cx + Math.cos(rad) * half;
        y2 = cent.cy - Math.sin(rad) * half;
      }
      ctx.save();
      ctx.lineCap = 'round';
      ctx.strokeStyle = '#00eaff';
      ctx.fillStyle = '#00eaff';
      ctx.lineWidth = lw;
      ctx.shadowColor = 'rgba(0,0,0,0.85)';
      ctx.shadowBlur = 6;
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();
      ctx.shadowBlur = 0;
      [[x1, y1], [x2, y2]].forEach(function(pt) {
        ctx.beginPath();
        ctx.arc(pt[0], pt[1], capR, 0, Math.PI * 2);
        ctx.fill();
      });
      ctx.restore();
    }
    function drawAnnotationOnCanvas(ctx, labelIndex, hoverId, row, pitchMm) {
      const lines = buildAnnotationLines(row, pitchMm);
      const fontSize = Math.max(12, Math.round(labelIndex.w / 52));
      const lineH = Math.round(fontSize * 1.38);
      const pad = Math.round(fontSize * 0.62);
      ctx.save();
      ctx.font = '600 ' + fontSize + 'px system-ui,sans-serif';
      let maxW = 0;
      lines.forEach(function(line) {
        maxW = Math.max(maxW, ctx.measureText(line).width);
      });
      const boxW = Math.ceil(maxW + pad * 2);
      const boxH = pad * 2 + lineH * lines.length;
      const pos = findAnnotationPosition(labelIndex, hoverId, boxW, boxH);
      strokeRoundRect(ctx, pos.x, pos.y, boxW, boxH, 7);
      ctx.fillStyle = 'rgba(10, 16, 26, 0.9)';
      ctx.fill();
      ctx.strokeStyle = '#ffd54f';
      ctx.lineWidth = Math.max(1.5, labelIndex.w / 550);
      ctx.stroke();
      ctx.fillStyle = '#fafafa';
      ctx.textBaseline = 'top';
      lines.forEach(function(line, i) {
        ctx.fillText(line, pos.x + pad, pos.y + pad + i * lineH);
      });
      ctx.restore();
    }
    function initInstanceHoverViewer(rootEl, cfg) {
      if (!rootEl || !cfg) return;
      const wrap = rootEl.querySelector('[data-ihv-id="' + cfg.uid + '"]') || rootEl.querySelector('.instance-hover-viewer');
      if (!wrap) return;
      const canvas = wrap.querySelector('.ihv-canvas');
      const statusEl = wrap.querySelector('.ihv-status');
      const detailEl = wrap.querySelector('.ihv-detail');
      function setStatus(msg, kind) {
        if (!statusEl) return;
        statusEl.textContent = msg || '';
        statusEl.classList.remove('active', 'err');
        if (kind === 'active') statusEl.classList.add('active');
        if (kind === 'err') statusEl.classList.add('err');
      }
      function setDetail(row, id, pitchMm) {
        if (!detailEl) return;
        if (!id) {
          detailEl.textContent = '';
          detailEl.classList.remove('visible');
          return;
        }
        if (row) {
          detailEl.textContent = buildAnnotationLines(row, pitchMm).join('\\n');
        } else {
          detailEl.textContent = '实例 #' + id + '（暂无形态指标，请勾选「生成完整输出」或设置像素边长后重试）';
        }
        detailEl.classList.add('visible');
      }
      if (!cfg.overlayB64 || !cfg.labelB64) {
        setStatus('缺少 slope 叠图或实例标签图，无法启用交互预览', 'err');
        return;
      }
      if (!canvas) {
        setStatus('交互预览初始化失败（未找到 canvas）', 'err');
        return;
      }
      const overlayMime = overlayMimeFromCfg(cfg) || guessB64ImageMime(cfg.overlayB64);
      const labelMime = (cfg.previewMime && cfg.previewMime.instance_label_png_b64) || guessB64ImageMime(cfg.labelB64);
      const overlaySrc = previewB64Src(cfg.overlayB64, overlayMime);
      const labelSrc = previewB64Src(cfg.labelB64, labelMime);
      const metricsById = {};
      (cfg.metrics || []).forEach(function(row) {
        metricsById[Number(row.instance_id)] = row;
      });
      const pitch = cfg.pitch;
      let buffers = null;
      let overlayImg = null;
      let labelIndex = null;
      let hoverId = 0;
      let rafPending = 0;
      let rafId = 0;
      Promise.all([loadImageFromSrc(overlaySrc), loadImageFromSrc(labelSrc)]).then(function(imgs) {
        overlayImg = imgs[0];
        labelIndex = buildLabelIndexFromImage(imgs[1]);
        const ow = overlayImg.naturalWidth || overlayImg.width;
        const oh = overlayImg.naturalHeight || overlayImg.height;
        if (ow !== labelIndex.w || oh !== labelIndex.h) {
          setStatus(
            '叠图 ' + ow + '×' + oh + '，标签 ' + labelIndex.w + '×' + labelIndex.h
              + '，已按标签尺寸对齐。将鼠标移到石头上查看详情。',
            null
          );
        } else {
          setStatus('加载完成：将鼠标移到石头上方，下方会显示该块数据', null);
        }
        buffers = buildOverlayBuffers(overlayImg, labelIndex);
        const ctx = canvas.getContext('2d', { willReadFrequently: true });
        const nMetrics = Object.keys(metricsById).length;
        if (nMetrics === 0 && statusEl && !statusEl.classList.contains('err')) {
          setStatus('加载完成：悬停可高亮石头（当前响应中无形态指标，下方不显示尺寸）', null);
        }
        function drawMain() {
          const w = labelIndex.w;
          const h = labelIndex.h;
          canvas.width = w;
          canvas.height = h;
          if (!hoverId || !buffers) {
            ctx.drawImage(overlayImg, 0, 0, w, h);
          } else {
            ctx.putImageData(composeHoverFrame(buffers, labelIndex, hoverId), 0, 0);
          }
          const row = hoverId ? metricsById[hoverId] : null;
          if (hoverId && row) {
            drawMajorAxisLine(ctx, labelIndex, hoverId, row);
            drawAnnotationOnCanvas(ctx, labelIndex, hoverId, row, pitch);
          }
        }
        function setHover(id) {
          const nid = id || 0;
          if (nid === hoverId) return;
          hoverId = nid;
          drawMain();
          const row = hoverId ? metricsById[hoverId] : null;
          setDetail(row, hoverId, pitch);
          if (hoverId) {
            setStatus('当前选中：实例 #' + hoverId, 'active');
          } else {
            setStatus('将鼠标移到石头上方，下方会显示该块数据', null);
          }
        }
        function scheduleHover(id) {
          rafPending = id || 0;
          if (rafId) return;
          rafId = requestAnimationFrame(function() {
            rafId = 0;
            setHover(rafPending);
          });
        }
        function pickId(evt) {
          const rect = canvas.getBoundingClientRect();
          const scaleX = labelIndex.w / rect.width;
          const scaleY = labelIndex.h / rect.height;
          const x = Math.min(labelIndex.w - 1, Math.max(0, Math.floor((evt.clientX - rect.left) * scaleX)));
          const y = Math.min(labelIndex.h - 1, Math.max(0, Math.floor((evt.clientY - rect.top) * scaleY)));
          return labelIndex.ids[y * labelIndex.w + x] || 0;
        }
        drawMain();
        canvas.addEventListener('mousemove', function(evt) { scheduleHover(pickId(evt)); });
        canvas.addEventListener('mouseleave', function() { scheduleHover(0); });
        canvas.addEventListener('touchmove', function(evt) {
          evt.preventDefault();
          if (evt.touches && evt.touches[0]) scheduleHover(pickId(evt.touches[0]));
        }, { passive: false });
        canvas.addEventListener('touchend', function() { scheduleHover(0); });
      }).catch(function(err) {
        setStatus('交互预览加载失败: ' + err, 'err');
        setDetail(null, 0, null);
      });
    }
    function initInstanceHoverViewers(rootEl, configs) {
      (configs || []).forEach(function(cfg) { initInstanceHoverViewer(rootEl, cfg); });
    }
    function predictReportModeLabel(rep, opts) {
      opts = opts || {};
      const m2f = (rep && rep.mask2former_meta) || {};
      const isTiled = m2f.predict_mode === 'tiled' || m2f.tiled === true;
      const base = isTiled ? '分块预测合并' : '整图预测';
      const semanticSkipped = rep && rep.semantic_filter_skipped === 'semantic_fg_too_small';
      const withSemantic = opts.withSemantic !== false;
      if (!withSemantic || semanticSkipped) {
        return base;
      }
      let mode = base + '+语义过滤';
      return mode;
    }
    function renderFilterReport(rep, opts) {
      opts = opts || {};
      const summaryOnly = !!opts.summaryOnly;
      if (!rep || typeof rep !== 'object') return '<p class="meta">无 filter_report</p>';
      const m2f = rep.mask2former_meta || {};
      let html = '<div class="report-box"><h3>预测报告</h3><dl class="report-dl">';
      const summary = [
        ['模式', predictReportModeLabel(rep, opts)],
        ['语义来源', rep.semantic_mode || (rep.semantic_path ? '上传掩码' : '—')],
        ['threshold', rep.threshold],
        ['drop_ratio', rep.drop_ratio],
        ['sem_threshold', rep.sem_threshold],
        ['vis_min_area_ratio', rep.vis_min_area_ratio],
        ['Mask2Former pred_n', m2f.pred_n],
        ['双次预测', m2f.dual_pass_flip180 ? '已启用' : '未启用'],
        ['语义后保留', rep.kept_after_semantic],
        ['语义丢弃数', rep.dropped_count],
        ['最终保留', rep.kept_count],
      ];
      for (const [k, v] of summary) {
        if (v == null) continue;
        html += '<dt>' + esc(k) + '</dt><dd>' + esc(v) + '</dd>';
      }
      const far = rep.filtered_rock_area_mm2;
      if (far && far.rock_area_mean_mm2 != null) {
        html += '<dt>过滤后面积(mm²)</dt><dd>均值 ' + fmtNum(far.rock_area_mean_mm2, 2)
          + '，中位数 ' + fmtNum(far.rock_area_median_mm2, 2)
          + (far.pixel_pitch_mm != null ? '（像素边长 ' + esc(far.pixel_pitch_mm) + ' mm）' : '') + '</dd>';
      } else if (rep.filtered_rock_area_note) {
        html += '<dt>面积统计</dt><dd>' + esc(rep.filtered_rock_area_note) + '</dd>';
      }
      html += '</dl></div>';
      if (rep.kept_count === 0) {
        html += '<p class="err"><strong>未保留任何岩石实例</strong>：叠图将与原图几乎相同。'
          + '可尝试降低 drop_ratio、调低 threshold，或检查 CNN 语义预览是否覆盖岩石区域。</p>';
      } else if (rep.semantic_filter_fallback === 'all_instances_dropped') {
        html += '<p class="err"><strong>语义过滤丢弃了全部实例</strong>，已自动回退显示 Mask2Former 原始分割结果。</p>';
      } else if (rep.semantic_filter_skipped === 'semantic_fg_too_small') {
        html += '<p class="meta">语义掩码几乎全为背景，已跳过语义过滤，直接展示 Mask2Former 结果。</p>';
      } else if (rep.kept_count != null && m2f.pred_n != null && rep.kept_count < m2f.pred_n) {
        html += '<p class="meta">语义过滤后保留 ' + esc(rep.kept_count) + ' / ' + esc(m2f.pred_n) + ' 个实例。</p>';
      }
      const inst = Array.isArray(rep.instances) ? rep.instances : [];
      if (!summaryOnly && inst.length) {
        html += '<div class="report-box"><h3>逐实例（语义背景比例，共 ' + inst.length + ' 个）</h3>'
          + '<div class="report-table-wrap"><table class="report-table"><thead><tr>'
          + '<th>ID</th><th>面积(px)</th><th>背景像素</th><th>背景比例</th><th>丢弃</th></tr></thead><tbody>';
        for (const row of inst) {
          const dropped = !!row.dropped;
          html += '<tr class="' + (dropped ? 'dropped' : '') + '"><td>' + esc(row.instance_id)
            + '</td><td>' + esc(row.area_px) + '</td><td>' + esc(row.px_on_semantic_background)
            + '</td><td>' + fmtNum(row.ratio_on_semantic_background, 4)
            + '</td><td>' + (dropped ? '是' : '否') + '</td></tr>';
        }
        html += '</tbody></table></div></div>';
      }
      if (!summaryOnly) {
        const jsonStr = JSON.stringify(rep, null, 2);
        html += '<div class="report-box"><h3>完整 JSON</h3>'
          + '<div class="report-actions"><button type="button" class="btn-dl-report">下载 filter_report.json</button></div>'
          + '<details><summary>展开 / 收起</summary><pre class="report-json">' + esc(jsonStr) + '</pre></details></div>';
      }
      return html;
    }
    function bindReportDownload(container) {
      const btn = container.querySelector('.btn-dl-report');
      const pre = container.querySelector('.report-json');
      if (!btn || !pre) return;
      btn.onclick = () => {
        const blob = new Blob([pre.textContent], { type: 'application/json' });
        const a = document.createElement('a');
        a.href = URL.createObjectURL(blob);
        a.download = 'filter_report.json';
        a.click();
        URL.revokeObjectURL(a.href);
      };
    }
    const _pickedFiles = { fimg: null, fgt: null, fsem: null };
    function rememberPickedFile(inputId) {
      const el = document.getElementById(inputId);
      if (el && el.files && el.files[0]) _pickedFiles[inputId] = el.files[0];
    }
    function pickedFile(inputId) {
      rememberPickedFile(inputId);
      return (document.getElementById(inputId).files[0]) || _pickedFiles[inputId] || null;
    }
    function refreshFileHints() {
      [['fimg', 'fimg-hint', '原图'], ['fgt', 'fgt-hint', 'GT 掩码'], ['fsem', 'fsem-hint', '语义掩码']].forEach(function(row) {
        const hint = document.getElementById(row[1]);
        const file = _pickedFiles[row[0]];
        if (!hint) return;
        if (!file) {
          hint.textContent = '';
          hint.classList.add('hidden');
          return;
        }
        hint.textContent = '已选' + row[2] + '：' + file.name;
        hint.classList.remove('hidden');
      });
      const box = document.getElementById('fimg-preview');
      const file = _pickedFiles.fimg;
      if (!box) return;
      if (!file) {
        box.innerHTML = '';
        box.classList.add('hidden');
        return;
      }
      box.innerHTML = '';
      const img = document.createElement('img');
      img.className = 'fimg-preview-thumb';
      img.alt = '原图预览';
      img.src = URL.createObjectURL(file);
      box.appendChild(img);
      box.classList.remove('hidden');
    }
    ['fimg', 'fgt', 'fsem'].forEach(function(inputId) {
      const el = document.getElementById(inputId);
      if (!el) return;
      el.addEventListener('change', function() {
        if (el.files && el.files[0]) _pickedFiles[inputId] = el.files[0];
        refreshFileHints();
      });
    });
    function syncFormMode() {
      const sem = document.getElementById('fwith_semantic').checked;
      document.getElementById('semantic-fields').classList.toggle('hidden', !sem);
      const btn = document.getElementById('fsubmit');
      if (btn) btn.textContent = sem ? '运行语义过滤' : '生成预测图';
    }
    function appendCommonFormFields(fd) {
      const fgt = pickedFile('fgt');
      if (fgt) fd.append('gt_mask', fgt);
      const fthv = document.getElementById('fth').value.trim();
      if (fthv !== '') fd.append('threshold', fthv);
      fd.append('vis_min_area_ratio', document.getElementById('fvmr').value || '0.0015');
      const pfv = document.getElementById('fpitch').value.trim();
      if (pfv !== '') fd.append('pixel_pitch_mm', pfv);
      if (document.getElementById('fnoah').checked) fd.append('no_area_histogram', '1');
      if (document.getElementById('fforce_tiled').checked) fd.append('force_tiled', '1');
      if (document.getElementById('fforce_whole').checked) fd.append('force_whole', '1');
      if (document.getElementById('fdual_pass').checked) fd.append('dual_pass_flip180', '1');
    }
    function renderPredictJsonToContainer(data, container) {
      const stats = data.stats || {};
      let stat = '';
      if (stats.rock_area_mean_mm2 != null && stats.rock_area_median_mm2 != null) {
        stat = '<p class="meta">平面面积(mm²)：均值=' + fmtNum(stats.rock_area_mean_mm2, 2)
          + '，中位数=' + fmtNum(stats.rock_area_median_mm2, 2)
          + (stats.pixel_pitch_mm != null ? '（假定像素边长 ' + esc(stats.pixel_pitch_mm) + ' mm）' : '') + '</p>';
      }
      stat += '<p class="meta">预测岩石数（过滤后）: ' + esc(stats.pred_n != null ? stats.pred_n : '?') + '</p>';
      stat += '<p class="meta">双次预测：' + (stats.dual_pass_flip180 ? '已启用' : '未启用') + '</p>';
      const tableHtml = renderShapeMetricsTable(stats.instance_shape_metrics || [], '逐实例形态指标', stats.pixel_pitch_mm);
      let ihvHtml = '';
      const ihvUid = 'ihv-predict-' + Date.now();
      const pm = data.preview_mime || {};
      if (data.slope_png_b64 && data.instance_label_png_b64) {
        ihvHtml = renderInstanceHoverViewerShell(ihvUid, '交互实例查看');
      }
      const imgHtml = data.slope_png_b64
        ? previewImageHtml(previewB64Src(data.slope_png_b64, pm.slope_png_b64 || 'jpeg'), '预测 slope 叠图', 'slope.png')
        : '';
      container.innerHTML = stat + tableHtml + ihvHtml + imgHtml;
      if (data.slope_png_b64 && data.instance_label_png_b64) {
        initInstanceHoverViewers(container, [{
          uid: ihvUid,
          overlayB64: data.slope_png_b64,
          labelB64: data.instance_label_png_b64,
          metrics: stats.instance_shape_metrics || [],
          pitch: stats.pixel_pitch_mm,
          previewMime: pm,
        }]);
      }
      initImagePreviews(container);
    }
    const ff = document.getElementById('ff');
    const ferr = document.getElementById('ferr');
    const fout = document.getElementById('fout');
    const fwithSemantic = document.getElementById('fwith_semantic');
    if (fwithSemantic) {
      fwithSemantic.addEventListener('change', syncFormMode);
      syncFormMode();
    }
    const fforceTiled = document.getElementById('fforce_tiled');
    const fforceWhole = document.getElementById('fforce_whole');
    if (fforceTiled && fforceWhole) {
      fforceTiled.addEventListener('change', function() {
        if (fforceTiled.checked) fforceWhole.checked = false;
      });
      fforceWhole.addEventListener('change', function() {
        if (fforceWhole.checked) fforceTiled.checked = false;
      });
    }
    if (ff) ff.addEventListener('submit', async (e) => {
      e.preventDefault();
      ferr.textContent = '';
      fout.innerHTML = '';
      const fimg = pickedFile('fimg');
      if (!fimg) { ferr.textContent = '请选择岩石原图'; return; }
      _pickedFiles.fimg = fimg;
      if (document.getElementById('fforce_tiled').checked && document.getElementById('fforce_whole').checked) {
        ferr.textContent = '强制分块与强制整图不能同时勾选';
        return;
      }
      const withSemantic = document.getElementById('fwith_semantic').checked;
      const fd = new FormData();
      fd.append('file', fimg);
      appendCommonFormFields(fd);
      const fbtn = ff.querySelector('button[type=submit]');
      const prevFbtn = fbtn ? fbtn.textContent : '';
      if (fbtn) { fbtn.disabled = true; fbtn.textContent = '处理中…（大图可能需要数分钟，请勿关闭页面）'; }
      try {
        if (!withSemantic) {
          fd.append('json_output', '1');
          const r = await fetch(API_BASE + '/predict', { method: 'POST', body: fd });
          if (!r.ok) {
            ferr.textContent = await r.text() || ('HTTP ' + r.status);
            return;
          }
          const ct = (r.headers.get('content-type') || '').toLowerCase();
          if (!ct.includes('application/json')) {
            ferr.textContent = '响应非 JSON';
            return;
          }
          renderPredictJsonToContainer(await r.json(), fout);
          return;
        }
        const fsem = pickedFile('fsem');
        if (fsem) {
          _pickedFiles.fsem = fsem;
          fd.append('semantic_mask', fsem);
        }
        fd.append('drop_ratio', document.getElementById('fdr').value || '0.2');
        const fullOutput = document.getElementById('ffull_output').checked;
        if (fullOutput) fd.append('full_output', '1');
        const r = await fetch(API_BASE + '/filter_predict', { method: 'POST', body: fd });
        const t = await r.text();
        if (!r.ok) {
          ferr.textContent = t || ('HTTP ' + r.status);
          return;
        }
        let data;
        try { data = JSON.parse(t); } catch (e2) {
          ferr.textContent = '响应非 JSON';
          return;
        }
        const rep = data.filter_report || {};
        const shapeInfo = extractFilterShapeMetrics(rep);
        const ihvUid = 'ihv-filter-' + Date.now();
        const pm = data.preview_mime || {};
        let html = renderFilterReport(rep, { summaryOnly: !fullOutput, withSemantic: true });
        if (data.filtered_slope_png_b64 && data.instance_label_png_b64) {
          html += renderInstanceHoverViewerShell(ihvUid, '交互实例查看（过滤后）');
        }
        const b64img = (b64, alt, fn, key) => b64
          ? previewImageHtml(
            previewB64Src(b64, pm[key] || (key === 'instance_label_png_b64' ? 'png' : 'jpeg')),
            alt,
            fn
          ) : '';
        if (fullOutput) {
          html += b64img(data.m2f_slope_png_b64, 'Mask2Former 实例叠图（过滤前）', 'm2f_slope.png', 'm2f_slope_png_b64');
        }
        html += b64img(data.filtered_slope_png_b64, '过滤后 slope 叠图', 'filtered_slope.png', 'filtered_slope_png_b64');
        if (fullOutput) {
          html += b64img(data.filtered_area_hist_png_b64, '过滤后面积直方图', 'filtered_area_hist.png', 'filtered_area_hist_png_b64');
          html += b64img(data.semantic_cnn_png_b64, 'CNN 语义预览', 'semantic_cnn.png', 'semantic_cnn_png_b64');
          html += b64img(data.instance_label_png_b64, '过滤后实例标签图', 'instance_filtered.png', 'instance_label_png_b64');
          html += renderShapeMetricsTable(
            shapeInfo.rows,
            '逐实例形态指标（过滤后）',
            shapeInfo.pitch
          );
        }
        fout.innerHTML = html;
        if (data.filtered_slope_png_b64 && data.instance_label_png_b64) {
          initInstanceHoverViewers(fout, [{
            uid: ihvUid,
            overlayB64: data.filtered_slope_png_b64,
            labelB64: data.instance_label_png_b64,
            metrics: shapeInfo.rows,
            pitch: shapeInfo.pitch,
            previewMime: pm,
          }]);
        }
        initImagePreviews(fout);
        if (fullOutput) bindReportDownload(fout);
      } catch (x) {
        ferr.textContent = String(x);
      } finally {
        refreshFileHints();
        if (fbtn) { fbtn.disabled = false; fbtn.textContent = prevFbtn; syncFormMode(); }
      }
    });
  </script>
</body>
</html>
"""


app = FastAPI(title="岩石 Mask2Former 可视化", lifespan=lifespan)

_BASE = web_base_path()
_router = APIRouter(prefix=_BASE) if _BASE else APIRouter()


@_router.get("/", response_class=HTMLResponse)
async def index() -> str:
    b = web_base_path()
    hint = (b + "/") if b else "/"
    th_def = float(_state.get("threshold") or 0.58)
    th_s = f"{th_def:g}"
    return (
        _INDEX.replace("__API_JSON__", json.dumps(b))
        .replace("__PATH_EXAMPLE__", hint)
        .replace("__THRESHOLD_DEFAULT__", th_s)
    )


@_router.get("/health")
async def health() -> dict:
    ok = bool(_state.get("model"))
    if not ok:
        return {"ok": False}
    return {
        "ok": True,
        "checkpoint": str(_state.get("checkpoint", "")),
        "device": str(_state.get("device", "")),
        "image_height": _state.get("image_height"),
        "image_width": _state.get("image_width"),
        "threshold": _state.get("threshold"),
        "edge_thickness": _state.get("edge_thickness"),
        "mask_close_px": _state.get("mask_close_px"),
        "contour_smooth_sigma": _state.get("contour_smooth_sigma"),
        "overlay_alpha": _state.get("overlay_alpha"),
        "vis_min_area_ratio": _state.get("vis_min_area_ratio"),
        "slope_hatch": _state.get("slope_hatch"),
        "annotate_label": _state.get("annotate_label"),
        "recall_iou_threshold": _state.get("recall_iou_threshold"),
        "no_auto_gt_mask": _state.get("no_auto_gt_mask"),
        "base_path": _BASE or "/",
        "pixel_pitch_mm": _state.get("pixel_pitch_mm"),
        "area_histogram": _state.get("area_histogram"),
    }


@_router.post("/predict")
async def predict(
    file: UploadFile = File(...),
    gt_mask: UploadFile | None = File(None),
    pixel_pitch_mm: str = Form(""),
    threshold: str = Form(""),
    vis_min_area_ratio: str = Form("0.0015"),
    no_area_histogram: str = Form(""),
    force_tiled: str = Form(""),
    force_whole: str = Form(""),
    dual_pass_flip180: str = Form(""),
    json_output: str = Form(""),
) -> Response:
    if not _state.get("model"):
        raise HTTPException(
            503,
            "模型未加载：在项目根下放置 out_mask2former/checkpoint-*（含 config.json），"
            "或设置环境变量 ROCK_CHECKPOINT 后重启服务。",
        )

    raw = await file.read()
    if len(raw) == 0:
        raise HTTPException(400, "上传文件为空")
    if len(raw) > 25 * 1024 * 1024:
        raise HTTPException(400, "图片过大（>25MB）")

    ct = (file.content_type or "").lower()
    if not ct.startswith("image/") and not _sniff_image_magic(raw[:64]):
        raise HTTPException(
            400,
            "无法识别为图片：请直接选磁盘上的 .jpg/.png 原文件；"
            "部分软件会以非 image/* 类型上传，若仍失败请换浏览器或压缩包内再选图。",
        )

    client_name = _safe_client_filename(file.filename, "upload.jpg")
    tmp_root = tempfile.mkdtemp(prefix="rockweb_val_")
    try:
        root = Path(tmp_root)
        val_dir = root / "val_images"
        val_dir.mkdir(parents=True)
        img_path = val_dir / client_name
        img_path.write_bytes(raw)

        try:
            image = Image.open(img_path)
            image.load()
        except OSError as e:
            raise HTTPException(400, "无法解析为图片") from e

        gt_val_mask_str = ""
        if gt_mask is not None and (gt_mask.filename or "").strip():
            gct = (gt_mask.content_type or "").lower()
            if not (
                gct.startswith("image/")
                or gct in ("application/octet-stream", "application/x-png")
            ):
                raise HTTPException(400, "GT 掩码请上传图片或二进制流")
            gt_raw = await gt_mask.read()
            if len(gt_raw) > 25 * 1024 * 1024:
                raise HTTPException(400, "GT 掩码过大（>25MB）")
            masks_dir = root / "masks"
            masks_dir.mkdir(parents=True)
            stem = img_path.stem
            gt_name = _safe_client_filename(gt_mask.filename, f"{stem}.png")
            gt_path = masks_dir / gt_name
            if Path(gt_name).stem != stem:
                ext = Path(gt_name).suffix or ".png"
                gt_path = masks_dir / f"{stem}{ext}"
            gt_path.write_bytes(gt_raw)
            gt_val_mask_str = str(gt_path.resolve())

        pitch_arg = _parse_pixel_pitch_mm_form(
            pixel_pitch_mm,
            float(_state.get("pixel_pitch_mm") or 0.0),
        )
        th = _parse_threshold_form(threshold, float(_state.get("threshold") or 0.58))
        try:
            vmr = float((vis_min_area_ratio or "0.0015").strip().replace(",", ".") or 0.0015)
        except ValueError:
            raise HTTPException(400, "vis_min_area_ratio 须为数字") from None
        ft, fw = _parse_force_route_forms(force_tiled, force_whole)
        dual_pass = _env_truthy(dual_pass_flip180)
        web_state = dict(_state)
        web_state["threshold"] = th
        web_state["pixel_pitch_mm"] = pitch_arg
        web_state["vis_min_area_ratio"] = vmr
        web_state["area_histogram"] = not _env_truthy(no_area_histogram)
        web_state["force_tiled"] = ft
        web_state["force_whole"] = fw
        web_state["dual_pass_flip180"] = dual_pass
        cfg = predict_run_config_from_web_state(web_state)
        cfg.gt_val_mask = gt_val_mask_str
        route, vis, meta, _label_hw, _rgb_orig = run_routed_predict(
            image,
            cfg,
            source_image_path=img_path,
        )
        meta = dict(meta)
        meta["predict_mode"] = route.mode
        meta["route_reason"] = route.reason
        meta["tiled"] = route.mode == "tiled"

        logger.info(
            "predict ok: mode=%s pred_n=%d bytes=%d ctype=%r fname=%r",
            route.mode,
            int(meta.get("pred_n", 0)),
            len(raw),
            file.content_type,
            file.filename,
        )

        buf = io.BytesIO()
        Image.fromarray(vis).save(buf, format="PNG")
        slope_png = buf.getvalue()

        want_json = json_output.strip().lower() in ("1", "true", "yes", "on")
        if want_json:
            stats = {
                "pred_n": int(meta.get("pred_n", 0)),
                "predict_mode": meta.get("predict_mode"),
                "tiled": meta.get("tiled"),
                "route_reason": meta.get("route_reason"),
                "tile_count": meta.get("tile_count"),
                "instances_fused": meta.get("instances_fused"),
                "pixel_pitch_mm": meta.get("pixel_pitch_mm"),
                "rock_areas_mm2": meta.get("rock_areas_mm2") or [],
                "rock_area_mean_mm2": meta.get("rock_area_mean_mm2"),
                "rock_area_median_mm2": meta.get("rock_area_median_mm2"),
                "instance_shape_metrics": meta.get("instance_shape_metrics") or [],
                "dual_pass_flip180": meta.get("dual_pass_flip180"),
            }
            label_png = meta.get("instance_label_png")
            payload = _apply_web_preview_payload(
                {
                    "slope_png_b64": base64.b64encode(slope_png).decode("ascii"),
                    "instance_label_png_b64": base64.b64encode(label_png).decode("ascii")
                    if label_png
                    else None,
                    "stats": stats,
                }
            )
            return JSONResponse(content=payload)

        headers: dict[str, str] = {
            "X-Pred-Rock-Count": str(int(meta.get("pred_n", 0))),
            "X-Predict-Mode": str(meta.get("predict_mode") or "whole"),
        }
        if meta.get("tiled"):
            headers["X-Tiled"] = "1"
            if meta.get("tile_count") is not None:
                headers["X-Tile-Count"] = str(int(meta["tile_count"]))
        if meta.get("rock_area_mean_mm2") is not None and meta.get("rock_area_median_mm2") is not None:
            headers["X-Rock-Area-Mean-Mm2"] = f"{float(meta['rock_area_mean_mm2']):.6f}"
            headers["X-Rock-Area-Median-Mm2"] = f"{float(meta['rock_area_median_mm2']):.6f}"
        if meta.get("pixel_pitch_mm") is not None:
            headers["X-Rock-Pixel-Pitch-Mm"] = f"{float(meta['pixel_pitch_mm']):.6f}"

        return Response(
            content=slope_png,
            media_type="image/png",
            headers=headers,
        )
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


@_router.post("/filter_predict")
async def filter_predict_api(
    file: UploadFile = File(...),
    semantic_mask: UploadFile | None = File(None),
    threshold: str = Form(""),
    drop_ratio: str = Form("0.2"),
    vis_min_area_ratio: str = Form("0.0015"),
    pixel_pitch_mm: str = Form(""),
    no_area_histogram: str = Form(""),
    full_output: str = Form(""),
    force_tiled: str = Form(""),
    force_whole: str = Form(""),
    dual_pass_flip180: str = Form(""),
) -> JSONResponse:
    """与 filter_instances_by_semantic 主流程一致，返回 JSON（含 base64 图像与 filter_report）。"""
    if not _state.get("model"):
        raise HTTPException(
            503,
            "模型未加载：在项目根下放置 out_mask2former/checkpoint-*（含 config.json），"
            "或设置环境变量 ROCK_CHECKPOINT 后重启服务。",
        )

    raw = await file.read()
    if len(raw) == 0:
        raise HTTPException(400, "上传文件为空")
    if len(raw) > 25 * 1024 * 1024:
        raise HTTPException(400, "图片过大（>25MB）")

    ct = (file.content_type or "").lower()
    if not ct.startswith("image/") and not _sniff_image_magic(raw[:64]):
        raise HTTPException(
            400,
            "无法识别为图片：请直接选磁盘上的 .jpg/.png 原文件；"
            "部分软件会以非 image/* 类型上传，若仍失败请换浏览器或压缩包内再选图。",
        )

    try:
        image = ImageOps.exif_transpose(Image.open(io.BytesIO(raw)).convert("RGB"))
        image.load()
    except OSError as e:
        raise HTTPException(400, "无法解析为图片") from e

    sem_pil: Image.Image | None = None
    if semantic_mask is not None and (semantic_mask.filename or "").strip():
        sraw = await semantic_mask.read()
        if len(sraw) > 25 * 1024 * 1024:
            raise HTTPException(400, "语义掩码过大（>25MB）")
        s_ct = (semantic_mask.content_type or "").lower()
        if not s_ct.startswith("image/") and not _sniff_image_magic(sraw[:64]):
            raise HTTPException(400, "语义掩码无法识别为图片")
        try:
            sem_pil = Image.open(io.BytesIO(sraw))
            sem_pil.load()
        except OSError as e:
            raise HTTPException(400, "无法解析语义掩码为图片") from e

    th = _parse_threshold_form(threshold, float(_state.get("threshold") or 0.58))
    try:
        dr = float((drop_ratio or "0.2").strip().replace(",", ".") or 0.2)
    except ValueError:
        raise HTTPException(400, "drop_ratio 须为数字") from None
    try:
        vmr = float((vis_min_area_ratio or "0.0015").strip().replace(",", ".") or 0.0015)
    except ValueError:
        raise HTTPException(400, "vis_min_area_ratio 须为数字") from None

    pitch_parsed = _parse_pixel_pitch_mm_form(
        pixel_pitch_mm,
        float(_state.get("pixel_pitch_mm") or 0.0),
    )
    pitch_for_filter = float(pitch_parsed) if pitch_parsed is not None else 0.0

    sem_w = Path(os.environ.get("ROCK_SEMANTIC_WEIGHTS", str(_default_semantic_weights()))).expanduser()
    web_full = _env_truthy(full_output)
    ft, fw = _parse_force_route_forms(force_tiled, force_whole)
    dual_pass = _env_truthy(dual_pass_flip180)

    try:
        payload = run_semantic_filter_for_web(
            image,
            checkpoint=_state["checkpoint"],
            semantic_image=sem_pil,
            drop_ratio=dr,
            vis_min_area_ratio=vmr,
            pixel_pitch_mm=pitch_for_filter,
            area_histogram=web_full and not _env_truthy(no_area_histogram),
            device=_state["device"],
            image_height=int(_state["image_height"]),
            image_width=int(_state["image_width"]),
            threshold=th,
            slope_edge_thickness=int(_state["edge_thickness"]),
            slope_mask_close_px=int(_state["mask_close_px"]),
            slope_contour_smooth_sigma=float(_state["contour_smooth_sigma"]),
            slope_hatch=bool(_state["slope_hatch"]),
            slope_overlay_alpha=float(_state["overlay_alpha"]),
            slope_annotate_label=bool(_state["annotate_label"]),
            semantic_weights=sem_w,
            save_cnn_semantic_preview=web_full,
            web_full_output=web_full,
            semantic_device=str(_state.get("device", "cpu")),
            model=_state.get("model"),
            image_processor=_state.get("image_processor"),
            tile_size=int(_state.get("tile_size", 1024)),
            stride=int(_state.get("stride", 512)),
            merge_iou=float(_state.get("merge_iou", 0.2)),
            split_disjoint=bool(_state.get("split_disjoint", True)),
            force_tiled=ft,
            force_whole=fw,
            dual_pass_flip180=dual_pass,
        )
    except FileNotFoundError as e:
        raise HTTPException(400, str(e)) from e
    except HTTPException:
        raise
    except Exception as e:  # noqa: BLE001
        logger.exception("filter_predict 失败")
        raise HTTPException(500, f"语义过滤失败: {e!s}") from e

    rep = payload.get("filter_report") or {}
    logger.info(
        "filter_predict ok fname=%r drop_ratio=%s kept_count=%s",
        file.filename,
        dr,
        rep.get("kept_count"),
    )

    safe = _json_safe_meta(payload)
    rep = safe.get("filter_report")
    if isinstance(rep, dict):
        safe["filter_report"] = _web_filter_report_payload(rep, full=web_full)
    if not web_full:
        safe.pop("predict_meta", None)
    return JSONResponse(content=_apply_web_preview_payload(safe))


app.include_router(_router)


if _BASE:

    @app.get("/", include_in_schema=False)
    async def _root_redirect() -> RedirectResponse:
        return RedirectResponse(url=_BASE + "/", status_code=307)
