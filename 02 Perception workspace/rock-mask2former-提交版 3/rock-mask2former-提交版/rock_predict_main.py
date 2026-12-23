#!/usr/bin/env python3
"""
岩石实例分割 — 统一预测入口。

依据输入图像尺寸与可选强制开关，自动选择：
  • whole  → rock_mask2former.run_predict_visualization（整图一次推理）
  • tiled  → rock_mask2former_tiled.run_tiled_predict_visualization（大图分块 + 合并）

默认判据：max(宽, 高) > tile_size（默认 1024），或长边 ≥ tile_min_side（默认 768）时使用分块；
不足 1024 的图会自动缩小块尺寸（约 2×2 重叠），提高检出率。

用法:
  python rock_predict_main.py predict --image pictures/4321.png
  python rock_predict_main.py predict --image val_images/578.jpg
  python rock_predict_main.py predict --image val_images/578.jpg --checkpoint out_mask2former_q180_v2/checkpoint-4930
  python rock_predict_main.py predict --image pictures/2424.png --vis_min_area_ratio 0.0015 --merge_iou 0.2
  python rock_predict_main.py predict --image big.jpg --force_whole
  python rock_predict_main.py predict --image small.jpg --force_tiled
  python rock_predict_main.py predict --image pictures/4321.png --with_semantic --drop_ratio 0.2
  python rock_predict_main.py validate
  python rock_predict_main.py validate --checkpoint out_mask2former_q180/checkpoint-2470 --limit 5
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import logging
import shutil
import tempfile
import uuid
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

import numpy as np

from PIL import Image, ImageOps

from filter_instances_by_semantic import (
    _default_semantic_weights,
    _json_safe_meta,
    emit_semantic_filtered_products,
    process_from_instance_label,
    semantic_filter_label_only,
)
from rock_mask2former import (
    _log_predict_save_result,
    resolve_predict_device,
    run_predict_pipeline,
)
from rock_mask2former_tiled import (
    _save_label_image,
    _save_rgb_image,
    resolve_tiled_output_paths,
    run_tiled_predict_visualization,
)

logger = logging.getLogger(__name__)

PredictMode = Literal["whole", "tiled"]
_SECOND = Path(__file__).resolve().parent
# 默认实例分割权重（180 query，从 checkpoint-4930 扩训）
WORKING_CHECKPOINT = _SECOND / "out_mask2former_q180_v2" / "checkpoint-4930"
LEGACY_CHECKPOINT_100Q = _SECOND / "out_mask2former_new" / "checkpoint-4930"


@dataclass(frozen=True)
class PredictRoute:
    mode: PredictMode
    width: int
    height: int
    reason: str


def _parse_checkpoint_step(name: str) -> int:
    if not name.startswith("checkpoint-"):
        return -1
    tail = name[len("checkpoint-") :]
    try:
        return int(tail)
    except ValueError:
        return -1


def default_checkpoint(root: Path | None = None) -> Path | None:
    root = root or _SECOND
    search_order = (
        "out_mask2former_q180_v2",
        "out_mask2former_new",
        "out_mask2former",
        "out_mask2former_q180",
    )
    for sub in search_order:
        base = root / sub
        if not base.is_dir():
            continue
        best: tuple[int, Path] | None = None
        for p in base.glob("checkpoint-*"):
            if not p.is_dir() or not (p / "config.json").is_file():
                continue
            step = _parse_checkpoint_step(p.name)
            if best is None or step > best[0]:
                best = (step, p)
        if best is not None:
            return best[1]
        if (base / "config.json").is_file() and (base / "model.safetensors").is_file():
            return base
    return None


def resolve_predict_route(
    width: int,
    height: int,
    *,
    tile_size: int = 1024,
    tile_min_side: int = 768,
    force_tiled: bool = False,
    force_whole: bool = False,
) -> PredictRoute:
    """
    决定走整图还是分块预测。

    判据（按优先级）:
      1. force_whole  → whole
      2. force_tiled  → tiled
      3. max(宽,高) > tile_size → tiled（标准大图分块）
      4. max(宽,高) ≥ tile_min_side → tiled（略小于 tile_size，自适应缩小块）
      5. 否则         → whole
    """
    if force_whole and force_tiled:
        raise ValueError("force_whole 与 force_tiled 不能同时指定")
    w, h = int(width), int(height)
    long_side = max(w, h)
    ts = int(tile_size)
    tmin = int(tile_min_side)
    if force_whole:
        return PredictRoute("whole", w, h, "用户指定 --force_whole")
    if force_tiled:
        return PredictRoute("tiled", w, h, "用户指定 --force_tiled")
    if long_side > ts:
        return PredictRoute(
            "tiled",
            w,
            h,
            f"长边 {long_side}px > tile_size={ts}，使用分块预测",
        )
    if tmin > 0 and long_side >= tmin:
        return PredictRoute(
            "tiled",
            w,
            h,
            f"长边 {long_side}px ≥ tile_min_side={tmin}（≤ tile_size={ts}，自适应分块）",
        )
    return PredictRoute(
        "whole",
        w,
        h,
        f"长边 {long_side}px < tile_min_side={tmin}，使用整图预测",
    )


def _apply_legacy_predict_arg_defaults(args: argparse.Namespace) -> None:
    """兼容 rock_mask2former.py predict 子命令传入的 Namespace。"""
    defaults: dict[str, Any] = {
        "tile_size": 1024,
        "tile_min_side": 768,
        "stride": 512,
        "merge_iou": 0.2,
        "drop_nested_inside_ratio": 0.9,
        "no_drop_nested": False,
        "force_tiled": False,
        "force_whole": False,
        "out_dir": "",
        "out_format": "png",
        "label_out": "",
        "label_format": "png",
        "report_out": "",
        "no_label": False,
        "no_report": False,
        "with_semantic": False,
        "semantic": "",
        "semantic_weights": str(_default_semantic_weights()),
        "semantic_device": "",
        "semantic_img_size": 384,
        "semantic_prob_threshold": 0.5,
        "semantic_no_tta": False,
        "semantic_no_morph": False,
        "semantic_morph_kernel": 3,
        "semantic_morph_open_iters": 1,
        "semantic_morph_close_iters": 2,
        "no_save_cnn_semantic": False,
        "semantic_out_dir": "predict_vis/instance_semantic_filtered",
        "sem_fg_threshold": 127,
        "drop_ratio": 0.2,
        "resize_instance_to_semantic": False,
        "resize_semantic_to_instance": False,
        "no_filtered_slope": False,
    }
    for key, val in defaults.items():
        if not hasattr(args, key):
            setattr(args, key, val)


def _maybe_ask_pixel_pitch(args: argparse.Namespace) -> None:
    if not getattr(args, "ask_pixel_pitch", False):
        return
    default_val = 1.0 if float(getattr(args, "pixel_pitch_mm", 0) or 0) <= 0 else float(args.pixel_pitch_mm)
    while True:
        s = input(
            f"单个正方形像素边长（毫米）[默认 {default_val}，直接回车使用默认]: ",
        ).strip().replace(",", ".")
        if not s:
            args.pixel_pitch_mm = default_val
            break
        try:
            args.pixel_pitch_mm = float(s)
        except ValueError:
            print("请输入数字，例如 0.5 或 1.2")
            continue
    logger.info("交互输入像素边长: %.6g mm", float(args.pixel_pitch_mm))


def predict_run_config_from_args(args: argparse.Namespace, checkpoint: Path) -> PredictRunConfig:
    return PredictRunConfig(
        checkpoint=checkpoint,
        device=args.device,
        image_height=args.image_height,
        image_width=args.image_width,
        threshold=args.threshold,
        vis_min_area_ratio=args.vis_min_area_ratio,
        tile_size=args.tile_size,
        stride=args.stride,
        tile_min_side=int(getattr(args, "tile_min_side", 768)),
        merge_iou=args.merge_iou,
        drop_nested_inside_ratio=0.0
        if getattr(args, "no_drop_nested", False)
        else float(getattr(args, "drop_nested_inside_ratio", 0.9)),
        split_disjoint=not args.no_split_disjoint,
        edge_thickness=args.edge_thickness,
        mask_close_px=args.mask_close_px,
        contour_smooth_sigma=args.contour_smooth_sigma,
        slope_hatch=not args.no_slope_hatch,
        overlay_alpha=args.overlay_alpha,
        annotate_label=not args.no_count_label,
        pixel_pitch_mm=None if args.pixel_pitch_mm <= 0 else float(args.pixel_pitch_mm),
        area_histogram=not args.no_area_histogram,
        gt_val_mask=(getattr(args, "gt_val_mask", "") or ""),
        no_auto_gt_mask=getattr(args, "no_auto_gt_mask", False),
        recall_iou_threshold=args.recall_iou_threshold,
        force_tiled=args.force_tiled,
        force_whole=args.force_whole,
        dual_pass_flip180=getattr(args, "dual_pass_flip180", False),
        dual_pass_merge_iou=float(getattr(args, "dual_pass_merge_iou", 0.5)),
        dual_pass_merge_iomin=float(getattr(args, "dual_pass_merge_iomin", 0.4)),
        model=getattr(args, "model", None),
        image_processor=getattr(args, "image_processor", None),
    )


def route_from_image(
    image: Image.Image,
    *,
    tile_size: int = 1024,
    tile_min_side: int = 768,
    force_tiled: bool = False,
    force_whole: bool = False,
) -> PredictRoute:
    image = ImageOps.exif_transpose(image.convert("RGB"))
    w, h = image.size
    return resolve_predict_route(
        w,
        h,
        tile_size=tile_size,
        tile_min_side=tile_min_side,
        force_tiled=force_tiled,
        force_whole=force_whole,
    )


@dataclass
class PredictRunConfig:
    checkpoint: str | Path
    device: str = "cuda"
    image_height: int = 512
    image_width: int = 512
    threshold: float = 0.58
    vis_min_area_ratio: float = 0.0
    tile_size: int = 1024
    tile_min_side: int = 768
    stride: int = 512
    merge_iou: float = 0.2
    drop_nested_inside_ratio: float = 0.9
    split_disjoint: bool = True
    edge_thickness: int = 0
    mask_close_px: int = 0
    contour_smooth_sigma: float = 0.0
    slope_hatch: bool = True
    overlay_alpha: float = 0.55
    annotate_label: bool = True
    pixel_pitch_mm: float | None = None
    area_histogram: bool = True
    gt_val_mask: str = ""
    no_auto_gt_mask: bool = False
    recall_iou_threshold: float = 0.5
    force_tiled: bool = False
    force_whole: bool = False
    dual_pass_flip180: bool = False
    dual_pass_merge_iou: float = 0.5
    dual_pass_merge_iomin: float = 0.4
    model: Any = None
    image_processor: Any = None


@dataclass
class SemanticFilterConfig:
    semantic_file: Path | None = None
    semantic_weights: Path = _default_semantic_weights()
    semantic_device: str = ""
    semantic_img_size: int = 384
    semantic_prob_threshold: float = 0.5
    semantic_use_tta: bool = True
    semantic_no_morph: bool = False
    semantic_morph_kernel: int = 3
    semantic_morph_open_iters: int = 1
    semantic_morph_close_iters: int = 2
    save_cnn_semantic_preview: bool = True
    sem_threshold: int = 127
    drop_ratio: float = 0.2
    resize_instance_to_semantic: bool = False
    resize_semantic_to_instance: bool = False
    out_dir: Path = _SECOND / "predict_vis" / "instance_semantic_filtered"
    save_filtered_slope: bool = True
    slope_edge_thickness: int = 0
    slope_mask_close_px: int = 0
    slope_contour_smooth_sigma: float = 0.0
    slope_hatch: bool = True
    slope_overlay_alpha: float = 0.55
    slope_annotate_label: bool = True
    pixel_pitch_mm: float = 1.0
    area_histogram: bool = True


def add_semantic_core_arguments(parser: argparse.ArgumentParser, *, include_with_semantic: bool = True) -> None:
    if include_with_semantic:
        parser.add_argument(
            "--with_semantic",
            action="store_true",
            help="预测完成后继续做语义过滤（复用本次实例标签，大图走分块时不会重复整图 Mask2Former）",
        )
    parser.add_argument(
        "--semantic",
        type=str,
        default="",
        help="语义二值掩码；留空则用「语义识别」CNN（--semantic_weights）",
    )
    parser.add_argument(
        "--semantic_weights",
        type=str,
        default=str(_default_semantic_weights()),
        help="CNN 权重路径（默认：../语义识别/best.pth）",
    )
    parser.add_argument("--semantic_device", type=str, default="")
    parser.add_argument("--semantic_img_size", type=int, default=384)
    parser.add_argument("--semantic_prob_threshold", type=float, default=0.5)
    parser.add_argument("--semantic_no_tta", action="store_true")
    parser.add_argument("--semantic_no_morph", action="store_true")
    parser.add_argument("--semantic_morph_kernel", type=int, default=3)
    parser.add_argument("--semantic_morph_open_iters", type=int, default=1)
    parser.add_argument("--semantic_morph_close_iters", type=int, default=2)
    parser.add_argument(
        "--no_save_cnn_semantic",
        action="store_true",
        help="CNN 语义模式下不写 {stem}_semantic_cnn.png",
    )
    parser.add_argument(
        "--semantic_out_dir",
        type=str,
        default="predict_vis/instance_semantic_filtered",
        help="语义过滤输出目录",
    )
    parser.add_argument("--sem_fg_threshold", type=int, default=127, help="语义图 > 此值视为岩石前景")
    parser.add_argument(
        "--drop_ratio",
        type=float,
        default=0.2,
        help="实例落在语义背景上的比例≥此值则丢弃（默认 0.2）",
    )
    parser.add_argument("--resize_instance_to_semantic", action="store_true")
    parser.add_argument("--resize_semantic_to_instance", action="store_true")


def add_semantic_slope_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--no_filtered_slope",
        action="store_true",
        help="语义过滤后不写 filtered_slope 图",
    )
    parser.add_argument("--slope_edge_thickness", type=int, default=0, help="语义 slope 线宽，0=自动")
    parser.add_argument("--slope_mask_close_px", type=int, default=0)
    parser.add_argument("--slope_contour_smooth_sigma", type=float, default=0.0)
    parser.add_argument("--no_slope_hatch", action="store_true", help="语义 filtered_slope 关闭斜线")
    parser.add_argument("--slope_overlay_alpha", type=float, default=0.55)
    parser.add_argument("--no_slope_count_label", action="store_true", help="语义 slope 不标块数")


def semantic_filter_config_from_args(
    args: argparse.Namespace,
    *,
    use_predict_viz_flags: bool = False,
) -> SemanticFilterConfig:
    sem_path = (getattr(args, "semantic", "") or "").strip()
    return SemanticFilterConfig(
        semantic_file=Path(sem_path).expanduser() if sem_path else None,
        semantic_weights=Path(args.semantic_weights).expanduser(),
        semantic_device=(args.semantic_device or "").strip(),
        semantic_img_size=int(args.semantic_img_size),
        semantic_prob_threshold=float(args.semantic_prob_threshold),
        semantic_use_tta=not args.semantic_no_tta,
        semantic_no_morph=args.semantic_no_morph,
        semantic_morph_kernel=int(args.semantic_morph_kernel),
        semantic_morph_open_iters=int(args.semantic_morph_open_iters),
        semantic_morph_close_iters=int(args.semantic_morph_close_iters),
        save_cnn_semantic_preview=not args.no_save_cnn_semantic,
        sem_threshold=int(args.sem_fg_threshold),
        drop_ratio=float(args.drop_ratio),
        resize_instance_to_semantic=args.resize_instance_to_semantic,
        resize_semantic_to_instance=args.resize_semantic_to_instance,
        out_dir=Path(args.semantic_out_dir).expanduser(),
        save_filtered_slope=not getattr(args, "no_filtered_slope", False),
        slope_edge_thickness=(
            int(args.edge_thickness)
            if use_predict_viz_flags
            else int(getattr(args, "slope_edge_thickness", 0))
        ),
        slope_mask_close_px=(
            int(args.mask_close_px)
            if use_predict_viz_flags
            else int(getattr(args, "slope_mask_close_px", 0))
        ),
        slope_contour_smooth_sigma=(
            float(args.contour_smooth_sigma)
            if use_predict_viz_flags
            else float(getattr(args, "slope_contour_smooth_sigma", 0.0))
        ),
        slope_hatch=not args.no_slope_hatch,
        slope_overlay_alpha=(
            float(args.overlay_alpha)
            if use_predict_viz_flags
            else float(getattr(args, "slope_overlay_alpha", 0.55))
        ),
        slope_annotate_label=(
            not args.no_count_label
            if use_predict_viz_flags
            else not getattr(args, "no_slope_count_label", False)
        ),
        pixel_pitch_mm=float(getattr(args, "pixel_pitch_mm", 1.0) or 0.0),
        area_histogram=not getattr(args, "no_area_histogram", False),
    )


def _load_rgb_uint8_from_path(image_path: Path) -> np.ndarray:
    pil = ImageOps.exif_transpose(Image.open(image_path).convert("RGB"))
    return np.asarray(pil, dtype=np.uint8)


def run_semantic_filter_after_predict(
    image_path: Path,
    inst_label: Any,
    rgb_orig: Any,
    predict_meta: dict[str, Any],
    sem_cfg: SemanticFilterConfig,
) -> dict[str, Any]:
    m2f_meta = _json_safe_meta(
        {
            **predict_meta,
            "predict_mode": predict_meta.get("predict_mode"),
            "route_reason": predict_meta.get("route_reason"),
        }
    )
    return process_from_instance_label(
        image_path,
        inst_label,
        rgb_orig,
        sem_cfg.semantic_file,
        sem_cfg.out_dir,
        sem_threshold=sem_cfg.sem_threshold,
        drop_ratio=sem_cfg.drop_ratio,
        resize_instance_to_semantic=sem_cfg.resize_instance_to_semantic,
        resize_semantic_to_instance=sem_cfg.resize_semantic_to_instance,
        save_filtered_slope=sem_cfg.save_filtered_slope,
        slope_edge_thickness=sem_cfg.slope_edge_thickness,
        slope_mask_close_px=sem_cfg.slope_mask_close_px,
        slope_contour_smooth_sigma=sem_cfg.slope_contour_smooth_sigma,
        slope_hatch=sem_cfg.slope_hatch,
        slope_overlay_alpha=sem_cfg.slope_overlay_alpha,
        slope_annotate_label=sem_cfg.slope_annotate_label,
        semantic_weights=sem_cfg.semantic_weights,
        semantic_device=sem_cfg.semantic_device or None,
        semantic_img_size=sem_cfg.semantic_img_size,
        semantic_prob_threshold=sem_cfg.semantic_prob_threshold,
        semantic_use_tta=sem_cfg.semantic_use_tta,
        semantic_no_morph=sem_cfg.semantic_no_morph,
        semantic_morph_kernel=sem_cfg.semantic_morph_kernel,
        semantic_morph_open_iters=sem_cfg.semantic_morph_open_iters,
        semantic_morph_close_iters=sem_cfg.semantic_morph_close_iters,
        save_cnn_semantic_preview=sem_cfg.save_cnn_semantic_preview,
        pixel_pitch_mm=sem_cfg.pixel_pitch_mm,
        area_histogram=sem_cfg.area_histogram,
        mask2former_meta=m2f_meta,
    )


def _run_routed_predict_once(
    img: Image.Image,
    cfg: PredictRunConfig,
    *,
    source_image_path: Path | str | None = None,
) -> tuple[PredictRoute, Any, dict[str, Any], Any | None, Any | None]:
    """单次路由预测（原图或已旋转图像）。"""
    route = route_from_image(
        img,
        tile_size=cfg.tile_size,
        tile_min_side=cfg.tile_min_side,
        force_tiled=cfg.force_tiled,
        force_whole=cfg.force_whole,
    )
    logger.info(
        "预测路由: mode=%s (%dx%d) — %s",
        route.mode,
        route.width,
        route.height,
        route.reason,
    )

    dev = resolve_predict_device(cfg.device)

    if route.mode == "tiled":
        vis, label_hw, meta = run_tiled_predict_visualization(
            img,
            checkpoint=cfg.checkpoint,
            device=dev,
            image_height=cfg.image_height,
            image_width=cfg.image_width,
            threshold=cfg.threshold,
            tile_size=cfg.tile_size,
            stride=cfg.stride,
            merge_iou=cfg.merge_iou,
            drop_nested_inside_ratio=cfg.drop_nested_inside_ratio,
            split_disjoint=cfg.split_disjoint,
            force_tiling=True,
            edge_thickness=cfg.edge_thickness,
            mask_close_px=cfg.mask_close_px,
            contour_smooth_sigma=cfg.contour_smooth_sigma,
            slope_hatch=cfg.slope_hatch,
            overlay_alpha=cfg.overlay_alpha,
            vis_min_area_ratio=cfg.vis_min_area_ratio,
            annotate_label=cfg.annotate_label,
            pixel_pitch_mm=cfg.pixel_pitch_mm,
            area_histogram=cfg.area_histogram,
        )
        meta = dict(meta)
        meta["predict_mode"] = "tiled"
        meta["route_reason"] = route.reason
        rgb_orig = meta.get("rgb_orig")
        if rgb_orig is None:
            rgb_orig = np.asarray(img, dtype=np.uint8)
        return route, vis, meta, label_hw, rgb_orig

    pipe = run_predict_pipeline(
        img,
        checkpoint=cfg.checkpoint,
        model=cfg.model,
        image_processor=cfg.image_processor,
        device=dev,
        image_height=cfg.image_height,
        image_width=cfg.image_width,
        threshold=cfg.threshold,
        edge_thickness=cfg.edge_thickness,
        mask_close_px=cfg.mask_close_px,
        contour_smooth_sigma=cfg.contour_smooth_sigma,
        slope_hatch=cfg.slope_hatch,
        overlay_alpha=cfg.overlay_alpha,
        vis_min_area_ratio=cfg.vis_min_area_ratio,
        split_disjoint=cfg.split_disjoint,
        annotate_label=cfg.annotate_label,
        source_image_path=source_image_path,
        gt_val_mask=cfg.gt_val_mask,
        no_auto_gt_mask=cfg.no_auto_gt_mask,
        recall_iou_threshold=cfg.recall_iou_threshold,
        pixel_pitch_mm=cfg.pixel_pitch_mm,
        area_histogram=cfg.area_histogram,
    )
    meta = dict(pipe.meta)
    meta["predict_mode"] = "whole"
    meta["route_reason"] = route.reason
    meta["tiled"] = False
    meta["checkpoint"] = str(Path(cfg.checkpoint).resolve())
    return route, pipe.vis, meta, pipe.label_hw, pipe.rgb_orig


def _cfg_single_pass(cfg: PredictRunConfig) -> PredictRunConfig:
    """双次预测各分支单独跑全流程时关闭 dual_pass，避免递归。"""
    return replace(cfg, dual_pass_flip180=False)


def _finalize_dual_pass_merge(
    rgb_orig: np.ndarray,
    label_hw: np.ndarray,
    cfg: PredictRunConfig,
    meta1: dict[str, Any],
    meta2: dict[str, Any],
    merge_info: dict[str, Any],
) -> tuple[Any, dict[str, Any]]:
    """两次分支均完成各自过滤后，仅合并掩码并生成原图坐标系下的 vis / meta。"""
    from rock_mask2former import (
        _instance_count_from_label_hw,
        instance_label_map_to_png_bytes,
        instance_shape_metrics_from_label_map,
        rock_area_statistics_from_label_map,
        run_visualize_from_instance_label_map,
    )

    vis = run_visualize_from_instance_label_map(
        rgb_orig,
        label_hw,
        edge_thickness=cfg.edge_thickness,
        mask_close_px=cfg.mask_close_px,
        contour_smooth_sigma=cfg.contour_smooth_sigma,
        slope_hatch=cfg.slope_hatch,
        overlay_alpha=cfg.overlay_alpha,
        annotate_label=cfg.annotate_label,
    )
    meta = dict(meta1)
    meta["dual_pass_flip180"] = True
    meta["dual_pass_merge_after_full_pipeline"] = True
    meta["pred_n"] = _instance_count_from_label_hw(label_hw) if label_hw is not None else 0
    meta["dual_pass_rotated_predict_mode"] = meta2.get("predict_mode")
    meta["instance_label_png"] = instance_label_map_to_png_bytes(label_hw)
    pitch_for_shape = (
        float(cfg.pixel_pitch_mm) if cfg.pixel_pitch_mm and float(cfg.pixel_pitch_mm) > 0 else None
    )
    meta["instance_shape_metrics"] = instance_shape_metrics_from_label_map(
        label_hw,
        pitch_for_shape,
    )
    if pitch_for_shape is not None:
        area_stats = rock_area_statistics_from_label_map(
            label_hw,
            pitch_for_shape,
            area_histogram=False,
        )
        meta["pixel_pitch_mm"] = pitch_for_shape
        meta["rock_areas_mm2"] = area_stats.get("rock_areas_mm2") or []
        meta["rock_area_mean_mm2"] = area_stats.get("rock_area_mean_mm2")
        meta["rock_area_median_mm2"] = area_stats.get("rock_area_median_mm2")
    meta.update(merge_info)
    return vis, meta


def run_routed_predict(
    image: Image.Image,
    cfg: PredictRunConfig,
    *,
    source_image_path: Path | str | None = None,
) -> tuple[PredictRoute, Any, dict[str, Any], Any | None, Any | None]:
    """
    执行路由预测；可选双次 180° 预测：两路各自跑完 Mask2Former 全流程后再合并掩码。
    返回 (route, vis_rgb, meta, label_hw, rgb_orig)。
    """
    img = ImageOps.exif_transpose(image.convert("RGB"))
    cfg_once = _cfg_single_pass(cfg)
    route, vis, meta, label_hw, rgb_orig = _run_routed_predict_once(
        img,
        cfg_once,
        source_image_path=source_image_path,
    )

    if not cfg.dual_pass_flip180:
        return route, vis, meta, label_hw, rgb_orig

    from rock_mask2former import merge_instance_label_maps_hw, rotate_instance_label_180

    logger.info("双次识别：原图与旋转 180° 图像各自完成预测/过滤后，再合并实例掩码")
    img_rot = img.rotate(180, expand=False)
    _route2, _vis2, meta2, label_hw2, _rgb2 = _run_routed_predict_once(
        img_rot,
        cfg_once,
        source_image_path=None,
    )
    if label_hw is None or label_hw2 is None:
        logger.warning("双次识别：某次预测未返回 label_hw，跳过合并")
        meta = dict(meta)
        meta["dual_pass_flip180"] = True
        meta["dual_pass_merge_skipped"] = "missing_label_hw"
        return route, vis, meta, label_hw, rgb_orig

    label2_aligned = rotate_instance_label_180(label_hw2)
    label_hw, merge_info = merge_instance_label_maps_hw(
        label_hw,
        label2_aligned,
        merge_iou=cfg.dual_pass_merge_iou,
        merge_iomin=cfg.dual_pass_merge_iomin,
    )
    vis, meta = _finalize_dual_pass_merge(rgb_orig, label_hw, cfg, meta, meta2, merge_info)
    return route, vis, meta, label_hw, rgb_orig


def _run_dual_pass_rock_pipeline_with_semantic(
    image: Image.Image,
    cfg: PredictRunConfig,
    *,
    source_image_path: Path | str | None,
    sem_cfg: SemanticFilterConfig,
) -> tuple[PredictRoute, Any, dict[str, Any], Any | None, Any | None, dict[str, Any]]:
    """
    双次预测 + 语义：原图 / 旋转图各自 Mask2Former 全流程 → 各自语义过滤 → 再合并掩码。
    """
    from rock_mask2former import merge_instance_label_maps_hw, rotate_instance_label_180

    img = ImageOps.exif_transpose(image.convert("RGB"))
    cfg_once = _cfg_single_pass(cfg)
    img_path = Path(source_image_path).expanduser() if source_image_path else Path("_pipeline_upload_.jpg")
    stem = img_path.stem

    route, _, meta1, label1, rgb_orig = _run_routed_predict_once(
        img,
        cfg_once,
        source_image_path=source_image_path,
    )
    if label1 is None:
        raise RuntimeError("双次语义流水线：原图预测未返回 label_hw")

    label_a, rep1, sem_meta1 = semantic_filter_label_only(
        img_path,
        label1,
        sem_cfg.semantic_file,
        sem_cfg.out_dir,
        stem=stem,
        sem_threshold=sem_cfg.sem_threshold,
        drop_ratio=sem_cfg.drop_ratio,
        resize_instance_to_semantic=sem_cfg.resize_instance_to_semantic,
        resize_semantic_to_instance=sem_cfg.resize_semantic_to_instance,
        semantic_weights=sem_cfg.semantic_weights,
        semantic_device=sem_cfg.semantic_device or None,
        semantic_img_size=sem_cfg.semantic_img_size,
        semantic_prob_threshold=sem_cfg.semantic_prob_threshold,
        semantic_use_tta=sem_cfg.semantic_use_tta,
        semantic_no_morph=sem_cfg.semantic_no_morph,
        semantic_morph_kernel=sem_cfg.semantic_morph_kernel,
        semantic_morph_open_iters=sem_cfg.semantic_morph_open_iters,
        semantic_morph_close_iters=sem_cfg.semantic_morph_close_iters,
        save_cnn_semantic_preview=sem_cfg.save_cnn_semantic_preview,
    )
    logger.info(
        "双次识别[原图分支] 语义后保留 %d/%d 实例",
        sum(1 for r in rep1 if not r["dropped"]),
        len(rep1),
    )

    img_rot = img.rotate(180, expand=False)
    _, _, meta2, label2, _rgb_rot = _run_routed_predict_once(
        img_rot,
        cfg_once,
        source_image_path=None,
    )
    if label2 is None:
        raise RuntimeError("双次语义流水线：旋转图预测未返回 label_hw")

    with tempfile.TemporaryDirectory(prefix="rock_dual_sem_rot_") as td:
        rot_path = Path(td) / f"{stem}_rot180.png"
        img_rot.save(rot_path, format="PNG")
        label_b, rep2, sem_meta2 = semantic_filter_label_only(
            rot_path,
            label2,
            sem_cfg.semantic_file,
            Path(td),
            stem=f"{stem}_rot180",
            sem_threshold=sem_cfg.sem_threshold,
            drop_ratio=sem_cfg.drop_ratio,
            resize_instance_to_semantic=sem_cfg.resize_instance_to_semantic,
            resize_semantic_to_instance=sem_cfg.resize_semantic_to_instance,
            semantic_weights=sem_cfg.semantic_weights,
            semantic_device=sem_cfg.semantic_device or None,
            semantic_img_size=sem_cfg.semantic_img_size,
            semantic_prob_threshold=sem_cfg.semantic_prob_threshold,
            semantic_use_tta=sem_cfg.semantic_use_tta,
            semantic_no_morph=sem_cfg.semantic_no_morph,
            semantic_morph_kernel=sem_cfg.semantic_morph_kernel,
            semantic_morph_open_iters=sem_cfg.semantic_morph_open_iters,
            semantic_morph_close_iters=sem_cfg.semantic_morph_close_iters,
            save_cnn_semantic_preview=False,
        )
    label_b_aligned = rotate_instance_label_180(label_b)
    logger.info(
        "双次识别[旋转分支] 语义后保留 %d/%d 实例",
        sum(1 for r in rep2 if not r["dropped"]),
        len(rep2),
    )

    label_hw, merge_info = merge_instance_label_maps_hw(
        label_a,
        label_b_aligned,
        merge_iou=cfg.dual_pass_merge_iou,
        merge_iomin=cfg.dual_pass_merge_iomin,
    )
    vis, meta = _finalize_dual_pass_merge(rgb_orig, label_hw, cfg, meta1, meta2, merge_info)

    m2f_meta = _json_safe_meta(
        {
            **meta,
            "predict_mode": meta.get("predict_mode"),
            "route_reason": meta.get("route_reason"),
        }
    )
    filter_meta = emit_semantic_filtered_products(
        img_path,
        label_hw,
        rgb_orig,
        sem_cfg.out_dir,
        stem=stem,
        sem_threshold=sem_cfg.sem_threshold,
        drop_ratio=sem_cfg.drop_ratio,
        save_filtered_slope=sem_cfg.save_filtered_slope,
        slope_edge_thickness=sem_cfg.slope_edge_thickness,
        slope_mask_close_px=sem_cfg.slope_mask_close_px,
        slope_contour_smooth_sigma=sem_cfg.slope_contour_smooth_sigma,
        slope_hatch=sem_cfg.slope_hatch,
        slope_overlay_alpha=sem_cfg.slope_overlay_alpha,
        slope_annotate_label=sem_cfg.slope_annotate_label,
        pixel_pitch_mm=sem_cfg.pixel_pitch_mm,
        area_histogram=sem_cfg.area_histogram,
        mask2former_meta=m2f_meta,
        semantic_meta=sem_meta1,
        instances_report=None,
        mode="dual_pass_full_pipeline_then_merge",
        extra_meta={
            "dual_pass_semantic_branches": {
                "original_kept_after_semantic": sum(1 for r in rep1 if not r["dropped"]),
                "rotated_kept_after_semantic": sum(1 for r in rep2 if not r["dropped"]),
                "rotated_semantic_mode": sem_meta2.get("semantic_mode"),
            },
        },
    )
    return route, vis, meta, label_hw, rgb_orig, filter_meta


def _default_whole_out_path(stem: str, out_dir: Path) -> Path:
    return out_dir / f"{stem}_slope.png"


def save_routed_predict_outputs(
    route: PredictRoute,
    vis,
    meta: dict[str, Any],
    label_hw,
    *,
    image_stem: str,
    out: str = "",
    out_dir: str = "",
    out_format: str = "png",
    label_out: str = "",
    label_format: str = "png",
    report_out: str = "",
    save_label: bool = True,
    save_report: bool = True,
    save_hist: bool = True,
) -> dict[str, Path | None]:
    """按路由模式保存 slope / 标签 / 报告 / 直方图。"""
    saved: dict[str, Path | None] = {
        "slope": None,
        "label": None,
        "report": None,
        "hist": None,
    }

    if route.mode == "tiled":
        base_out_dir = out_dir or "predict_vis/tiled"
        paths = resolve_tiled_output_paths(
            image_stem,
            out=out,
            label_out=label_out,
            report_out=report_out,
            out_dir=base_out_dir,
            out_format=out_format,
            label_format=label_format,
        )
        slope_fmt = str(paths["slope_format"])
        _save_rgb_image(paths["slope"], vis, slope_fmt)
        saved["slope"] = paths["slope"]
        if save_label and label_hw is not None:
            saved["label"] = _save_label_image(
                paths["label"],
                label_hw,
                str(paths["label_format"]),
            )
        if save_report:
            report = _json_safe_meta(dict(meta))
            report["output"] = {
                "slope": str(paths["slope"].resolve()),
                "label": str(saved["label"].resolve()) if saved["label"] else None,
                "report": str(paths["report"].resolve()),
                "predict_mode": "tiled",
            }
            paths["report"].parent.mkdir(parents=True, exist_ok=True)
            paths["report"].write_text(
                json.dumps(report, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            saved["report"] = paths["report"]
        hist_bytes = meta.get("area_histogram_png")
        if save_hist and hist_bytes:
            paths["hist"].write_bytes(hist_bytes)
            saved["hist"] = paths["hist"]
        return saved

    # whole
    if (out or "").strip():
        slope_path = Path(out).expanduser()
    else:
        base = Path(out_dir).expanduser() if (out_dir or "").strip() else _SECOND / "predict_vis"
        slope_path = _default_whole_out_path(image_stem, base)
    slope_path.parent.mkdir(parents=True, exist_ok=True)
    fmt = out_format.strip().lower().lstrip(".") or "png"
    if fmt == "jpeg":
        fmt = "jpg"
    if slope_path.suffix.lower().lstrip(".") in ("", "png", "jpg", "jpeg", "webp", "tiff", "tif"):
        pass
    elif fmt:
        slope_path = slope_path.with_suffix(f".{fmt}")
    _save_rgb_image(slope_path, vis, fmt if fmt != "jpeg" else "jpg")
    saved["slope"] = slope_path

    hist_bytes = meta.get("area_histogram_png")
    if save_hist and hist_bytes:
        hist_path = slope_path.with_name(f"{image_stem}_area_hist.png")
        hist_path.write_bytes(hist_bytes)
        saved["hist"] = hist_path

    if save_report:
        report_path = (
            Path(report_out).expanduser()
            if (report_out or "").strip()
            else slope_path.with_name(f"{image_stem}_predict_report.json")
        )
        report = _json_safe_meta(dict(meta))
        report["output"] = {"slope": str(slope_path.resolve()), "predict_mode": "whole"}
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        saved["report"] = report_path

    return saved


def run_rock_pipeline(
    image: Image.Image,
    cfg: PredictRunConfig,
    *,
    source_image_path: Path | str | None = None,
    semantic_cfg: SemanticFilterConfig | None = None,
) -> tuple[PredictRoute, Any, dict[str, Any], Any | None, Any | None, dict[str, Any] | None]:
    """
    统一流水线：路由预测 → 可选语义过滤。
    双次预测时：两路各自完成 Mask2Former（及语义）全流程后再合并掩码。
    返回 (route, vis, meta, label_hw, rgb_orig, filter_meta)。
    """
    if cfg.dual_pass_flip180 and semantic_cfg is not None:
        return _run_dual_pass_rock_pipeline_with_semantic(
            image,
            cfg,
            source_image_path=source_image_path,
            sem_cfg=semantic_cfg,
        )

    route, vis, meta, label_hw, rgb_orig = run_routed_predict(
        image,
        cfg,
        source_image_path=source_image_path,
    )
    filter_meta: dict[str, Any] | None = None
    if semantic_cfg is not None:
        if label_hw is None:
            raise RuntimeError("语义过滤需要实例标签图，但本次预测未返回 label_hw")
        img_p = Path(source_image_path) if source_image_path else Path("__pipeline_upload__.jpg")
        if rgb_orig is None and source_image_path is not None:
            rgb_orig = _load_rgb_uint8_from_path(Path(source_image_path))
        if rgb_orig is None:
            rgb_orig = _load_rgb_uint8_from_path(img_p) if img_p.is_file() else np.asarray(
                ImageOps.exif_transpose(image.convert("RGB")),
                dtype=np.uint8,
            )
        filter_meta = run_semantic_filter_after_predict(
            img_p,
            label_hw,
            rgb_orig,
            meta,
            semantic_cfg,
        )
    return route, vis, meta, label_hw, rgb_orig, filter_meta


def run_semantic_filter_for_web(
    image: Image.Image,
    *,
    checkpoint: Path | str,
    semantic_image: Image.Image | None = None,
    sem_threshold: int = 127,
    drop_ratio: float = 0.2,
    resize_instance_to_semantic: bool = False,
    resize_semantic_to_instance: bool = False,
    device: str | None = None,
    image_height: int = 512,
    image_width: int = 512,
    threshold: float = 0.58,
    save_filtered_slope: bool = True,
    slope_edge_thickness: int = 0,
    slope_mask_close_px: int = 0,
    slope_contour_smooth_sigma: float = 0.0,
    slope_hatch: bool = True,
    slope_overlay_alpha: float = 0.55,
    slope_annotate_label: bool = True,
    semantic_weights: Path | None = None,
    semantic_device: str | None = None,
    semantic_img_size: int = 384,
    semantic_prob_threshold: float = 0.5,
    semantic_use_tta: bool = True,
    semantic_no_morph: bool = False,
    semantic_morph_kernel: int = 3,
    semantic_morph_open_iters: int = 1,
    semantic_morph_close_iters: int = 2,
    save_cnn_semantic_preview: bool = True,
    web_full_output: bool = False,
    vis_min_area_ratio: float = 0.0,
    pixel_pitch_mm: float = 1.0,
    area_histogram: bool = True,
    model: Any = None,
    image_processor: Any = None,
    tile_size: int = 1024,
    tile_min_side: int = 768,
    stride: int = 512,
    merge_iou: float = 0.2,
    drop_nested_inside_ratio: float = 0.9,
    split_disjoint: bool = True,
    force_tiled: bool = False,
    force_whole: bool = False,
    dual_pass_flip180: bool = False,
) -> dict[str, Any]:
    """网站语义过滤：走 run_rock_pipeline（含大图分块），返回 base64 字段。"""
    token = uuid.uuid4().hex[:16]
    with tempfile.TemporaryDirectory(prefix="rock_filter_web_") as td:
        root = Path(td)
        img_path = root / f"{token}.png"
        image.convert("RGB").save(img_path, format="PNG")
        sem_path: Path | None = None
        if semantic_image is not None:
            sem_path = root / f"{token}_semantic.png"
            semantic_image.save(sem_path, format="PNG")

        cfg = PredictRunConfig(
            checkpoint=checkpoint,
            device=device or "cuda",
            image_height=image_height,
            image_width=image_width,
            threshold=threshold,
            vis_min_area_ratio=vis_min_area_ratio,
            tile_size=tile_size,
            tile_min_side=tile_min_side,
            stride=stride,
            merge_iou=merge_iou,
            drop_nested_inside_ratio=drop_nested_inside_ratio,
            split_disjoint=split_disjoint,
            force_tiled=force_tiled,
            force_whole=force_whole,
            dual_pass_flip180=dual_pass_flip180,
            edge_thickness=slope_edge_thickness,
            mask_close_px=slope_mask_close_px,
            contour_smooth_sigma=slope_contour_smooth_sigma,
            slope_hatch=slope_hatch,
            overlay_alpha=slope_overlay_alpha,
            annotate_label=slope_annotate_label,
            pixel_pitch_mm=float(pixel_pitch_mm) if float(pixel_pitch_mm) > 0 else None,
            area_histogram=area_histogram,
            model=model,
            image_processor=image_processor,
        )
        sem_cfg = SemanticFilterConfig(
            semantic_file=sem_path,
            semantic_weights=Path(semantic_weights or _default_semantic_weights()).expanduser(),
            semantic_device=(semantic_device or "") or "",
            semantic_img_size=semantic_img_size,
            semantic_prob_threshold=semantic_prob_threshold,
            semantic_use_tta=semantic_use_tta,
            semantic_no_morph=semantic_no_morph,
            semantic_morph_kernel=semantic_morph_kernel,
            semantic_morph_open_iters=semantic_morph_open_iters,
            semantic_morph_close_iters=semantic_morph_close_iters,
            save_cnn_semantic_preview=save_cnn_semantic_preview,
            sem_threshold=sem_threshold,
            drop_ratio=drop_ratio,
            resize_instance_to_semantic=resize_instance_to_semantic,
            resize_semantic_to_instance=resize_semantic_to_instance,
            out_dir=root / "out",
            save_filtered_slope=save_filtered_slope,
            slope_edge_thickness=slope_edge_thickness,
            slope_mask_close_px=slope_mask_close_px,
            slope_contour_smooth_sigma=slope_contour_smooth_sigma,
            slope_hatch=slope_hatch,
            slope_overlay_alpha=slope_overlay_alpha,
            slope_annotate_label=slope_annotate_label,
            pixel_pitch_mm=float(pixel_pitch_mm),
            area_histogram=area_histogram,
        )
        _route, _vis, _meta, _lab, _rgb, filter_meta = run_rock_pipeline(
            Image.open(img_path),
            cfg,
            source_image_path=img_path,
            semantic_cfg=sem_cfg,
        )
        assert filter_meta is not None
        stem = token
        out_dir = sem_cfg.out_dir
        out: dict[str, Any] = {
            "filter_report": _json_safe_meta(filter_meta),
            "predict_meta": _json_safe_meta(_meta),
        }
        always_files = (
            (f"{stem}_filtered_slope.png", "filtered_slope_png_b64"),
            (f"{stem}_instance_filtered.png", "instance_label_png_b64"),
        )
        optional_files = (
            (f"{stem}_filtered_area_hist.png", "filtered_area_hist_png_b64"),
            (f"{stem}_semantic_cnn.png", "semantic_cnn_png_b64"),
        )
        for name, key in always_files + (optional_files if web_full_output else ()):
            p = out_dir / name
            if p.is_file():
                out[key] = base64.b64encode(p.read_bytes()).decode("ascii")
        if web_full_output and _vis is not None:
            buf = io.BytesIO()
            Image.fromarray(np.asarray(_vis, dtype=np.uint8)).save(
                buf, format="JPEG", quality=88, optimize=True
            )
            out["m2f_slope_png_b64"] = base64.b64encode(buf.getvalue()).decode("ascii")
        return out


def cmd_predict(args: argparse.Namespace) -> None:
    _apply_legacy_predict_arg_defaults(args)
    _maybe_ask_pixel_pitch(args)
    ckpt = _resolve_checkpoint_arg(getattr(args, "checkpoint", "") or "")

    image_path = Path(args.image).expanduser()
    if not image_path.is_file():
        raise SystemExit(f"图片不存在: {image_path}")

    cfg = predict_run_config_from_args(args, ckpt)

    image = Image.open(image_path)
    with_semantic = bool(getattr(args, "with_semantic", False))
    sem_cfg = (
        semantic_filter_config_from_args(args, use_predict_viz_flags=True)
        if with_semantic
        else None
    )

    route, vis, meta, label_hw, rgb_orig, filter_meta = run_rock_pipeline(
        image,
        cfg,
        source_image_path=image_path,
        semantic_cfg=sem_cfg,
    )

    # --with_semantic 时语义过滤会先写出 {stem}_filtered_slope.png；
    # 若再用 --out 保存未过滤 vis，会覆盖过滤结果。
    predict_out = args.out
    filtered_out: Path | None = None
    if with_semantic and (args.out or "").strip():
        filtered_out = Path(args.out).expanduser()
        predict_out = ""

    saved = save_routed_predict_outputs(
        route,
        vis,
        meta,
        label_hw,
        image_stem=image_path.stem,
        out=predict_out,
        out_dir=args.out_dir,
        out_format=args.out_format,
        label_out=args.label_out,
        label_format=args.label_format,
        report_out=args.report_out,
        save_label=not args.no_label,
        save_report=not args.no_report,
        save_hist=not args.no_area_histogram,
    )

    if filter_meta is not None and filtered_out is not None:
        src = filter_meta.get("filtered_slope_png")
        if src and Path(src).is_file():
            filtered_out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, filtered_out)
            logger.info("语义过滤 slope（已复制到 --out）: %s", filtered_out.resolve())

    if saved["slope"] is not None:
        _log_predict_save_result(saved["slope"], meta)
    if int(meta.get("pred_n", 0)) == 0:
        logger.warning(
            "本次预测 pred_n=0：请检查 checkpoint；若仍为 out_mask2former_q180（旧目录）请改用 %s",
            WORKING_CHECKPOINT,
        )
    if saved["label"] is not None:
        logger.info("实例标签图: %s", saved["label"])
    if saved["report"] is not None:
        logger.info("预测报告: %s", saved["report"])
    if saved["hist"] is not None:
        logger.info("面积分布图: %s", saved["hist"])

    if filter_meta is not None:
        sem_out = semantic_filter_config_from_args(args, use_predict_viz_flags=True).out_dir
        logger.info("语义过滤报告: %s", sem_out / f"{image_path.stem}_filter_report.json")
        if filter_meta.get("filtered_slope_png") and filtered_out is None:
            logger.info("语义过滤 slope: %s", filter_meta["filtered_slope_png"])


def _is_broken_legacy_q180_checkpoint(ckpt: Path) -> bool:
    """out_mask2former_q180（无 _v2）为 fp16 崩溃版；q180_v2 为可用权重。"""
    s = ckpt.as_posix()
    if "out_mask2former_q180_v2" in s:
        return False
    return "/out_mask2former_q180/" in s or s.endswith("/out_mask2former_q180")


def _warn_if_broken_q180_checkpoint(ckpt: Path) -> None:
    if _is_broken_legacy_q180_checkpoint(ckpt):
        logger.warning(
            "checkpoint 位于 out_mask2former_q180（旧版）：该次训练已失效（pred_n 常为 0）。"
            "请改用 %s",
            WORKING_CHECKPOINT,
        )


def _resolve_checkpoint_arg(checkpoint_raw: str) -> Path:
    ckpt_raw = (checkpoint_raw or "").strip()
    if ckpt_raw:
        ckpt = Path(ckpt_raw).expanduser()
        if not ckpt.is_absolute():
            ckpt = (_SECOND / ckpt).resolve()
        if not ckpt.is_dir():
            raise SystemExit(f"checkpoint 目录不存在: {ckpt}")
        _warn_if_broken_q180_checkpoint(ckpt)
        return ckpt
    if WORKING_CHECKPOINT.is_dir():
        ckpt = WORKING_CHECKPOINT
    else:
        ckpt = default_checkpoint()
    if ckpt is None:
        raise SystemExit(
            "未指定 --checkpoint，且在 second 下未找到 out_mask2former_q180_v2 / out_mask2former_new 等的 checkpoint-*"
        )
    logger.info("使用默认 checkpoint: %s", ckpt)
    _warn_if_broken_q180_checkpoint(ckpt)
    return ckpt


def predict_run_config_from_web_state(state: dict[str, Any]) -> PredictRunConfig:
    return PredictRunConfig(
        checkpoint=state["checkpoint"],
        device=state["device"],
        image_height=int(state["image_height"]),
        image_width=int(state["image_width"]),
        threshold=float(state["threshold"]),
        vis_min_area_ratio=float(state.get("vis_min_area_ratio", 0.0)),
        tile_size=int(state.get("tile_size", 1024)),
        tile_min_side=int(state.get("tile_min_side", 768)),
        stride=int(state.get("stride", 512)),
        merge_iou=float(state.get("merge_iou", 0.2)),
        drop_nested_inside_ratio=float(state.get("drop_nested_inside_ratio", 0.9)),
        split_disjoint=bool(state.get("split_disjoint", True)),
        edge_thickness=int(state["edge_thickness"]),
        mask_close_px=int(state["mask_close_px"]),
        contour_smooth_sigma=float(state["contour_smooth_sigma"]),
        slope_hatch=bool(state["slope_hatch"]),
        overlay_alpha=float(state["overlay_alpha"]),
        annotate_label=bool(state["annotate_label"]),
        pixel_pitch_mm=(
            float(state["pixel_pitch_mm"])
            if state.get("pixel_pitch_mm") and float(state["pixel_pitch_mm"]) > 0
            else None
        ),
        area_histogram=bool(state.get("area_histogram", True)),
        no_auto_gt_mask=bool(state.get("no_auto_gt_mask", False)),
        recall_iou_threshold=float(state.get("recall_iou_threshold", 0.5)),
        force_tiled=bool(state.get("force_tiled", False)),
        force_whole=bool(state.get("force_whole", False)),
        dual_pass_flip180=bool(state.get("dual_pass_flip180", False)),
        dual_pass_merge_iou=float(state.get("dual_pass_merge_iou", 0.5)),
        dual_pass_merge_iomin=float(state.get("dual_pass_merge_iomin", 0.4)),
        model=state.get("model"),
        image_processor=state.get("image_processor"),
    )


def cmd_validate(args: argparse.Namespace) -> None:
    """在验证集上批量预测，自动匹配 val_masks GT，汇总识别率/召回。"""
    _apply_legacy_predict_arg_defaults(args)
    ckpt = _resolve_checkpoint_arg(getattr(args, "checkpoint", "") or "")
    val_dir = Path(args.val_images).expanduser()
    if not val_dir.is_dir():
        raise SystemExit(f"验证图像目录不存在: {val_dir}")

    out_root = Path(args.out_dir).expanduser() if (args.out_dir or "").strip() else _SECOND / "predict_vis" / "val_eval"
    out_root.mkdir(parents=True, exist_ok=True)

    cfg = predict_run_config_from_args(args, ckpt)
    cfg.gt_val_mask = ""
    cfg.no_auto_gt_mask = False

    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    images = sorted(p for p in val_dir.iterdir() if p.is_file() and p.suffix.lower() in exts)
    if args.limit and int(args.limit) > 0:
        images = images[: int(args.limit)]

    if not images:
        raise SystemExit(f"在 {val_dir} 未找到验证图片")

    logger.info("验证 checkpoint: %s", ckpt)
    logger.info("验证集: %d 张 → %s", len(images), out_root)

    rows: list[dict[str, Any]] = []
    for img_path in images:
        image = Image.open(img_path)
        route, vis, meta, label_hw, _rgb, _fmeta = run_rock_pipeline(
            image,
            cfg,
            source_image_path=img_path,
        )
        saved = save_routed_predict_outputs(
            route,
            vis,
            meta,
            label_hw,
            image_stem=img_path.stem,
            out_dir=str(out_root),
            save_label=False,
            save_report=False,
            save_hist=not args.no_area_histogram,
        )
        pred_n = int(meta.get("pred_n", 0))
        gt_n = meta.get("gt_n")
        recall_hits = meta.get("recall_hits")
        recall_n_gt = meta.get("recall_n_gt")
        count_ratio = (pred_n / float(gt_n)) if gt_n and gt_n > 0 else None
        recall_ratio = (
            (recall_hits / float(recall_n_gt))
            if recall_hits is not None and recall_n_gt and recall_n_gt > 0
            else None
        )
        row = {
            "image": str(img_path.resolve()),
            "stem": img_path.stem,
            "predict_mode": meta.get("predict_mode"),
            "pred_n": pred_n,
            "gt_n": gt_n,
            "count_ratio": round(count_ratio, 4) if count_ratio is not None else None,
            "recall_hits": recall_hits,
            "recall_n_gt": recall_n_gt,
            "recall_ratio": round(recall_ratio, 4) if recall_ratio is not None else None,
            "slope": str(saved["slope"].resolve()) if saved.get("slope") else None,
        }
        rows.append(row)
        if gt_n is not None and gt_n > 0:
            logger.info(
                "%s: pred=%d GT=%d 识别率=%.2f%% 召回=%s/%s=%.2f%%",
                img_path.name,
                pred_n,
                gt_n,
                100.0 * (count_ratio or 0),
                recall_hits if recall_hits is not None else "?",
                recall_n_gt,
                100.0 * (recall_ratio or 0),
            )
        else:
            logger.info("%s: pred=%d（未找到 GT 掩码）", img_path.name, pred_n)

    with_gt = [r for r in rows if r.get("gt_n") and r["gt_n"] > 0]
    summary: dict[str, Any] = {
        "checkpoint": str(ckpt.resolve()),
        "val_images_dir": str(val_dir.resolve()),
        "out_dir": str(out_root.resolve()),
        "num_images": len(rows),
        "num_with_gt": len(with_gt),
        "images": rows,
    }
    if with_gt:
        summary["mean_pred_n"] = round(float(np.mean([r["pred_n"] for r in with_gt])), 2)
        summary["mean_gt_n"] = round(float(np.mean([r["gt_n"] for r in with_gt])), 2)
        cr = [r["count_ratio"] for r in with_gt if r["count_ratio"] is not None]
        rr = [r["recall_ratio"] for r in with_gt if r["recall_ratio"] is not None]
        if cr:
            summary["mean_count_ratio"] = round(float(np.mean(cr)), 4)
        if rr:
            summary["mean_recall_ratio"] = round(float(np.mean(rr)), 4)

    summary_path = out_root / "val_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("验证汇总: %s", summary_path)
    if with_gt and summary.get("mean_recall_ratio") is not None:
        logger.info(
            "平均 识别率=%.2f%%  平均召回=%.2f%%（IoU≥%.2f）",
            100.0 * float(summary.get("mean_count_ratio") or 0),
            100.0 * float(summary["mean_recall_ratio"]),
            float(cfg.recall_iou_threshold),
        )


def cmd_status(args: argparse.Namespace) -> None:
    """检查数据、权重、设备与一次烟雾预测，确认流水线已连接。"""
    ckpt = _resolve_checkpoint_arg(getattr(args, "checkpoint", "") or "")
    dev = resolve_predict_device(getattr(args, "device", "cuda") or "cuda")
    smoke = _SECOND / "my_first_project_mask2former" / "val_images" / "107.jpg"
    if not smoke.is_file():
        smoke = next((_SECOND / "my_first_project_mask2former" / "val_images").glob("*.jpg"), None)
    sem_w = _default_semantic_weights()

    print("=== 岩石流水线连接状态 ===")
    print(f"工作目录:     {_SECOND}")
    print(f"实例权重:     {ckpt}")
    print(f"推理设备:     {dev}")
    print(f"语义权重:     {sem_w if sem_w and Path(str(sem_w)).exists() else '(未找到，--with_semantic 可能失败)'}")
    if not ckpt.is_dir() or not (ckpt / "config.json").is_file():
        raise SystemExit(f"checkpoint 无效: {ckpt}")

    if smoke is None or not Path(smoke).is_file():
        print("烟雾测试:     跳过（无 val_images/*.jpg）")
        return

    print(f"烟雾测试图:   {smoke}")
    image = Image.open(smoke)
    image = ImageOps.exif_transpose(image)
    if image.mode != "RGB":
        image = image.convert("RGB")
    result = run_predict_pipeline(
        image,
        checkpoint=ckpt,
        device=dev,
        source_image_path=smoke,
        no_auto_gt_mask=True,
        area_histogram=False,
        annotate_label=False,
    )
    pred_n = int(result.meta.get("pred_n", 0))
    print(f"烟雾 pred_n:    {pred_n}")
    if pred_n == 0:
        raise SystemExit(
            "烟雾测试 pred_n=0：权重不可用。请指定 "
            f"--checkpoint {WORKING_CHECKPOINT}"
        )
    print("状态:           OK，可以开始 predict / semantic / validate")


def cmd_semantic(args: argparse.Namespace) -> None:
    """Mask2Former 预测 + 语义过滤（走统一 pipeline，大图自动分块）。"""
    _apply_legacy_predict_arg_defaults(args)
    ckpt = _resolve_checkpoint_arg(args.checkpoint)
    image_path = Path(args.image).expanduser()
    if not image_path.is_file():
        raise SystemExit(f"图片不存在: {image_path}")

    cfg = predict_run_config_from_args(args, ckpt)
    sem_cfg = semantic_filter_config_from_args(args)
    image = Image.open(image_path)
    _route, _vis, _meta, _lab, _rgb, filter_meta = run_rock_pipeline(
        image,
        cfg,
        source_image_path=image_path,
        semantic_cfg=sem_cfg,
    )
    if filter_meta is None:
        raise SystemExit("语义过滤未产生结果")
    logger.info(
        "语义过滤完成: %s",
        sem_cfg.out_dir / f"{image_path.stem}_filter_report.json",
    )


def main() -> None:
    logging.basicConfig(
        format="%(asctime)s %(levelname)s %(message)s",
        level=logging.INFO,
    )
    parser = argparse.ArgumentParser(
        description="岩石实例分割 — 自动选择整图或分块预测",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser(
        "predict",
        help="对单张图预测；依据尺寸自动整图或分块（可用 --force_whole / --force_tiled 覆盖）",
    )
    p.add_argument("--image", type=str, required=True, help="输入图片路径")
    p.add_argument(
        "--checkpoint",
        type=str,
        default="",
        help="权重目录 checkpoint-*；留空则使用 out_mask2former_q180_v2 下最新 checkpoint（默认 checkpoint-4930）",
    )
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--image_height", type=int, default=512)
    p.add_argument("--image_width", type=int, default=512)
    p.add_argument("--threshold", type=float, default=0.58)
    p.add_argument("--vis_min_area_ratio", type=float, default=0.0)
    p.add_argument(
        "--tile_size",
        type=int,
        default=1024,
        help="标准分块窗口边长；长边超过此值用该尺寸切分（默认 1024）",
    )
    p.add_argument(
        "--tile_min_side",
        type=int,
        default=768,
        help="长边 ≥ 此值且 ≤ tile_size 时也走分块，并自动缩小块（约 2×2 重叠，默认 768；设 0 关闭）",
    )
    p.add_argument("--stride", type=int, default=512, help="分块步长（仅分块模式）")
    p.add_argument("--merge_iou", type=float, default=0.2, help="分块 IoU 合并（仅分块模式）")
    p.add_argument(
        "--drop_nested_inside_ratio",
        type=float,
        default=0.9,
        help="分块：内含比例≥该值时删除被包住的小掩码（交集/小掩码面积，默认 0.9）",
    )
    p.add_argument(
        "--no_drop_nested",
        action="store_true",
        help="关闭分块后的「几乎被包住」小掩码过滤",
    )
    p.add_argument(
        "--no_split_disjoint",
        action="store_true",
        help="关闭连通域拆分（整图与分块均在面积筛选前执行，默认开启）",
    )
    p.add_argument("--force_whole", action="store_true", help="强制整图预测")
    p.add_argument("--force_tiled", action="store_true", help="强制分块预测")
    p.add_argument(
        "--dual-pass-flip180",
        dest="dual_pass_flip180",
        action="store_true",
        help="原图与旋转 180° 各预测一次，一对一匹配合并实例后再可视化/语义过滤（耗时约翻倍）",
    )
    p.add_argument(
        "--dual-pass-merge-iou",
        dest="dual_pass_merge_iou",
        type=float,
        default=0.5,
        help="双次识别匹配合并 IoU 下限（默认 0.5，高于分块 merge_iou，减少误合并）",
    )
    p.add_argument(
        "--dual-pass-merge-iomin",
        dest="dual_pass_merge_iomin",
        type=float,
        default=0.4,
        help="双次识别匹配 IoMin 下限（交集/较小掩码面积，默认 0.4）",
    )
    p.add_argument("--out", type=str, default="", help="slope 输出路径")
    p.add_argument(
        "--out_dir",
        type=str,
        default="",
        help="输出目录；整图默认 predict_vis/，分块默认 predict_vis/tiled/",
    )
    p.add_argument("--out_format", type=str, default="png")
    p.add_argument("--label_out", type=str, default="")
    p.add_argument("--label_format", type=str, default="png")
    p.add_argument("--report_out", type=str, default="")
    p.add_argument("--no_label", action="store_true", help="不保存实例标签图（分块模式）")
    p.add_argument("--no_report", action="store_true", help="不写 JSON 报告")
    p.add_argument("--edge_thickness", type=int, default=0)
    p.add_argument("--mask_close_px", type=int, default=0)
    p.add_argument("--contour_smooth_sigma", type=float, default=0.0)
    p.add_argument("--no_slope_hatch", action="store_true")
    p.add_argument("--overlay_alpha", type=float, default=0.55)
    p.add_argument("--no_count_label", action="store_true")
    p.add_argument("--pixel_pitch_mm", type=float, default=0.0)
    p.add_argument("--no_area_histogram", action="store_true")
    p.add_argument("--gt_val_mask", type=str, default="")
    p.add_argument("--no_auto_gt_mask", action="store_true")
    p.add_argument("--recall_iou_threshold", type=float, default=0.5)
    add_semantic_core_arguments(p)
    p.add_argument(
        "--no_filtered_slope",
        action="store_true",
        help="--with_semantic 时不写 filtered_slope 图",
    )
    p.set_defaults(func=cmd_predict)

    s = sub.add_parser(
        "semantic",
        help="预测 + 语义过滤（统一 pipeline，大图自动分块）",
    )
    s.add_argument("--image", type=str, required=True)
    s.add_argument("--checkpoint", type=str, default="")
    s.add_argument("--device", type=str, default="cuda")
    s.add_argument("--image_height", type=int, default=512)
    s.add_argument("--image_width", type=int, default=512)
    s.add_argument("--threshold", type=float, default=0.58)
    s.add_argument("--vis_min_area_ratio", type=float, default=0.0)
    s.add_argument("--pixel_pitch_mm", type=float, default=1.0)
    s.add_argument("--no_area_histogram", action="store_true")
    add_semantic_core_arguments(s, include_with_semantic=False)
    add_semantic_slope_arguments(s)
    s.set_defaults(func=cmd_semantic)

    v = sub.add_parser(
        "validate",
        help="在 val_images 上批量预测；自动读 val_masks GT，写 slope 与 val_summary.json",
    )
    v.add_argument("--checkpoint", type=str, default="")
    v.add_argument(
        "--val_images",
        type=str,
        default=str(_SECOND / "my_first_project_mask2former" / "val_images"),
    )
    v.add_argument(
        "--val_masks",
        type=str,
        default=str(_SECOND / "my_first_project_mask2former" / "val_masks"),
        help="仅用于说明；GT 由 val_images 同名 stem 在 val_masks 中自动匹配",
    )
    v.add_argument(
        "--out_dir",
        type=str,
        default=str(_SECOND / "predict_vis" / "val_eval"),
        help="每张 slope 与 val_summary.json 输出目录",
    )
    v.add_argument("--limit", type=int, default=0, help="仅跑前 N 张（0=全部）")
    v.add_argument("--device", type=str, default="cuda")
    v.add_argument("--image_height", type=int, default=512)
    v.add_argument("--image_width", type=int, default=512)
    v.add_argument("--threshold", type=float, default=0.58)
    v.add_argument("--vis_min_area_ratio", type=float, default=0.0)
    v.add_argument("--tile_size", type=int, default=1024)
    v.add_argument("--tile_min_side", type=int, default=768)
    v.add_argument("--stride", type=int, default=512)
    v.add_argument("--merge_iou", type=float, default=0.2)
    v.add_argument("--drop_nested_inside_ratio", type=float, default=0.9)
    v.add_argument("--no_drop_nested", action="store_true")
    v.add_argument("--no_split_disjoint", action="store_true")
    v.add_argument("--force_whole", action="store_true")
    v.add_argument("--force_tiled", action="store_true")
    v.add_argument("--edge_thickness", type=int, default=0)
    v.add_argument("--mask_close_px", type=int, default=0)
    v.add_argument("--contour_smooth_sigma", type=float, default=0.0)
    v.add_argument("--no_slope_hatch", action="store_true")
    v.add_argument("--overlay_alpha", type=float, default=0.55)
    v.add_argument("--no_count_label", action="store_true")
    v.add_argument("--pixel_pitch_mm", type=float, default=0.0)
    v.add_argument("--no_area_histogram", action="store_true")
    v.add_argument("--recall_iou_threshold", type=float, default=0.5)
    v.set_defaults(func=cmd_validate)

    st = sub.add_parser("status", help="检查权重/设备连接并做一次烟雾预测")
    st.add_argument("--checkpoint", type=str, default="")
    st.add_argument("--device", type=str, default="cuda")
    st.set_defaults(func=cmd_status)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
