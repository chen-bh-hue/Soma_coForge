#!/usr/bin/env python3
"""
大图分块 Mask2Former 岩石实例分割预测。

将原图按正方形窗口与步长切分，逐块调用与 rock_mask2former.py predict 相同的前向逻辑，
再在整图坐标下按 IoU 合并重叠区内的重复检测；删除几乎被另一块包住的小掩码（内含比例）；
对仍不连通的融合掩码按连通域拆成多个实例，
最后再做 vis_min_area_ratio 面积筛选。

默认仅在 max(宽, 高) > tile_size 时启用分块；或由 rock_predict_main 在
长边 ≥ tile_min_side（默认 768）时路由到此，并对不足 1024 的图自动缩小块尺寸。

用法:
  python rock_mask2former_tiled.py predict \\
      --checkpoint out_mask2former_new/checkpoint-4930 \\
      --image pictures/large.jpg \\
      --merge_iou 0.2 \\
      --out_format png

  python rock_mask2former_tiled.py predict \\
      --checkpoint out_mask2former_new/checkpoint-4930 \\
      --image pictures/4321.png \\
      --out_dir predict_vis/tiled \\
      --out_format jpg \\
      --merge_iou 0.35
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageOps

from rock_mask2former import (
    _area_histogram_png_bytes,
    _connected_component_patches,
    _edge_thickness_by_short_edge,
    _filter_instances_for_visualization,
    _forward_mask2former_instance_seg_filtered,
    _instance_areas_mm2_from_masks,
    _instance_count_from_label_hw,
    _log_predict_save_result,
    _seg_filtered_stack_to_label_map_hw,
    instance_label_map_to_png_bytes,
    instance_shape_metrics_from_label_map,
    instance_shape_metrics_from_mask_stack,
    resolve_predict_device,
    rock_area_statistics_from_label_map,
    run_predict_instance_label_map,
    run_visualize_from_instance_label_map,
)

logger = logging.getLogger(__name__)

_SLOPE_FORMATS = frozenset({"png", "jpg", "jpeg", "webp", "tiff", "tif"})
_LABEL_FORMATS = frozenset({"png", "tiff", "tif"})


@dataclass
class PatchInstance:
    y0: int
    x0: int
    mask: np.ndarray
    score: float = 0.0

    @property
    def area(self) -> int:
        return int(np.count_nonzero(self.mask))


def _normalize_format(fmt: str, *, allowed: frozenset[str], default: str) -> str:
    s = (fmt or default).strip().lower().lstrip(".")
    if s == "jpeg":
        s = "jpg"
    if s == "tif":
        s = "tiff"
    if s not in allowed:
        raise ValueError(f"不支持的输出格式 {fmt!r}，可选: {', '.join(sorted(allowed))}")
    return s


def _path_with_format(path: Path, fmt: str) -> Path:
    ext = "jpg" if fmt == "jpeg" else fmt
    return path.with_suffix(f".{ext}")


def _save_rgb_image(path: Path, rgb: np.ndarray, fmt: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.fromarray(rgb)
    save_kw: dict[str, Any] = {}
    if fmt in ("jpg", "jpeg"):
        save_kw["quality"] = 95
    img.save(path, format=fmt.upper() if fmt != "jpg" else "JPEG", **save_kw)


def _save_label_image(path: Path, label_hw: np.ndarray, fmt: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    max_id = int(label_hw.max()) if label_hw.size else 0
    use_fmt = fmt
    if max_id > 255 and use_fmt == "png":
        use_fmt = "tiff"
        path = path.with_suffix(".tiff")
    if use_fmt == "png":
        Image.fromarray(label_hw.astype(np.uint8 if max_id <= 255 else np.uint16)).save(path)
    else:
        Image.fromarray(label_hw.astype(np.uint16)).save(path, format="TIFF")
    return path


def resolve_tiled_output_paths(
    stem: str,
    *,
    out: str = "",
    label_out: str = "",
    report_out: str = "",
    out_dir: str = "",
    out_format: str = "png",
    label_format: str = "png",
) -> dict[str, Path]:
    """解析 slope / 标签 / 报告 输出路径；--out 等显式路径优先于 out_dir+格式。"""
    slope_fmt = _normalize_format(out_format, allowed=_SLOPE_FORMATS, default="png")
    label_fmt = _normalize_format(label_format, allowed=_LABEL_FORMATS, default="png")

    if (out or "").strip():
        slope_path = Path(out).expanduser()
    else:
        base_dir = Path(out_dir).expanduser() if (out_dir or "").strip() else (
            Path(__file__).resolve().parent / "predict_vis" / "tiled"
        )
        slope_path = base_dir / f"{stem}_slope"
        slope_path = _path_with_format(slope_path, slope_fmt)

    if (label_out or "").strip():
        label_path = Path(label_out).expanduser()
    else:
        label_path = _path_with_format(slope_path.parent / f"{stem}_instance_label", label_fmt)

    if (report_out or "").strip():
        report_path = Path(report_out).expanduser()
    else:
        report_path = slope_path.parent / f"{stem}_tiled_report.json"

    hist_path = _path_with_format(slope_path.parent / f"{stem}_area_hist", slope_fmt)
    return {
        "slope": slope_path,
        "label": label_path,
        "report": report_path,
        "hist": hist_path,
        "slope_format": slope_fmt,
        "label_format": label_fmt,
    }


def iter_tile_boxes(
    width: int,
    height: int,
    tile_size: int,
    stride: int,
) -> list[tuple[int, int, int, int]]:
    """返回不重复的 tile 框 (x0, y0, x1, y1)。"""
    if tile_size <= 0:
        raise ValueError("tile_size 须 > 0")
    if stride <= 0:
        stride = tile_size

    def _starts(limit: int) -> list[int]:
        if limit <= tile_size:
            return [0]
        starts = list(range(0, limit - tile_size + 1, stride))
        last = limit - tile_size
        if not starts or starts[-1] != last:
            starts.append(last)
        seen: set[int] = set()
        uniq: list[int] = []
        for s in starts:
            if s not in seen:
                seen.add(s)
                uniq.append(s)
        return uniq

    xs = _starts(width)
    ys = _starts(height)
    boxes: list[tuple[int, int, int, int]] = []
    seen: set[tuple[int, int]] = set()
    for y0 in ys:
        for x0 in xs:
            if (x0, y0) in seen:
                continue
            seen.add((x0, y0))
            x1 = min(x0 + tile_size, width)
            y1 = min(y0 + tile_size, height)
            boxes.append((x0, y0, x1, y1))
    return boxes


def resolve_effective_tile_params(
    width: int,
    height: int,
    tile_size: int,
    stride: int,
) -> tuple[int, int, str]:
    """
    确定实际分块尺寸。

    - 长边 > tile_size：使用用户指定的 tile_size / stride
    - 长边 ≤ tile_size：自动缩小块（约为长边 2/3），长边约切 2 块并带重叠，
      避免「图不到 1024 却只跑 1 个 tile」导致小目标漏检
    """
    w, h = int(width), int(height)
    long_side = max(w, h)
    ts = int(tile_size)
    st = int(stride) if int(stride) > 0 else ts

    if long_side > ts:
        return ts, st, "指定分块参数"

    eff_tile = max(384, long_side * 2 // 3)
    eff_tile = min(eff_tile, long_side)
    if eff_tile >= long_side:
        half = max(256, long_side // 2)
        if half >= long_side:
            return long_side, long_side, "图过小，单块推理"
        eff_tile = half

    gap = long_side - eff_tile
    if gap <= 0:
        return eff_tile, eff_tile, f"自适应分块（长边 {long_side}px ≤ tile_size={ts}，单块）"

    eff_stride = max(128, gap)
    return (
        eff_tile,
        eff_stride,
        f"自适应分块（长边 {long_side}px ≤ tile_size={ts}，约 2×2 重叠块）",
    )


def _patch_intersection_area(a: PatchInstance, b: PatchInstance) -> int:
    ay0, ax0 = a.y0, a.x0
    by0, bx0 = b.y0, b.x0
    ay1, ax1 = ay0 + a.mask.shape[0], ax0 + a.mask.shape[1]
    by1, bx1 = by0 + b.mask.shape[0], bx0 + b.mask.shape[1]
    iy0, ix0 = max(ay0, by0), max(ax0, bx0)
    iy1, ix1 = min(ay1, by1), min(ax1, bx1)
    if iy1 <= iy0 or ix1 <= ix0:
        return 0
    a_sy0, a_sx0 = iy0 - ay0, ix0 - ax0
    b_sy0, b_sx0 = iy0 - by0, ix0 - bx0
    h = iy1 - iy0
    w = ix1 - ix0
    a_slice = a.mask[a_sy0 : a_sy0 + h, a_sx0 : a_sx0 + w]
    b_slice = b.mask[b_sy0 : b_sy0 + h, b_sx0 : b_sx0 + w]
    return int(np.count_nonzero(a_slice & b_slice))


def _patch_iou(a: PatchInstance, b: PatchInstance) -> float:
    inter = _patch_intersection_area(a, b)
    if inter <= 0:
        return 0.0
    union = a.area + b.area - inter
    return float(inter) / float(max(1, union))


def _materialize_instance_groups(
    instances: list[PatchInstance],
    groups: dict[int, list[int]],
) -> list[PatchInstance]:
    merged: list[PatchInstance] = []
    for idxs in groups.values():
        score = max(instances[i].score for i in idxs)
        y0 = min(instances[i].y0 for i in idxs)
        x0 = min(instances[i].x0 for i in idxs)
        y1 = max(instances[i].y0 + instances[i].mask.shape[0] for i in idxs)
        x1 = max(instances[i].x0 + instances[i].mask.shape[1] for i in idxs)
        canvas = np.zeros((y1 - y0, x1 - x0), dtype=bool)
        for i in idxs:
            inst = instances[i]
            sy = inst.y0 - y0
            sx = inst.x0 - x0
            h, w = inst.mask.shape
            canvas[sy : sy + h, sx : sx + w] |= inst.mask.astype(bool, copy=False)
        merged.append(PatchInstance(y0=y0, x0=x0, mask=canvas, score=score))
    return merged


def _union_find_merge_pairs(
    n: int,
    pairs: list[tuple[int, int]],
) -> dict[int, list[int]]:
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri

    for i, j in pairs:
        union(i, j)
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return groups


def _merge_patch_instances_by_iou(
    instances: list[PatchInstance],
    merge_iou: float,
) -> tuple[list[PatchInstance], int]:
    """并查集：IoU ≥ merge_iou 的实例合并为并集掩码。"""
    n0 = len(instances)
    if n0 <= 1:
        return list(instances), 0

    thr = float(merge_iou)
    pairs: list[tuple[int, int]] = []
    for i in range(n0):
        for j in range(i + 1, n0):
            if _patch_iou(instances[i], instances[j]) >= thr:
                pairs.append((i, j))
    groups = _union_find_merge_pairs(n0, pairs)
    merged = _materialize_instance_groups(instances, groups)
    return merged, n0 - len(merged)


def _filter_nested_patch_instances(
    instances: list[PatchInstance],
    inside_ratio: float,
) -> tuple[list[PatchInstance], int]:
    """
    删除几乎被另一块掩码包住的实例。

    指标「内含比例」= 交集面积 ÷ 较小掩码面积（0~1）。
    当较小者的内含比例 ≥ inside_ratio 时，认为它几乎落在大掩码里，删除较小者；
    面积相同时删置信度较低者。
    inside_ratio ≤ 0 时不做过滤。
    """
    thr = float(inside_ratio)
    if thr <= 0 or len(instances) <= 1:
        return list(instances), 0

    n = len(instances)
    to_remove: set[int] = set()
    for i in range(n):
        if i in to_remove:
            continue
        for j in range(i + 1, n):
            if j in to_remove:
                continue
            inter = _patch_intersection_area(instances[i], instances[j])
            if inter <= 0:
                continue
            ai, aj = instances[i].area, instances[j].area
            if ai < aj:
                small = i
            elif aj < ai:
                small = j
            else:
                inside = float(inter) / float(max(1, ai))
                if inside >= thr:
                    loser = i if instances[i].score < instances[j].score else j
                    to_remove.add(loser)
                continue
            inside_small = float(inter) / float(max(1, instances[small].area))
            if inside_small >= thr:
                to_remove.add(small)

    if not to_remove:
        return list(instances), 0
    kept = [inst for k, inst in enumerate(instances) if k not in to_remove]
    return kept, len(to_remove)


def _split_non_connected_instances(
    instances: list[PatchInstance],
) -> tuple[list[PatchInstance], int, int]:
    """
    融合后若掩码含多个互不相连区域，拆成多个实例。
    返回 (新列表, 被拆分的原实例数, 拆分后新增实例数)。
    """
    out: list[PatchInstance] = []
    n_split_src = 0
    n_added = 0
    for inst in instances:
        parts = _connected_component_patches(inst.mask)
        if len(parts) <= 1:
            dy, dx, part = parts[0]
            out.append(
                PatchInstance(
                    y0=inst.y0 + dy,
                    x0=inst.x0 + dx,
                    mask=part,
                    score=inst.score,
                )
            )
            continue
        n_split_src += 1
        n_added += len(parts) - 1
        for dy, dx, part in parts:
            if not part.any():
                continue
            out.append(
                PatchInstance(
                    y0=inst.y0 + dy,
                    x0=inst.x0 + dx,
                    mask=part,
                    score=inst.score,
                )
            )
    return out, n_split_src, n_added


def _instances_from_tile(
    seg_vis: torch.Tensor,
    info_vis: list[dict[str, Any]],
    x0: int,
    y0: int,
) -> list[PatchInstance]:
    out: list[PatchInstance] = []
    if seg_vis.dim() != 3 or seg_vis.shape[0] == 0:
        return out
    n = int(seg_vis.shape[0])
    for i in range(n):
        m = seg_vis[i]
        if m.dtype != torch.bool:
            m = m > 0.5
        mask_np = m.cpu().numpy().astype(bool, copy=False)
        if not mask_np.any():
            continue
        score = float(info_vis[i].get("score", 0.0)) if i < len(info_vis) else 0.0
        out.append(PatchInstance(y0=y0, x0=x0, mask=mask_np, score=score))
    return out


def _instances_to_seg_tensor(
    instances: list[PatchInstance],
    height: int,
    width: int,
) -> torch.Tensor:
    if not instances:
        return torch.zeros((0, height, width), dtype=torch.float32)
    order = sorted(
        range(len(instances)),
        key=lambda i: (instances[i].score, instances[i].area),
    )
    masks: list[torch.Tensor] = []
    for i in order:
        inst = instances[i]
        full = np.zeros((height, width), dtype=bool)
        h, w = inst.mask.shape
        full[inst.y0 : inst.y0 + h, inst.x0 : inst.x0 + w] = inst.mask
        masks.append(torch.from_numpy(full))
    return torch.stack(masks, dim=0).float()


def _instances_to_info(instances: list[PatchInstance]) -> list[dict[str, Any]]:
    return [
        {"label_id": 1, "score": float(inst.score), "id": i}
        for i, inst in enumerate(instances)
    ]


@torch.inference_mode()
def run_tiled_predict_visualization(
    image: Image.Image,
    *,
    checkpoint: str | Path,
    model: Any | None = None,
    image_processor: Any | None = None,
    device: torch.device | str | None = None,
    image_height: int = 512,
    image_width: int = 512,
    threshold: float = 0.58,
    tile_size: int = 1024,
    stride: int = 512,
    merge_iou: float = 0.2,
    drop_nested_inside_ratio: float = 0.9,
    split_disjoint: bool = True,
    force_tiling: bool = False,
    edge_thickness: int = 0,
    mask_close_px: int = 0,
    contour_smooth_sigma: float = 0.0,
    slope_hatch: bool = True,
    overlay_alpha: float = 0.55,
    vis_min_area_ratio: float = 0.0,
    annotate_label: bool = True,
    pixel_pitch_mm: float | None = None,
    area_histogram: bool = True,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """大图分块预测。返回 (slope 可视化 RGB, 实例标签 int32 H×W, meta)。"""
    image = ImageOps.exif_transpose(image)
    image = image.convert("RGB")
    orig_w, orig_h = image.size
    rgb_orig = np.array(image, dtype=np.uint8)

    use_tiling = force_tiling or max(orig_w, orig_h) > int(tile_size)
    if not use_tiling:
        lab, meta, rgb_orig = run_predict_instance_label_map(
            image,
            checkpoint=checkpoint,
            model=model,
            image_processor=image_processor,
            device=device,
            image_height=image_height,
            image_width=image_width,
            threshold=threshold,
            vis_min_area_ratio=vis_min_area_ratio,
        )
        vis = run_visualize_from_instance_label_map(
            rgb_orig,
            lab,
            edge_thickness=edge_thickness,
            mask_close_px=mask_close_px,
            contour_smooth_sigma=contour_smooth_sigma,
            slope_hatch=slope_hatch,
            overlay_alpha=overlay_alpha,
            annotate_label=annotate_label,
        )
        meta = dict(meta)
        meta["tiled"] = False
        meta["tile_count"] = 1
        meta["merge_iou"] = float(merge_iou)
        meta["split_disjoint"] = bool(split_disjoint)
        meta["rgb_orig"] = rgb_orig
        pitch_for_shape = (
            float(pixel_pitch_mm) if pixel_pitch_mm and float(pixel_pitch_mm) > 0 else None
        )
        meta["instance_shape_metrics"] = instance_shape_metrics_from_label_map(
            lab,
            pitch_for_shape,
        )
        meta["instance_label_png"] = instance_label_map_to_png_bytes(lab)
        if pixel_pitch_mm is not None and float(pixel_pitch_mm) > 0:
            pitch = float(pixel_pitch_mm)
            mm2_per_px = pitch * pitch
            areas_mm2 = [
                float(int(np.count_nonzero(lab == int(uid))) * mm2_per_px)
                for uid in np.unique(lab)
                if int(uid) > 0
            ]
            meta["pixel_pitch_mm"] = pitch
            meta["rock_areas_mm2"] = areas_mm2
            if areas_mm2:
                meta["rock_area_mean_mm2"] = float(np.mean(areas_mm2))
                meta["rock_area_median_mm2"] = float(np.median(areas_mm2))
            if area_histogram:
                meta["area_histogram_png"] = _area_histogram_png_bytes(
                    areas_mm2,
                    pixel_pitch_mm=pitch,
                )
        return vis, lab, meta

    from transformers import AutoImageProcessor, AutoModelForUniversalSegmentation

    dev = resolve_predict_device(device)
    if image_processor is None:
        image_processor = AutoImageProcessor.from_pretrained(
            str(checkpoint),
            do_resize=True,
            size={"height": image_height, "width": image_width},
            do_reduce_labels=False,
        )
    if model is None:
        model = AutoModelForUniversalSegmentation.from_pretrained(str(checkpoint))
    model.to(dev)
    model.eval()

    eff_tile_size, eff_stride, tile_param_note = resolve_effective_tile_params(
        orig_w,
        orig_h,
        int(tile_size),
        int(stride),
    )

    boxes = iter_tile_boxes(orig_w, orig_h, int(eff_tile_size), int(eff_stride))
    logger.info(
        "大图分块预测: 原图 %dx%d, tile=%d stride=%d, 共 %d 块, merge_iou=%.3f（%s）",
        orig_w,
        orig_h,
        eff_tile_size,
        eff_stride,
        len(boxes),
        float(merge_iou),
        tile_param_note,
    )

    all_instances: list[PatchInstance] = []
    tile_raw_counts: list[int] = []

    for ti, (x0, y0, x1, y1) in enumerate(boxes):
        crop = image.crop((x0, y0, x1, y1))
        seg_vis, info_vis, _, _, _ = _forward_mask2former_instance_seg_filtered(
            crop,
            checkpoint=checkpoint,
            model=model,
            image_processor=image_processor,
            device=dev,
            image_height=image_height,
            image_width=image_width,
            threshold=threshold,
            vis_min_area_ratio=0.0,
            split_disjoint=split_disjoint,
        )
        n_raw = int(seg_vis.shape[0]) if seg_vis.dim() == 3 else 0
        tile_raw_counts.append(n_raw)
        all_instances.extend(_instances_from_tile(seg_vis, info_vis, x0, y0))
        logger.info(
            "  tile %d/%d [%d,%d)-[%d,%d): 检出 %d 实例",
            ti + 1,
            len(boxes),
            x0,
            y0,
            x1,
            y1,
            n_raw,
        )

    merged_before_filter, n_fused = _merge_patch_instances_by_iou(
        all_instances,
        float(merge_iou),
    )
    logger.info(
        "分块 IoU 合并: 原始实例 %d → 合并后 %d（融合 %d 个，merge_iou=%.3f）",
        len(all_instances),
        len(merged_before_filter),
        n_fused,
        float(merge_iou),
    )

    n_nested_dropped = 0
    after_nested = merged_before_filter
    if float(drop_nested_inside_ratio) > 0:
        after_nested, n_nested_dropped = _filter_nested_patch_instances(
            merged_before_filter,
            float(drop_nested_inside_ratio),
        )
        if n_nested_dropped > 0:
            logger.info(
                "内含过滤: 实例 %d → %d（删除几乎被包住的小掩码 %d 个，内含比例≥%.2f）",
                len(merged_before_filter),
                len(after_nested),
                n_nested_dropped,
                float(drop_nested_inside_ratio),
            )

    instances_before_area = after_nested
    n_split_src = 0
    n_split_added = 0
    if split_disjoint:
        instances_before_area, n_split_src, n_split_added = _split_non_connected_instances(
            after_nested,
        )
        if n_split_src > 0:
            logger.info(
                "连通域拆分: %d 个融合掩码含多块 → 实例数 %d → %d（新增 %d）",
                n_split_src,
                len(after_nested),
                len(instances_before_area),
                n_split_added,
            )

    seg_global = _instances_to_seg_tensor(instances_before_area, orig_h, orig_w)
    info_global = _instances_to_info(instances_before_area)
    seg_filtered, _info_filtered = _filter_instances_for_visualization(
        seg_global,
        info_global,
        min_area_ratio=float(vis_min_area_ratio),
    )
    label_hw = _seg_filtered_stack_to_label_map_hw(seg_filtered)
    pred_n = _instance_count_from_label_hw(label_hw)
    stack_n = int(seg_filtered.shape[0]) if seg_filtered.dim() == 3 else pred_n
    if stack_n > pred_n:
        logger.info(
            "重叠遮挡后可见实例: %d（掩码栈 %d 个，%d 个在最终图上无可见像素）",
            pred_n,
            stack_n,
            stack_n - pred_n,
        )
    short_edge = min(orig_h, orig_w)
    if edge_thickness <= 0:
        edge_px = _edge_thickness_by_short_edge(short_edge)
        edge_note = "分档(2/8/12)"
    else:
        edge_px = max(1, int(edge_thickness))
        edge_note = "指定"
    vis = run_visualize_from_instance_label_map(
        rgb_orig,
        label_hw,
        edge_thickness=edge_thickness,
        mask_close_px=mask_close_px,
        contour_smooth_sigma=contour_smooth_sigma,
        slope_hatch=slope_hatch,
        overlay_alpha=overlay_alpha,
        annotate_label=annotate_label,
    )

    areas_mm2: list[float] = []
    area_mean_mm2: float | None = None
    area_median_mm2: float | None = None
    area_histogram_png: bytes | None = None
    pitch_for_shape = (
        float(pixel_pitch_mm) if pixel_pitch_mm and float(pixel_pitch_mm) > 0 else None
    )
    if pitch_for_shape is not None:
        st = rock_area_statistics_from_label_map(
            label_hw,
            pitch_for_shape,
            area_histogram=bool(area_histogram),
        )
        areas_mm2 = list(st.get("rock_areas_mm2") or [])
        area_mean_mm2 = st.get("rock_area_mean_mm2")
        area_median_mm2 = st.get("rock_area_median_mm2")
        area_histogram_png = st.get("area_histogram_png")
        instance_shape_metrics = st.get("instance_shape_metrics") or []
    else:
        instance_shape_metrics = instance_shape_metrics_from_label_map(label_hw, None)

    instance_label_png = instance_label_map_to_png_bytes(label_hw)

    meta: dict[str, Any] = {
        "tiled": True,
        "orig_w": orig_w,
        "orig_h": orig_h,
        "rgb_orig": rgb_orig,
        "tile_size": int(tile_size),
        "stride": int(stride),
        "effective_tile_size": int(eff_tile_size),
        "effective_stride": int(eff_stride),
        "tile_param_note": tile_param_note,
        "tile_count": len(boxes),
        "tile_boxes": boxes,
        "tile_raw_instance_counts": tile_raw_counts,
        "instances_before_merge": len(all_instances),
        "instances_after_merge": len(merged_before_filter),
        "instances_fused": n_fused,
        "drop_nested_inside_ratio": float(drop_nested_inside_ratio),
        "instances_nested_dropped": n_nested_dropped,
        "instances_after_nested_filter": len(after_nested),
        "split_disjoint": bool(split_disjoint),
        "instances_split_from": n_split_src,
        "instances_after_split": len(instances_before_area),
        "instances_split_added": n_split_added,
        "instances_in_stack": stack_n,
        "instances_visible": pred_n,
        "pred_n": pred_n,
        "merge_iou": float(merge_iou),
        "threshold": float(threshold),
        "vis_min_area_ratio": float(vis_min_area_ratio),
        "edge_px": edge_px,
        "short_edge": short_edge,
        "edge_note": edge_note,
        "slope_hatch": slope_hatch,
        "overlay_alpha": float(overlay_alpha),
        "recall_iou_threshold": 0.5,
        "gt_n": None,
        "recall_hits": None,
        "recall_n_gt": None,
        "pixel_pitch_mm": float(pixel_pitch_mm) if pixel_pitch_mm and float(pixel_pitch_mm) > 0 else None,
        "rock_areas_mm2": areas_mm2,
        "rock_area_mean_mm2": area_mean_mm2,
        "rock_area_median_mm2": area_median_mm2,
        "area_histogram_png": area_histogram_png,
        "instance_shape_metrics": instance_shape_metrics,
        "instance_label_png": instance_label_png,
    }
    return vis, label_hw, meta


def cmd_predict(args: argparse.Namespace) -> None:
    """转发至 rock_predict_main predict（默认按尺寸路由，可用 --force_tiled）。"""
    import rock_predict_main as rpm

    if not getattr(args, "force_tiled", False):
        args.force_tiled = True
    rpm._apply_legacy_predict_arg_defaults(args)
    rpm.cmd_predict(args)


def main() -> None:
    logging.basicConfig(
        format="%(asctime)s %(levelname)s %(message)s",
        level=logging.INFO,
    )
    parser = argparse.ArgumentParser(
        description="大图分块 Mask2Former 岩石实例分割预测",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("predict", help="对大图分块推理并汇总")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--image", type=str, required=True)
    p.add_argument(
        "--out",
        type=str,
        default="",
        help="slope 叠图完整路径（可含扩展名）；留空则用 out_dir + stem_slope + out_format",
    )
    p.add_argument(
        "--out_dir",
        type=str,
        default="",
        help="输出目录；默认 predict_vis/tiled（在 --out 未指定时生效）",
    )
    p.add_argument(
        "--out_format",
        type=str,
        default="png",
        help="slope / 面积直方图格式：png、jpg、webp、tiff（默认 png）",
    )
    p.add_argument(
        "--label_format",
        type=str,
        default="png",
        help="实例标签图格式：png、tiff（实例数>255 时自动改用 tiff）",
    )
    p.add_argument(
        "--label_out",
        type=str,
        default="",
        help="实例 ID 标签图完整路径；留空则与 slope 同目录",
    )
    p.add_argument(
        "--report_out",
        type=str,
        default="",
        help="JSON 报告路径；留空则 <stem>_tiled_report.json",
    )
    p.add_argument("--image_height", type=int, default=512)
    p.add_argument("--image_width", type=int, default=512)
    p.add_argument("--threshold", type=float, default=0.58)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--tile_size", type=int, default=1024)
    p.add_argument("--stride", type=int, default=512)
    p.add_argument(
        "--merge_iou",
        type=float,
        default=0.2,
        help="跨块重叠区 IoU 合并阈值，运行时可调（默认 0.2）",
    )
    p.add_argument(
        "--no_split_disjoint",
        action="store_true",
        help="关闭融合后连通域拆分（默认：不连通则拆成多个实例，且在面积筛选前执行）",
    )
    p.add_argument(
        "--force_tiling",
        action="store_true",
        help="即使原图边长 ≤ tile_size 也强制走分块流程",
    )
    p.add_argument("--edge_thickness", type=int, default=0)
    p.add_argument("--mask_close_px", type=int, default=0)
    p.add_argument("--contour_smooth_sigma", type=float, default=0.0)
    p.add_argument("--no_slope_hatch", action="store_true")
    p.add_argument("--overlay_alpha", type=float, default=0.55)
    p.add_argument("--vis_min_area_ratio", type=float, default=0.0)
    p.add_argument("--no_count_label", action="store_true")
    p.add_argument("--pixel_pitch_mm", type=float, default=0.0)
    p.add_argument("--no_area_histogram", action="store_true")
    p.set_defaults(func=cmd_predict)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
