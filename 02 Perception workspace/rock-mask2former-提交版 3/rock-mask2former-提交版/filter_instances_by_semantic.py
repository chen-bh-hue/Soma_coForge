#!/usr/bin/env python3
"""
用语义分割（二值：白岩黑底）过滤实例分割的各实例掩码。

主流程（推荐）：输入**一张原图**，由本脚本调用 rock_mask2former.run_predict_instance_label_map
得到与 predict 一致的 Mask2Former 实例 ID 图，再与语义掩码比对。

规则：对每个实例，若其像素落在语义背景（灰度 <= sem_fg_threshold）上的比例
>= --drop_ratio（默认 0.2），则丢弃该实例。

相对整图面积过滤仅用 --vis_min_area_ratio（Mask2Former 阶段，实例面积占 H×W 比例须 ≥ 该值；0 关闭）。

过滤完成后对**最终**实例标签图做与 predict 一致的平面面积统计（需 --pixel_pitch_mm>0，默认 1.0 mm）：
各块 mm²、均值/中位数；可选 {stem}_filtered_area_hist.png（--no_area_histogram 关闭）。

语义掩码来源（二选一）：
  • 不传 --semantic：在本地调用「语义识别」仓库中的 CNN（semantic_mask_api），
    默认权重为与 second 同级的 语义识别/best.pth，并在输出目录写出 {stem}_semantic_cnn.png 预览。
  • 传 --semantic 路径：直接使用已生成的二值掩码文件。

过滤后会用 rock_mask2former.run_visualize_from_instance_label_map 生成与 predict 一致的
slope 叠图：{stem}_filtered_slope.png（与底图对齐；可加 --no_filtered_slope 关闭）。

仍支持「仅文件」模式：--semantic_legacy + --instance_label（或 --instance_masks_dir），不跑 Mask2Former。

示例（单图：自动 CNN 语义 + Mask2Former，无需事先 infer）：
  cd /Users/chenyanzhen/Desktop/second
  python filter_instances_by_semantic.py \\
    --image my_first_project_mask2former/val_images/107.jpg \\
    --checkpoint out_mask2former_new/checkpoint-4930

示例（使用已有语义掩码文件）：
  python filter_instances_by_semantic.py \\
    --image .../107.jpg \\
    --checkpoint out_mask2former_new/checkpoint-4930 \\
    --semantic ../语义识别/outputs/107_mask.png

外部实例 GT 模式（不调用 rock_mask2former）：
  python filter_instances_by_semantic.py \\
    --semantic ../语义识别/outputs/107_mask.png \\
    --instance_label my_first_project_mask2former/masks/107.png \\
    --out_dir predict_vis/instance_semantic_filtered
"""

from __future__ import annotations

import argparse
import base64
import json
import logging
import re
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

_SECOND_ROOT = Path(__file__).resolve().parent
if str(_SECOND_ROOT) not in sys.path:
    sys.path.insert(0, str(_SECOND_ROOT))

import rock_mask2former as rm  # noqa: E402

logger = logging.getLogger(__name__)

MASK_SUFFIX_RE = re.compile(r"(?i)_mask\.(png|tif|tiff)$")


def _json_safe_meta(obj: Any) -> Any:
    """去掉 ndarray/bytes 等，便于 Web JSON 序列化。"""
    if obj is None or isinstance(obj, (bool, str, int, float)):
        return obj
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return None
    if isinstance(obj, (bytes, bytearray, memoryview)):
        return None
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _json_safe_meta(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe_meta(v) for v in obj]
    return str(obj)


def _semantic_repo_root() -> Path:
    """语义分割子项目根目录：优先本项目内 语义识别/，否则兼容旧布局（与项目同级）。"""
    local = _SECOND_ROOT / "语义识别"
    if (local / "src").is_dir():
        return local
    legacy = _SECOND_ROOT.parent / "语义识别"
    return legacy if legacy.is_dir() else local


def _default_semantic_dir() -> Path:
    return _semantic_repo_root() / "outputs"


def _semantic_repo_src() -> Path:
    """语义分割项目 src 目录（含 model.py、semantic_mask_api.py）。"""
    return _semantic_repo_root() / "src"


def _default_semantic_weights() -> Path:
    """默认 CNN 权重（语义识别仓库根目录下的 best.pth）。"""
    return _semantic_repo_root() / "best.pth"


def _ensure_semantic_src_on_path() -> None:
    src = _semantic_repo_src()
    api = src / "semantic_mask_api.py"
    if not src.is_dir() or not api.is_file():
        raise FileNotFoundError(
            f"未找到语义分割代码目录: {src}\n"
            f"请将「语义识别」文件夹放在项目根目录下（例如 {_SECOND_ROOT / '语义识别'}），"
            "或放在与项目同级的目录（旧版布局）。"
        )
    s = str(src.resolve())
    if s not in sys.path:
        sys.path.insert(0, s)


def _stem_from_semantic_path(p: Path) -> str:
    name = p.name
    m = MASK_SUFFIX_RE.search(name)
    if m:
        return name[: m.start()]
    return p.stem


def read_semantic_fg(path: Path, sem_threshold: int) -> np.ndarray:
    im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise FileNotFoundError(f"无法读取语义掩码: {path}")
    return (im > int(sem_threshold)).astype(np.bool_)


def read_instance_label_map(path: Path) -> np.ndarray:
    im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if im is None:
        raise FileNotFoundError(f"无法读取实例标签图: {path}")
    if im.ndim == 3:
        im = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    return im.astype(np.int32, copy=False)


def load_instances_from_binary_mask_dir(mask_dir: Path) -> np.ndarray:
    paths = sorted(
        p
        for p in mask_dir.iterdir()
        if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
    )
    if not paths:
        raise ValueError(f"目录内无掩码图片: {mask_dir}")
    h0, w0 = cv2.imread(str(paths[0]), cv2.IMREAD_GRAYSCALE).shape[:2]
    lab = np.zeros((h0, w0), dtype=np.int32)
    for i, p in enumerate(paths, start=1):
        m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if m is None:
            raise FileNotFoundError(p)
        if m.shape[:2] != (h0, w0):
            raise ValueError(f"实例掩码尺寸不一致: {p} vs 首张 {paths[0]}")
        bit = (m > 127).astype(np.bool_)
        if np.any(lab[bit] != 0):
            raise ValueError(f"实例掩码在空间上重叠: {p}")
        lab[bit] = i
    return lab


def resize_label_nearest(lab: np.ndarray, size_wh: tuple[int, int]) -> np.ndarray:
    w, h = size_wh
    return cv2.resize(lab.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST).astype(np.int32)


def resize_semantic_fg_nearest(sem_fg: np.ndarray, size_hw: tuple[int, int]) -> np.ndarray:
    """bool (H,W) -> 最近邻缩放到 (H2,W2)，再二值化。"""
    h2, w2 = size_hw
    u8 = (sem_fg.astype(np.uint8)) * 255
    rz = cv2.resize(u8, (w2, h2), interpolation=cv2.INTER_NEAREST)
    return (rz > 127).astype(np.bool_)


def filter_instances(
    inst_label: np.ndarray,
    sem_fg: np.ndarray,
    *,
    drop_ratio: float,
    resize_instance_to_semantic: bool,
    resize_semantic_to_instance: bool,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    if inst_label.shape[:2] != sem_fg.shape[:2]:
        if resize_semantic_to_instance:
            sem_fg = resize_semantic_fg_nearest(sem_fg, inst_label.shape[:2])
        elif resize_instance_to_semantic:
            inst_label = resize_label_nearest(inst_label, (sem_fg.shape[1], sem_fg.shape[0]))
        else:
            raise ValueError(
                f"语义 H×W={sem_fg.shape[:2]} 与实例 H×W={inst_label.shape[:2]} 不一致。"
                "请确认与同一原图对应，或加 --resize_semantic_to_instance / --resize_instance_to_semantic。"
            )

    ids = np.unique(inst_label)
    ids = ids[ids > 0]
    report: list[dict[str, Any]] = []
    keep_ids: list[int] = []

    for uid in ids.tolist():
        inst = inst_label == int(uid)
        area = int(np.count_nonzero(inst))
        if area <= 0:
            continue
        on_sem_bg = int(np.count_nonzero(inst & (~sem_fg)))
        ratio_bg = on_sem_bg / float(area)
        dropped = ratio_bg >= float(drop_ratio)
        report.append(
            {
                "instance_id": int(uid),
                "area_px": area,
                "px_on_semantic_background": on_sem_bg,
                "ratio_on_semantic_background": round(ratio_bg, 6),
                "dropped": dropped,
            }
        )
        if not dropped:
            keep_ids.append(int(uid))

    out = np.zeros_like(inst_label, dtype=np.int32)
    for new_id, old_id in enumerate(keep_ids, start=1):
        out[inst_label == old_id] = new_id

    return out, report


def filter_instances_by_min_area_ratio(
    inst_label: np.ndarray,
    min_area_ratio: float,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """
    按「实例像素数 / 整幅图 (H×W)」去掉过小的块：保留 area/(H*W) >= min_area_ratio 的实例。
    min_area_ratio<=0 时不做任何事。
    """
    if float(min_area_ratio) <= 0.0:
        return inst_label.copy(), []
    lab = inst_label.astype(np.int32, copy=False)
    h, w = lab.shape[:2]
    denom = float(max(1, h * w))
    ids = np.unique(lab)
    ids = ids[ids > 0]
    report: list[dict[str, Any]] = []
    keep_ids: list[int] = []
    for uid in ids.tolist():
        inst = lab == int(uid)
        area = int(np.count_nonzero(inst))
        if area <= 0:
            continue
        r = area / denom
        ok = r >= float(min_area_ratio)
        report.append(
            {
                "instance_id": int(uid),
                "area_px": area,
                "area_ratio_of_image": round(r, 8),
                "dropped_too_small": not ok,
            }
        )
        if ok:
            keep_ids.append(int(uid))
    out = np.zeros_like(lab, dtype=np.int32)
    for new_id, old_id in enumerate(keep_ids, start=1):
        out[lab == old_id] = new_id
    return out, report


def split_instance_label_by_connected_components(
    inst_label: np.ndarray,
) -> tuple[np.ndarray, int, int]:
    """
    将每个实例 ID 内多个互不相连的区域拆成独立 ID（与 Mask2Former 阶段 split_disjoint 一致）。
    返回 (新标签图, 被拆分的原实例数, 新增实例数)。
    """
    lab = inst_label.astype(np.int32, copy=False)
    h, w = lab.shape[:2]
    out = np.zeros((h, w), dtype=np.int32)
    next_id = 1
    n_split_src = 0
    n_added = 0
    for uid in np.unique(lab):
        if int(uid) <= 0:
            continue
        mask = lab == int(uid)
        parts = rm._connected_component_patches(mask)
        if len(parts) <= 1:
            out[mask] = next_id
            next_id += 1
            continue
        n_split_src += 1
        n_added += len(parts) - 1
        for dy, dx, part in parts:
            if not np.any(part):
                continue
            ph, pw = part.shape
            out[dy : dy + ph, dx : dx + pw][part] = next_id
            next_id += 1
    return out, n_split_src, n_added


def attach_filtered_area_statistics(
    meta: dict[str, Any],
    filtered_label: np.ndarray,
    out_dir: Path,
    stem: str,
    *,
    pixel_pitch_mm: float,
    area_histogram: bool,
) -> None:
    """
    对过滤后的实例 ID 图写入与 rock_mask2former predict 一致的 mm² 统计到 meta['filtered_rock_area_mm2']。
    pixel_pitch_mm<=0 时不统计；直方图写入 {stem}_filtered_area_hist.png（若开启且需 matplotlib）。
    """
    pitch = float(pixel_pitch_mm)
    if pitch <= 0.0:
        meta["filtered_instance_shape_metrics"] = rm.instance_shape_metrics_from_label_map(
            np.asarray(filtered_label, dtype=np.int32),
            None,
        )
        meta["filtered_rock_area_mm2"] = None
        meta["filtered_rock_area_note"] = "未统计面积 mm²（pixel_pitch_mm<=0）；形态指标见 filtered_instance_shape_metrics"
        return
    st = rm.rock_area_statistics_from_label_map(
        np.asarray(filtered_label, dtype=np.int32),
        pitch,
        area_histogram=bool(area_histogram),
    )
    shape_metrics = st.get("instance_shape_metrics") or []
    meta["filtered_instance_shape_metrics"] = shape_metrics
    hist_bytes = st.get("area_histogram_png")
    block: dict[str, Any] = {k: v for k, v in st.items() if k != "area_histogram_png"}
    block["instance_shape_metrics"] = shape_metrics
    if hist_bytes:
        hp = out_dir / f"{stem}_filtered_area_hist.png"
        hp.write_bytes(hist_bytes)
        block["area_histogram_png"] = str(hp.resolve())
    else:
        block["area_histogram_png"] = None
    meta["filtered_rock_area_mm2"] = block


def uint_label_to_png(arr: np.ndarray) -> np.ndarray:
    mx = int(arr.max()) if arr.size else 0
    if mx <= 255:
        return arr.astype(np.uint8)
    return arr.astype(np.uint16)


def process_one_external_instance(
    semantic_path: Path,
    instance_label_path: Path | None,
    instance_masks_dir: Path | None,
    out_dir: Path,
    *,
    sem_threshold: int,
    drop_ratio: float,
    resize_instance_to_semantic: bool,
    resize_semantic_to_instance: bool,
    vis_min_area_ratio: float,
    pixel_pitch_mm: float,
    area_histogram: bool,
) -> dict[str, Any]:
    if (instance_label_path is None) == (instance_masks_dir is None):
        raise ValueError("外部实例模式请恰好指定 --instance_label 或 --instance_masks_dir 之一")

    sem_fg = read_semantic_fg(semantic_path, sem_threshold)
    if instance_label_path is not None:
        inst_label = read_instance_label_map(instance_label_path)
    else:
        inst_label = load_instances_from_binary_mask_dir(instance_masks_dir)

    stem = _stem_from_semantic_path(semantic_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    filtered, report = filter_instances(
        inst_label,
        sem_fg,
        drop_ratio=drop_ratio,
        resize_instance_to_semantic=resize_instance_to_semantic,
        resize_semantic_to_instance=resize_semantic_to_instance,
    )
    area_ratio_report: list[dict[str, Any]] = []
    if float(vis_min_area_ratio) > 0.0:
        filtered, area_ratio_report = filter_instances_by_min_area_ratio(
            filtered, vis_min_area_ratio
        )

    out_label_path = out_dir / f"{stem}_instance_filtered.png"
    cv2.imwrite(str(out_label_path), uint_label_to_png(filtered))

    _uids = np.unique(filtered)
    kept_final = int(np.sum(_uids > 0))
    meta = {
        "mode": "external_instance_label",
        "semantic_path": str(semantic_path.resolve()),
        "instance_source": str(instance_label_path.resolve())
        if instance_label_path
        else str(instance_masks_dir.resolve()),
        "sem_threshold": sem_threshold,
        "drop_ratio": drop_ratio,
        "vis_min_area_ratio": float(vis_min_area_ratio),
        "instances": report,
        "instances_area_ratio": area_ratio_report if area_ratio_report else None,
        "kept_after_semantic": sum(1 for r in report if not r["dropped"]),
        "kept_count": kept_final,
        "dropped_count": sum(1 for r in report if r["dropped"]),
    }
    attach_filtered_area_statistics(
        meta,
        filtered,
        out_dir,
        stem,
        pixel_pitch_mm=float(pixel_pitch_mm),
        area_histogram=bool(area_histogram),
    )
    (out_dir / f"{stem}_filter_report.json").write_text(
        json.dumps(_json_safe_meta(meta), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    area_note = ""
    far = meta.get("filtered_rock_area_mm2")
    if isinstance(far, dict) and far.get("rock_area_mean_mm2") is not None:
        area_note = f"，面积均值={far['rock_area_mean_mm2']:.2f} mm²"
    print(
        f"{stem}: 写入 {out_label_path.name} "
        f"(最终保留 {kept_final} 个实例{area_note})"
    )
    return meta


def _prepare_semantic_fg(
    image_path: Path,
    semantic_file: Path | None,
    out_dir: Path,
    stem: str,
    *,
    sem_threshold: int,
    semantic_weights: Path,
    semantic_device: str | None,
    semantic_img_size: int,
    semantic_prob_threshold: float,
    semantic_use_tta: bool,
    semantic_no_morph: bool,
    semantic_morph_kernel: int,
    semantic_morph_open_iters: int,
    semantic_morph_close_iters: int,
    save_cnn_semantic_preview: bool,
) -> tuple[np.ndarray, dict[str, Any]]:
    """生成与实例图同尺寸的语义前景 bool 掩码（白=岩）及元信息。"""
    if semantic_file is not None:
        if not semantic_file.is_file():
            raise FileNotFoundError(f"语义掩码文件不存在: {semantic_file}")
        sem_fg = read_semantic_fg(semantic_file, sem_threshold)
        semantic_meta: dict[str, Any] = {
            "semantic_mode": "file",
            "semantic_path": str(semantic_file.resolve()),
        }
        return sem_fg, semantic_meta

    _ensure_semantic_src_on_path()
    from semantic_mask_api import predict_semantic_mask_uint8  # type: ignore[import-untyped]

    if not semantic_weights.is_file():
        raise FileNotFoundError(
            f"语义 CNN 权重不存在: {semantic_weights}\n"
            "请指定 --semantic_weights，或把 best.pth 放在语义识别项目根目录。"
        )
    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"无法读取原图: {image_path}")
    sem_dev = (semantic_device or "").strip() or None
    mask_u8 = predict_semantic_mask_uint8(
        bgr,
        weights=semantic_weights,
        device=sem_dev,
        img_size=(semantic_img_size, semantic_img_size),
        threshold=float(semantic_prob_threshold),
        use_tta=semantic_use_tta,
        full_resolution=True,
        no_morph_refine=semantic_no_morph,
        morph_kernel=int(semantic_morph_kernel),
        morph_open_iters=int(semantic_morph_open_iters),
        morph_close_iters=int(semantic_morph_close_iters),
    )
    preview_path: Path | None = None
    if save_cnn_semantic_preview:
        preview_path = out_dir / f"{stem}_semantic_cnn.png"
        cv2.imwrite(str(preview_path), mask_u8)
    sem_fg = (mask_u8 > int(sem_threshold)).astype(np.bool_)
    semantic_meta = {
        "semantic_mode": "cnn",
        "semantic_weights": str(semantic_weights.resolve()),
        "semantic_prob_threshold": float(semantic_prob_threshold),
        "semantic_img_size": int(semantic_img_size),
        "semantic_cnn_preview_png": str(preview_path.resolve()) if preview_path else None,
    }
    return sem_fg, semantic_meta


def semantic_filter_label_only(
    image_path: Path,
    inst_label: np.ndarray,
    semantic_file: Path | None,
    out_dir: Path,
    *,
    stem: str,
    sem_threshold: int,
    drop_ratio: float,
    resize_instance_to_semantic: bool,
    resize_semantic_to_instance: bool,
    semantic_weights: Path,
    semantic_device: str | None,
    semantic_img_size: int,
    semantic_prob_threshold: float,
    semantic_use_tta: bool,
    semantic_no_morph: bool,
    semantic_morph_kernel: int,
    semantic_morph_open_iters: int,
    semantic_morph_close_iters: int,
    save_cnn_semantic_preview: bool,
) -> tuple[np.ndarray, list[dict[str, Any]], dict[str, Any]]:
    """对已有实例标签图仅做语义过滤，返回 (过滤后标签, 逐实例报告, 语义元信息)。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    sem_fg, semantic_meta = _prepare_semantic_fg(
        image_path,
        semantic_file,
        out_dir,
        stem,
        sem_threshold=sem_threshold,
        semantic_weights=semantic_weights,
        semantic_device=semantic_device,
        semantic_img_size=semantic_img_size,
        semantic_prob_threshold=semantic_prob_threshold,
        semantic_use_tta=semantic_use_tta,
        semantic_no_morph=semantic_no_morph,
        semantic_morph_kernel=semantic_morph_kernel,
        semantic_morph_open_iters=semantic_morph_open_iters,
        semantic_morph_close_iters=semantic_morph_close_iters,
        save_cnn_semantic_preview=save_cnn_semantic_preview,
    )
    filtered, report = filter_instances(
        inst_label.astype(np.int32, copy=False),
        sem_fg,
        drop_ratio=drop_ratio,
        resize_instance_to_semantic=resize_instance_to_semantic,
        resize_semantic_to_instance=resize_semantic_to_instance,
    )
    return filtered, report, semantic_meta


def emit_semantic_filtered_products(
    image_path: Path,
    filtered: np.ndarray,
    rgb_orig: np.ndarray,
    out_dir: Path,
    *,
    stem: str,
    sem_threshold: int,
    drop_ratio: float,
    save_filtered_slope: bool,
    slope_edge_thickness: int,
    slope_mask_close_px: int,
    slope_contour_smooth_sigma: float,
    slope_hatch: bool,
    slope_overlay_alpha: float,
    slope_annotate_label: bool,
    pixel_pitch_mm: float,
    area_histogram: bool,
    mask2former_meta: dict[str, Any] | None,
    semantic_meta: dict[str, Any],
    instances_report: list[dict[str, Any]] | None = None,
    mode: str = "instance_label_then_semantic_filter",
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """将已过滤的实例标签写出 slope / 标签图 / filter_report.json。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    report = instances_report if instances_report is not None else []
    out_label_path = out_dir / f"{stem}_instance_filtered.png"
    cv2.imwrite(str(out_label_path), uint_label_to_png(filtered))

    slope_path: Path | None = None
    if save_filtered_slope:
        lab_vis = filtered
        if lab_vis.shape[:2] != rgb_orig.shape[:2]:
            lab_vis = resize_label_nearest(lab_vis, (rgb_orig.shape[1], rgb_orig.shape[0]))
        vis_rgb = rm.run_visualize_from_instance_label_map(
            rgb_orig,
            lab_vis,
            edge_thickness=slope_edge_thickness,
            mask_close_px=slope_mask_close_px,
            contour_smooth_sigma=slope_contour_smooth_sigma,
            slope_hatch=slope_hatch,
            overlay_alpha=slope_overlay_alpha,
            annotate_label=slope_annotate_label,
        )
        slope_path = out_dir / f"{stem}_filtered_slope.png"
        Image.fromarray(vis_rgb).save(str(slope_path))

    m2f_meta = mask2former_meta or {}
    meta: dict[str, Any] = {
        "mode": mode,
        "image": str(image_path.resolve()),
        "mask2former_meta": m2f_meta,
        "sem_threshold": sem_threshold,
        "drop_ratio": drop_ratio,
        "instances": report,
        "kept_after_semantic": sum(1 for r in report if not r["dropped"]) if report else None,
        "kept_count": int(np.sum(np.unique(filtered) > 0)),
        "dropped_count": sum(1 for r in report if r["dropped"]) if report else None,
        "filtered_slope_png": str(slope_path.resolve()) if slope_path else None,
        **semantic_meta,
    }
    if extra_meta:
        meta.update(extra_meta)
    attach_filtered_area_statistics(
        meta,
        filtered,
        out_dir,
        stem,
        pixel_pitch_mm=float(pixel_pitch_mm),
        area_histogram=bool(area_histogram),
    )
    (out_dir / f"{stem}_filter_report.json").write_text(
        json.dumps(_json_safe_meta(meta), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    sem_note = "CNN语义" if semantic_meta.get("semantic_mode") == "cnn" else "文件语义"
    kept_n = int(np.sum(np.unique(filtered) > 0))
    far = meta.get("filtered_rock_area_mm2")
    area_tail = ""
    if isinstance(far, dict) and far.get("rock_area_mean_mm2") is not None:
        area_tail = f"；过滤后面积均值={far['rock_area_mean_mm2']:.2f} mm²"
    logger.info(
        "%s: [%s] 语义产物 最终 %d 块（%s%s）",
        stem,
        sem_note,
        kept_n,
        out_label_path.name,
        area_tail,
    )
    return meta


def process_from_instance_label(
    image_path: Path,
    inst_label: np.ndarray,
    rgb_orig: np.ndarray,
    semantic_file: Path | None,
    out_dir: Path,
    *,
    sem_threshold: int,
    drop_ratio: float,
    resize_instance_to_semantic: bool,
    resize_semantic_to_instance: bool,
    save_filtered_slope: bool,
    slope_edge_thickness: int,
    slope_mask_close_px: int,
    slope_contour_smooth_sigma: float,
    slope_hatch: bool,
    slope_overlay_alpha: float,
    slope_annotate_label: bool,
    semantic_weights: Path,
    semantic_device: str | None,
    semantic_img_size: int,
    semantic_prob_threshold: float,
    semantic_use_tta: bool,
    semantic_no_morph: bool,
    semantic_morph_kernel: int,
    semantic_morph_open_iters: int,
    semantic_morph_close_iters: int,
    save_cnn_semantic_preview: bool,
    pixel_pitch_mm: float,
    area_histogram: bool,
    mask2former_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    对已有实例标签图做语义过滤（不再重复跑 Mask2Former）。
    供 rock_predict_main 在分块/整图预测后接续使用。
    """
    stem = image_path.stem
    filtered, report, semantic_meta = semantic_filter_label_only(
        image_path,
        inst_label,
        semantic_file,
        out_dir,
        stem=stem,
        sem_threshold=sem_threshold,
        drop_ratio=drop_ratio,
        resize_instance_to_semantic=resize_instance_to_semantic,
        resize_semantic_to_instance=resize_semantic_to_instance,
        semantic_weights=semantic_weights,
        semantic_device=semantic_device,
        semantic_img_size=semantic_img_size,
        semantic_prob_threshold=semantic_prob_threshold,
        semantic_use_tta=semantic_use_tta,
        semantic_no_morph=semantic_no_morph,
        semantic_morph_kernel=semantic_morph_kernel,
        semantic_morph_open_iters=semantic_morph_open_iters,
        semantic_morph_close_iters=semantic_morph_close_iters,
        save_cnn_semantic_preview=save_cnn_semantic_preview,
    )
    m2f_meta = mask2former_meta or {}
    meta = emit_semantic_filtered_products(
        image_path,
        filtered,
        rgb_orig,
        out_dir,
        stem=stem,
        sem_threshold=sem_threshold,
        drop_ratio=drop_ratio,
        save_filtered_slope=save_filtered_slope,
        slope_edge_thickness=slope_edge_thickness,
        slope_mask_close_px=slope_mask_close_px,
        slope_contour_smooth_sigma=slope_contour_smooth_sigma,
        slope_hatch=slope_hatch,
        slope_overlay_alpha=slope_overlay_alpha,
        slope_annotate_label=slope_annotate_label,
        pixel_pitch_mm=pixel_pitch_mm,
        area_histogram=area_histogram,
        mask2former_meta=m2f_meta,
        semantic_meta=semantic_meta,
        instances_report=report,
    )
    logger.info(
        "%s: 语义过滤 实例输入 pred_n=%s → 保留 %d/%d",
        stem,
        m2f_meta.get("pred_n", "?"),
        sum(1 for r in report if not r["dropped"]),
        len(report),
    )
    return meta


def process_from_image(
    image_path: Path,
    checkpoint: Path,
    semantic_file: Path | None,
    out_dir: Path,
    *,
    sem_threshold: int,
    drop_ratio: float,
    resize_instance_to_semantic: bool,
    resize_semantic_to_instance: bool,
    device: str | None,
    image_height: int,
    image_width: int,
    threshold: float,
    save_filtered_slope: bool,
    slope_edge_thickness: int,
    slope_mask_close_px: int,
    slope_contour_smooth_sigma: float,
    slope_hatch: bool,
    slope_overlay_alpha: float,
    slope_annotate_label: bool,
    semantic_weights: Path,
    semantic_device: str | None,
    semantic_img_size: int,
    semantic_prob_threshold: float,
    semantic_use_tta: bool,
    semantic_no_morph: bool,
    semantic_morph_kernel: int,
    semantic_morph_open_iters: int,
    semantic_morph_close_iters: int,
    save_cnn_semantic_preview: bool,
    vis_min_area_ratio: float,
    pixel_pitch_mm: float,
    area_histogram: bool,
) -> dict[str, Any]:
    stem = image_path.stem
    out_dir.mkdir(parents=True, exist_ok=True)

    pil = Image.open(image_path)
    dev = rm.resolve_predict_device(device or "cuda")
    inst_label, m2f_meta, rgb_orig = rm.run_predict_instance_label_map(
        pil,
        checkpoint=str(checkpoint),
        device=dev,
        image_height=image_height,
        image_width=image_width,
        threshold=threshold,
        vis_min_area_ratio=vis_min_area_ratio,
    )
    return process_from_instance_label(
        image_path,
        inst_label,
        rgb_orig,
        semantic_file,
        out_dir,
        sem_threshold=sem_threshold,
        drop_ratio=drop_ratio,
        resize_instance_to_semantic=resize_instance_to_semantic,
        resize_semantic_to_instance=resize_semantic_to_instance,
        save_filtered_slope=save_filtered_slope,
        slope_edge_thickness=slope_edge_thickness,
        slope_mask_close_px=slope_mask_close_px,
        slope_contour_smooth_sigma=slope_contour_smooth_sigma,
        slope_hatch=slope_hatch,
        slope_overlay_alpha=slope_overlay_alpha,
        slope_annotate_label=slope_annotate_label,
        semantic_weights=semantic_weights,
        semantic_device=semantic_device,
        semantic_img_size=semantic_img_size,
        semantic_prob_threshold=semantic_prob_threshold,
        semantic_use_tta=semantic_use_tta,
        semantic_no_morph=semantic_no_morph,
        semantic_morph_kernel=semantic_morph_kernel,
        semantic_morph_open_iters=semantic_morph_open_iters,
        semantic_morph_close_iters=semantic_morph_close_iters,
        save_cnn_semantic_preview=save_cnn_semantic_preview,
        pixel_pitch_mm=pixel_pitch_mm,
        area_histogram=area_histogram,
        mask2former_meta={**m2f_meta, "checkpoint": str(checkpoint.resolve()), "threshold": float(threshold), "vis_min_area_ratio": float(vis_min_area_ratio)},
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="语义掩码过滤实例（默认：原图 + rock_mask2former 推理）")
    p.add_argument("--image", type=str, default="", help="输入原图路径（与 predict --image 为同一类文件）")
    p.add_argument(
        "--checkpoint",
        type=str,
        default="",
        help="Mask2Former 权重目录（与 rock_mask2former.py predict --checkpoint 相同）",
    )
    p.add_argument(
        "--semantic",
        type=str,
        default="",
        help="语义二值掩码 PNG 等；留空则自动调用「语义识别」CNN（见 --semantic_weights）",
    )
    p.add_argument(
        "--semantic_weights",
        type=str,
        default=str(_default_semantic_weights()),
        help="未指定 --semantic 时使用的 CNN 权重路径（默认：语义识别/best.pth）",
    )
    p.add_argument(
        "--semantic_device",
        type=str,
        default="",
        help="CNN 设备 cuda/mps/cpu；留空则与 infer 类似自动选择",
    )
    p.add_argument("--semantic_img_size", type=int, default=384, help="CNN 输入边长")
    p.add_argument(
        "--semantic_prob_threshold",
        type=float,
        default=0.5,
        help="CNN sigmoid 二值化阈值（与 语义识别 infer --threshold 一致）",
    )
    p.add_argument("--semantic_no_tta", action="store_true", help="CNN 关闭水平翻转 TTA")
    p.add_argument("--semantic_no_morph", action="store_true", help="CNN 输出不做形态学 refine")
    p.add_argument("--semantic_morph_kernel", type=int, default=3)
    p.add_argument("--semantic_morph_open_iters", type=int, default=1)
    p.add_argument("--semantic_morph_close_iters", type=int, default=2)
    p.add_argument(
        "--no_save_cnn_semantic",
        action="store_true",
        help="CNN 语义模式下不写出 {stem}_semantic_cnn.png 预览",
    )
    p.add_argument(
        "--semantic_dir",
        type=str,
        default=str(_default_semantic_dir()),
        help="仅 --batch 模式：预生成 *_mask.png 所在目录",
    )
    p.add_argument("--out_dir", type=str, default="predict_vis/instance_semantic_filtered", help="输出目录")
    p.add_argument("--sem_fg_threshold", type=int, default=127, help="语义图 > 此值视为岩石前景")
    p.add_argument(
        "--drop_ratio",
        type=float,
        default=0.2,
        help="实例像素落在语义背景上的比例≥此值则丢弃该实例（默认 0.2：约两成在语义背景上即丢）",
    )
    p.add_argument(
        "--resize_instance_to_semantic",
        action="store_true",
        help="将实例 ID 图最近邻缩放到语义掩码尺寸",
    )
    p.add_argument(
        "--resize_semantic_to_instance",
        action="store_true",
        help="将语义掩码最近邻缩放到 Mask2Former 实例图尺寸（与 --image 原图一致）",
    )
    p.add_argument("--device", type=str, default="", help="cuda / mps / cpu，留空则与 rock_mask2former 一致")
    p.add_argument("--image_height", type=int, default=512)
    p.add_argument("--image_width", type=int, default=512)
    p.add_argument(
        "--threshold",
        type=float,
        default=0.58,
        help="Mask2Former post_process 实例置信度阈值（score≥该值才保留）",
    )
    p.add_argument(
        "--vis_min_area_ratio",
        type=float,
        default=0.0,
        help="Mask2Former 可视化过滤：实例面积占整图 (H×W) 比例须 ≥ 该值，否则丢弃；0 关闭",
    )
    p.add_argument(
        "--pixel_pitch_mm",
        type=float,
        default=1.0,
        help="过滤后面积统计：假定正方形像素边长（毫米）；≤0 关闭 mm² 统计与直方图",
    )
    p.add_argument(
        "--no_area_histogram",
        action="store_true",
        help="过滤后不写面积分布直方图 PNG（仍可有各块 mm² 与均值/中位数）",
    )

    p.add_argument(
        "--no_filtered_slope",
        action="store_true",
        help="不生成与 predict 一致的 slope 叠图（默认会生成 {stem}_filtered_slope.png）",
    )
    p.add_argument(
        "--slope_edge_thickness",
        type=int,
        default=0,
        help="0 表示与 predict 相同按短边分档线宽",
    )
    p.add_argument("--slope_mask_close_px", type=int, default=0)
    p.add_argument("--slope_contour_smooth_sigma", type=float, default=0.0)
    p.add_argument("--no_slope_hatch", action="store_true", help="slope 图关闭斜线填充")
    p.add_argument("--slope_overlay_alpha", type=float, default=0.55)
    p.add_argument("--no_slope_count_label", action="store_true", help="不在图上标注岩石数")

    p.add_argument("--semantic_legacy", type=str, default="", help="外部实例模式：语义掩码路径")
    p.add_argument("--instance_label", type=str, default="", help="外部实例模式：实例 ID 标签图")
    p.add_argument("--instance_masks_dir", type=str, default="", help="外部实例模式：多二值图目录")

    p.add_argument("--batch", action="store_true", help="批处理：语义目录 *_mask + 外部实例标签目录")
    p.add_argument(
        "--semantic_dir_batch",
        type=str,
        default="",
        help="--batch 时语义目录（默认与 --semantic_dir 相同）",
    )
    p.add_argument("--instance_label_dir", type=str, default="", help="--batch 时实例标签目录")
    return p.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = parse_args()
    out_root = Path(args.out_dir)
    sem_dir = Path(args.semantic_dir)

    if args.batch:
        sem_dir_b = Path(args.semantic_dir_batch) if args.semantic_dir_batch.strip() else sem_dir
        inst_dir = Path(args.instance_label_dir)
        if not sem_dir_b.is_dir() or not inst_dir.is_dir():
            raise SystemExit("--batch 需要有效的语义目录与 --instance_label_dir")
        sem_paths = sorted(
            p for p in sem_dir_b.iterdir() if p.is_file() and MASK_SUFFIX_RE.search(p.name)
        )
        if not sem_paths:
            raise SystemExit(f"在 {sem_dir_b} 未找到 *_mask.png")
        for sem_p in sem_paths:
            stem = _stem_from_semantic_path(sem_p)
            cand = [inst_dir / f"{stem}.png", inst_dir / f"{stem}.tif", inst_dir / f"{stem}.tiff"]
            inst_p = next((c for c in cand if c.is_file()), None)
            if inst_p is None:
                print(f"[跳过] 无实例标签: stem={stem}", file=sys.stderr)
                continue
            process_one_external_instance(
                sem_p,
                inst_p,
                None,
                out_root,
                sem_threshold=args.sem_fg_threshold,
                drop_ratio=args.drop_ratio,
                resize_instance_to_semantic=args.resize_instance_to_semantic,
                resize_semantic_to_instance=args.resize_semantic_to_instance,
                vis_min_area_ratio=float(args.vis_min_area_ratio),
                pixel_pitch_mm=float(args.pixel_pitch_mm),
                area_histogram=not args.no_area_histogram,
            )
        return

    if args.image.strip() and args.checkpoint.strip():
        import rock_predict_main as rpm

        ns = argparse.Namespace(
            image=args.image,
            checkpoint=args.checkpoint,
            device=(args.device or "").strip() or "cuda",
            image_height=args.image_height,
            image_width=args.image_width,
            threshold=args.threshold,
            vis_min_area_ratio=float(args.vis_min_area_ratio),
            pixel_pitch_mm=float(args.pixel_pitch_mm),
            no_area_histogram=args.no_area_histogram,
            semantic=args.semantic,
            semantic_weights=args.semantic_weights,
            semantic_device=args.semantic_device,
            semantic_img_size=args.semantic_img_size,
            semantic_prob_threshold=args.semantic_prob_threshold,
            semantic_no_tta=args.semantic_no_tta,
            semantic_no_morph=args.semantic_no_morph,
            semantic_morph_kernel=args.semantic_morph_kernel,
            semantic_morph_open_iters=args.semantic_morph_open_iters,
            semantic_morph_close_iters=args.semantic_morph_close_iters,
            no_save_cnn_semantic=args.no_save_cnn_semantic,
            semantic_out_dir=str(out_root),
            sem_fg_threshold=args.sem_fg_threshold,
            drop_ratio=args.drop_ratio,
            resize_instance_to_semantic=args.resize_instance_to_semantic,
            resize_semantic_to_instance=args.resize_semantic_to_instance,
            no_filtered_slope=args.no_filtered_slope,
            slope_edge_thickness=args.slope_edge_thickness,
            slope_mask_close_px=args.slope_mask_close_px,
            slope_contour_smooth_sigma=args.slope_contour_smooth_sigma,
            no_slope_hatch=args.no_slope_hatch,
            slope_overlay_alpha=args.slope_overlay_alpha,
            no_slope_count_label=args.no_slope_count_label,
            no_split_disjoint=False,
            tile_size=1024,
            stride=512,
            merge_iou=0.2,
            force_tiled=False,
            force_whole=False,
            edge_thickness=0,
            mask_close_px=0,
            contour_smooth_sigma=0.0,
            overlay_alpha=0.55,
            no_count_label=False,
            recall_iou_threshold=0.5,
            gt_val_mask="",
            no_auto_gt_mask=False,
        )
        rpm.cmd_semantic(ns)
        return

    if args.semantic_legacy.strip():
        il = Path(args.instance_label) if args.instance_label.strip() else None
        imd = Path(args.instance_masks_dir) if args.instance_masks_dir.strip() else None
        process_one_external_instance(
            Path(args.semantic_legacy),
            il,
            imd,
            out_root,
            sem_threshold=args.sem_fg_threshold,
            drop_ratio=args.drop_ratio,
            resize_instance_to_semantic=args.resize_instance_to_semantic,
            resize_semantic_to_instance=args.resize_semantic_to_instance,
            vis_min_area_ratio=float(args.vis_min_area_ratio),
            pixel_pitch_mm=float(args.pixel_pitch_mm),
            area_histogram=not args.no_area_histogram,
        )
        return

    raise SystemExit(
        "用法 1（推荐）: --image 原图 --checkpoint 权重 [--semantic 掩码文件；省略则自动跑语义识别 CNN]\n"
        "用法 2: --semantic_legacy … --instance_label …\n"
        "用法 3: --batch …（仍使用预生成语义目录中的 *_mask.png）"
    )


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
    vis_min_area_ratio: float = 0.0,
    pixel_pitch_mm: float = 1.0,
    area_histogram: bool = True,
    model: Any | None = None,
    image_processor: Any | None = None,
) -> dict[str, Any]:
    """转发至 rock_predict_main.run_semantic_filter_for_web（统一 pipeline，含大图分块）。"""
    import rock_predict_main as rpm

    return rpm.run_semantic_filter_for_web(
        image,
        checkpoint=checkpoint,
        semantic_image=semantic_image,
        sem_threshold=sem_threshold,
        drop_ratio=drop_ratio,
        resize_instance_to_semantic=resize_instance_to_semantic,
        resize_semantic_to_instance=resize_semantic_to_instance,
        device=device,
        image_height=image_height,
        image_width=image_width,
        threshold=threshold,
        save_filtered_slope=save_filtered_slope,
        slope_edge_thickness=slope_edge_thickness,
        slope_mask_close_px=slope_mask_close_px,
        slope_contour_smooth_sigma=slope_contour_smooth_sigma,
        slope_hatch=slope_hatch,
        slope_overlay_alpha=slope_overlay_alpha,
        slope_annotate_label=slope_annotate_label,
        semantic_weights=semantic_weights,
        semantic_device=semantic_device,
        semantic_img_size=semantic_img_size,
        semantic_prob_threshold=semantic_prob_threshold,
        semantic_use_tta=semantic_use_tta,
        semantic_no_morph=semantic_no_morph,
        semantic_morph_kernel=semantic_morph_kernel,
        semantic_morph_open_iters=semantic_morph_open_iters,
        semantic_morph_close_iters=semantic_morph_close_iters,
        save_cnn_semantic_preview=save_cnn_semantic_preview,
        vis_min_area_ratio=vis_min_area_ratio,
        pixel_pitch_mm=pixel_pitch_mm,
        area_histogram=area_histogram,
        model=model,
        image_processor=image_processor,
    )


if __name__ == "__main__":
    main()
