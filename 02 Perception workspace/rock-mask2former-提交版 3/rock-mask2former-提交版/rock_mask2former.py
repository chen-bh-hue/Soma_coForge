#!/usr/bin/env python3
"""
岩石实例分割 — 使用 Hugging Face Mask2Former（facebook/mask2former-*-coco-instance）。

依赖（建议）:
  pip install torch torchvision transformers accelerate albumentations pillow numpy tqdm
  pip install torchmetrics pycocotools  # 验证集计算 mAP 时需要

数据目录（训练/验证结构相同）:
  train/
    images/   *.jpg / *.png
    masks/    与图片同文件名的单通道标注图：0=背景，1..K=每块岩石的实例 ID（uint8 或 uint16 PNG）

用法:
  python rock_mask2former.py train --train_images ./data/train/images --train_masks ./data/train/masks \\
      --output_dir ./out_mask2former
  python rock_mask2former.py train ... --val_images ./data/val/images --val_masks ./data/val/masks

  python rock_mask2former.py predict --checkpoint ./out_mask2former/checkpoint-XXXX --image ./test.jpg
      训练与推理默认将图像 resize 至 512×512（可用 --image_height / --image_width 修改）。
      默认写到脚本目录下 predict_vis/test outcome/<图名>_slope.png；
      轮廓线宽默认按短边分档 2/8/12（可用 --edge_thickness 覆盖）；默认在轮廓内画斜线填充，
      加 --no_slope_hatch 可改为仅外轮廓。叠加默认半透明（--overlay_alpha，默认 0.55）便于看清底图。
      默认可视化图上标注「岩石数：n」；若匹配到验证集 GT 掩码则另标「识别率」（预测数/GT 数）与「召回」（IoU 一对一匹配命中/GT）。
      加 --no_count_label 可关闭图上角标（日志仍会打印识别率等）。加 --no_auto_gt_mask 可关闭 val→masks 自动查找。
      平面面积统计（默认开启）：假定正方形像素边长 --pixel_pitch_mm（默认 1.0 毫米），按每块掩码像素数×单像素面积(mm²) 得各实例面积，
      日志输出均值、中位数；默认另存面积分布直方图 <输出名>_area_hist.png（需 pip install matplotlib；--no_area_histogram 可关）。
      加 --ask_pixel_pitch 可在终端运行时交互输入像素边长（mm），覆盖当次的 --pixel_pitch_mm。
      可视化前可去掉过小的实例：--vis_min_area_ratio>0 时去掉面积占整幅图 (H×W) 比例严格小于该值的实例。
  可选 pip install opencv-python-headless（轮廓与平滑），或 scipy（无 opencv 时平滑/闭运算回退）。

macOS (MPS): 若遇 grid_sampler_2d_backward 未实现，本脚本在 import torch 前默认设置
  PYTORCH_ENABLE_MPS_FALLBACK=1（未在环境中显式设置时）。也可手动 export 后再运行。
"""

from __future__ import annotations

import os
import sys

# 必须在 import torch 之前：MPS 对部分 backward 算子未实现，Mask2Former 反传会用到。
# 设为 1 时这些算子回退到 CPU，略慢但能完成训练/推理。
if sys.platform == "darwin" and "PYTORCH_ENABLE_MPS_FALLBACK" not in os.environ:
    os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import argparse
import inspect
import io
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 可选：与官方示例一致的增强与评估
# ---------------------------------------------------------------------------
try:
    import albumentations as A
except ImportError:
    A = None

try:
    from torchmetrics.detection.mean_ap import MeanAveragePrecision
except ImportError:
    MeanAveragePrecision = None

from transformers import (
    AutoImageProcessor,
    AutoModelForUniversalSegmentation,
    Trainer,
    TrainingArguments,
)
from transformers.trainer import EvalPrediction


@dataclass
class ModelOutput:
    class_queries_logits: torch.Tensor
    masks_queries_logits: torch.Tensor


def _pair_image_mask_files(
    image_dir: Path, mask_dir: Path
) -> list[tuple[Path, Path]]:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    images = sorted(
        p for p in image_dir.iterdir() if p.suffix.lower() in exts and p.is_file()
    )
    pairs: list[tuple[Path, Path]] = []
    for img_path in images:
        m = mask_dir / f"{img_path.stem}.png"
        if not m.is_file():
            m = mask_dir / f"{img_path.stem}.tif"
        if not m.is_file():
            m = mask_dir / f"{img_path.stem}.jpg"
        if m.is_file():
            pairs.append((img_path, m))
        else:
            logger.warning("skip (no mask): %s", img_path.name)
    return pairs


class RockInstanceFolderDataset(Dataset):
    """从文件夹或显式 (图, 掩码) 列表读取 RGB + 实例 ID 掩码（0=背景）。"""

    def __init__(
        self,
        image_dir: str | Path | None = None,
        mask_dir: str | Path | None = None,
        image_processor: AutoImageProcessor | None = None,
        augment: Any = None,
        image_height: int = 512,
        image_width: int = 512,
        pairs: list[tuple[Path, Path]] | None = None,
    ):
        if pairs is not None:
            self.pairs = list(pairs)
        else:
            if image_dir is None or mask_dir is None:
                raise ValueError("需提供 image_dir+mask_dir 或 pairs")
            self.pairs = _pair_image_mask_files(Path(image_dir), Path(mask_dir))
        if not self.pairs:
            raise FileNotFoundError(
                "未找到成对图像与掩码；请检查目录或 pairs 列表"
            )
        if image_processor is None:
            raise ValueError("image_processor 不能为空")
        self.image_processor = image_processor
        self.augment = augment
        self.image_height = image_height
        self.image_width = image_width

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        ip, mp = self.pairs[idx]
        image = np.array(Image.open(ip).convert("RGB"))
        inst = np.array(Image.open(mp))
        if inst.ndim == 3:
            inst = inst[..., 0]
        inst = inst.astype(np.int64, copy=False)
        semantic = (inst > 0).astype(np.int64)
        two_ch = np.stack([semantic, inst], axis=-1)

        if self.augment is not None:
            out = self.augment(image=image, mask=two_ch)
            image = out["image"]
            two_ch = out["mask"]

        aug_instance = two_ch[..., 1]
        pairs = np.unique(two_ch.reshape(-1, 2), axis=0)
        instance_id_to_semantic_id = {
            int(iid): int(sid) for sid, iid in pairs
        }

        model_inputs = self.image_processor(
            images=[image],
            segmentation_maps=[aug_instance],
            instance_id_to_semantic_id=instance_id_to_semantic_id,
            return_tensors="pt",
        )
        return {
            "pixel_values": model_inputs.pixel_values[0],
            "mask_labels": model_inputs.mask_labels[0],
            "class_labels": model_inputs.class_labels[0],
        }


def collate_fn(examples: list[dict[str, Any]]) -> dict[str, Any]:
    batch: dict[str, Any] = {
        "pixel_values": torch.stack([e["pixel_values"] for e in examples]),
        "class_labels": [e["class_labels"] for e in examples],
        "mask_labels": [e["mask_labels"] for e in examples],
    }
    if "pixel_mask" in examples[0]:
        batch["pixel_mask"] = torch.stack([e["pixel_mask"] for e in examples])
    return batch


def nested_cpu(tensors: Any) -> Any:
    if isinstance(tensors, (list, tuple)):
        return type(tensors)(nested_cpu(t) for t in tensors)
    if isinstance(tensors, Mapping):
        return type(tensors)({k: nested_cpu(v) for k, v in tensors.items()})
    if isinstance(tensors, torch.Tensor):
        return tensors.cpu().detach()
    return tensors


class InstanceSegEvaluator:
    """与 transformers 官方 instance-segmentation 示例一致的 mAP 计算（可选）。"""

    def __init__(
        self,
        image_processor: AutoImageProcessor,
        id2label: Mapping[int, str],
        threshold: float = 0.0,
    ):
        self.image_processor = image_processor
        self.id2label = id2label
        self.threshold = threshold
        if MeanAveragePrecision is None:
            self.metric = None
        else:
            self.metric = MeanAveragePrecision(iou_type="segm", class_metrics=True)

    def reset_metric(self) -> None:
        if self.metric is not None:
            self.metric.reset()

    def postprocess_target_batch(
        self, target_batch: tuple[Any, ...]
    ) -> list[dict[str, torch.Tensor]]:
        batch_masks, batch_labels = target_batch[0], target_batch[1]
        out: list[dict[str, torch.Tensor]] = []
        for masks, labels in zip(batch_masks, batch_labels):
            out.append(
                {
                    "masks": masks.to(dtype=torch.bool),
                    "labels": labels,
                }
            )
        return out

    def get_target_sizes(
        self, post_processed_targets: list[dict[str, torch.Tensor]]
    ) -> list[tuple[int, int]]:
        return [t["masks"].shape[-2:] for t in post_processed_targets]

    def postprocess_prediction_batch(
        self,
        prediction_batch: tuple[Any, Any],
        target_sizes: list[tuple[int, int]],
    ) -> list[dict[str, torch.Tensor]]:
        mo = ModelOutput(
            class_queries_logits=prediction_batch[0],
            masks_queries_logits=prediction_batch[1],
        )
        post = self.image_processor.post_process_instance_segmentation(
            mo,
            threshold=self.threshold,
            target_sizes=target_sizes,
            return_binary_maps=True,
        )
        preds: list[dict[str, torch.Tensor]] = []
        for image_predictions, target_size in zip(post, target_sizes):
            info = image_predictions.get("segments_info") or []
            if info:
                masks = image_predictions["segmentation"]
                if masks.dtype != torch.bool:
                    masks = (masks > 0.5).to(dtype=torch.bool)
                preds.append(
                    {
                        "masks": masks,
                        "labels": torch.tensor([x["label_id"] for x in info]),
                        "scores": torch.tensor([x["score"] for x in info]),
                    }
                )
            else:
                h, w = target_size
                preds.append(
                    {
                        "masks": torch.zeros((0, h, w), dtype=torch.bool),
                        "labels": torch.tensor([]),
                        "scores": torch.tensor([]),
                    }
                )
        return preds

    def __call__(
        self, evaluation_results: EvalPrediction, compute_result: bool = False
    ) -> dict[str, float]:
        if self.metric is None:
            return {}
        pred_batch = nested_cpu(evaluation_results.predictions)
        tgt_batch = nested_cpu(evaluation_results.label_ids)
        post_t = self.postprocess_target_batch(tgt_batch)
        sizes = self.get_target_sizes(post_t)
        post_p = self.postprocess_prediction_batch(pred_batch, sizes)
        self.metric.update(post_p, post_t)
        if not compute_result:
            return {}
        metrics = self.metric.compute()
        classes = metrics.pop("classes", None)
        map_per_class = metrics.pop("map_per_class", None)
        mar_100_per_class = metrics.pop("mar_100_per_class", None)
        if classes is not None and map_per_class is not None:
            for cid, cm, cr in zip(classes, map_per_class, mar_100_per_class or []):
                name = self.id2label.get(int(cid.item()), str(int(cid.item())))
                metrics[f"map_{name}"] = cm
                if mar_100_per_class is not None:
                    metrics[f"mar_100_{name}"] = cr
        out = {k: round(float(v.item()), 4) for k, v in metrics.items()}
        self.reset_metric()
        return out


def build_augment(train: bool) -> Any:
    if A is None:
        return None
    if train:
        return A.Compose(
            [
                A.HorizontalFlip(p=0.5),
                A.RandomBrightnessContrast(p=0.5),
                A.HueSaturationValue(p=0.1),
            ]
        )
    return A.Compose([A.NoOp()])


def run_mask2former_train(
    *,
    model_name_or_path: str = "facebook/mask2former-swin-tiny-coco-instance",
    train_images: str,
    train_masks: str,
    val_images: str = "",
    val_masks: str = "",
    output_dir: str = "./out_mask2former",
    num_queries: int | None = None,
    image_height: int = 512,
    image_width: int = 512,
    epochs: float = 10,
    batch_size: int = 2,
    lr: float = 1e-5,
    weight_decay: float = 0.05,
    warmup_ratio: float = 0.1,
    logging_steps: int = 10,
    save_steps: int = 500,
    num_workers: int = 0,
    fp16: bool = False,
) -> None:
    """
    Mask2Former 整图训练（与原先 cmd_train 一致：整图读入 → image_processor resize → Trainer）。
    num_queries：None 时使用预训练 config 默认值（COCO 为 100）；设为 180 等会扩展 query 嵌入。
    """
    if A is None:
        raise SystemExit("请先安装 albumentations: pip install albumentations")

    dev = resolve_predict_device("cuda")
    use_mps = str(dev).startswith("mps")
    if fp16 and use_mps:
        logger.warning(
            "Mac MPS 上 fp16 易导致 loss 归零、推理 0 块；已自动关闭 fp16，请用 batch_size=1 若仍 OOM"
        )
        fp16 = False

    label2id = {"background": 0, "rock": 1}
    id2label = {v: k for k, v in label2id.items()}

    model_kw: dict[str, Any] = dict(
        label2id=label2id,
        id2label=id2label,
        ignore_mismatched_sizes=True,
    )
    if num_queries is not None:
        model_kw["num_queries"] = int(num_queries)
        logger.info("num_queries=%d", int(num_queries))

    model = AutoModelForUniversalSegmentation.from_pretrained(
        model_name_or_path,
        **model_kw,
    )
    image_processor = AutoImageProcessor.from_pretrained(
        model_name_or_path,
        do_resize=True,
        size={"height": image_height, "width": image_width},
        do_reduce_labels=False,
    )

    train_images = train_images.strip()
    train_masks = train_masks.strip()
    vi, vm = (val_images or "").strip(), (val_masks or "").strip()
    if bool(vi) != bool(vm):
        raise SystemExit("验证集需同时提供 val_images 与 val_masks")

    train_ds = RockInstanceFolderDataset(
        image_dir=train_images,
        mask_dir=train_masks,
        image_processor=image_processor,
        augment=build_augment(train=True),
        image_height=image_height,
        image_width=image_width,
    )
    eval_ds = None
    if vi and vm:
        eval_ds = RockInstanceFolderDataset(
            image_dir=vi,
            mask_dir=vm,
            image_processor=image_processor,
            augment=build_augment(train=False),
            image_height=image_height,
            image_width=image_width,
        )
    logger.info("训练样本: %d", len(train_ds))
    if eval_ds is not None:
        logger.info("验证样本: %d", len(eval_ds))

    compute_metrics = None
    if eval_ds is not None and MeanAveragePrecision is not None and not use_mps:
        compute_metrics = InstanceSegEvaluator(
            image_processor, id2label, threshold=0.0
        )
    elif eval_ds is not None and use_mps:
        logger.warning(
            "Mac MPS 上验证 mAP 常为 NaN，已跳过 InstanceSegEvaluator；"
            "仍保留 eval_loss。可用 --no_val 完全关闭验证。"
        )

    ta_kwargs: dict[str, Any] = dict(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=lr,
        weight_decay=weight_decay,
        warmup_ratio=warmup_ratio,
        logging_steps=logging_steps,
        save_steps=save_steps,
        save_total_limit=3,
        remove_unused_columns=False,
        eval_do_concat_batches=False,
        batch_eval_metrics=bool(compute_metrics),
        load_best_model_at_end=bool(eval_ds and compute_metrics),
        metric_for_best_model="map_rock" if compute_metrics else None,
        greater_is_better=True,
        fp16=fp16,
        dataloader_num_workers=num_workers,
        report_to="none",
    )
    ta_sig = inspect.signature(TrainingArguments.__init__)
    if eval_ds:
        ta_kwargs["eval_steps"] = save_steps
        if "eval_strategy" in ta_sig.parameters:
            ta_kwargs["eval_strategy"] = "steps"
        else:
            ta_kwargs["evaluation_strategy"] = "steps"
    else:
        if "eval_strategy" in ta_sig.parameters:
            ta_kwargs["eval_strategy"] = "no"
        else:
            ta_kwargs["evaluation_strategy"] = "no"

    training_args = TrainingArguments(**ta_kwargs)

    tr_sig = inspect.signature(Trainer.__init__)
    trainer_kw: dict[str, Any] = dict(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=collate_fn,
        compute_metrics=compute_metrics,
    )
    if "processing_class" in tr_sig.parameters:
        trainer_kw["processing_class"] = image_processor
    else:
        trainer_kw["tokenizer"] = image_processor
    trainer = Trainer(**trainer_kw)
    trainer.train()
    trainer.save_model(output_dir)
    image_processor.save_pretrained(output_dir)
    logger.info("已保存至 %s（config 中 num_queries=%s）", output_dir, getattr(model.config, "num_queries", "?"))


def cmd_train(args: argparse.Namespace) -> None:
    nq = getattr(args, "num_queries", None)
    if nq is not None and int(nq) <= 0:
        nq = None
    run_mask2former_train(
        model_name_or_path=args.model_name_or_path,
        train_images=args.train_images,
        train_masks=args.train_masks,
        val_images=args.val_images or "",
        val_masks=args.val_masks or "",
        output_dir=args.output_dir,
        num_queries=int(nq) if nq is not None else None,
        image_height=args.image_height,
        image_width=args.image_width,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        num_workers=args.num_workers,
        fp16=args.fp16,
    )


def _mask_iou(m1: torch.Tensor, m2: torch.Tensor) -> float:
    a = m1.flatten().bool()
    b = m2.flatten().bool()
    inter = (a & b).sum().float()
    union = (a | b).sum().float()
    if union <= 0:
        return 0.0
    return (inter / union).item()


def _mask_iomin_np(m1: np.ndarray, m2: np.ndarray) -> float:
    """交集 / min(面积)，用于双次识别：较小掩码应大部分落在较大掩码内。"""
    a = np.asarray(m1, dtype=bool)
    b = np.asarray(m2, dtype=bool)
    if a.shape != b.shape:
        return 0.0
    inter = int(np.logical_and(a, b).sum())
    denom = min(int(a.sum()), int(b.sum()))
    if denom <= 0:
        return 0.0
    return float(inter) / float(denom)


def rotate_instance_label_180(label_hw: np.ndarray) -> np.ndarray:
    """将实例 ID 图绕中心旋转 180°，与 PIL Image.rotate(180) 对齐。"""
    lab = np.asarray(label_hw, dtype=np.int32)
    return np.rot90(lab, 2).copy()


def merge_instance_label_maps_hw(
    label_a: np.ndarray,
    label_b: np.ndarray,
    merge_iou: float = 0.5,
    merge_iomin: float = 0.4,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    合并两次预测（如原图 + 旋转 180° 后再旋回）的实例标签图。

    采用一对一贪心匹配（非并查集）：原图与旋转图各实例最多匹配一次，
    且需同时满足 IoU 与 IoMin（交集/较小面积），避免多块相邻岩石被并成一块。
    匹配成功视为同一块岩石（掩码取并集）；未匹配的旋转实例作为漏检补充保留。
    """
    la = np.asarray(label_a, dtype=np.int32)
    lb = np.asarray(label_b, dtype=np.int32)
    if la.shape != lb.shape:
        raise ValueError(f"label 尺寸不一致: {la.shape} vs {lb.shape}")
    h, w = la.shape[:2]

    def _collect(lab: np.ndarray) -> list[np.ndarray]:
        ids = np.unique(lab)
        ids = ids[ids > 0]
        return [(lab == int(uid)) for uid in ids]

    masks_a = _collect(la)
    masks_b = _collect(lb)
    n_a, n_b = len(masks_a), len(masks_b)
    if n_a == 0 and n_b == 0:
        out = np.zeros((h, w), dtype=np.int32)
        return out, {
            "dual_pass_pred_n_original": 0,
            "dual_pass_pred_n_rotated": 0,
            "dual_pass_pred_n_merged": 0,
            "dual_pass_added_from_rotation": 0,
            "dual_pass_merge_iou": float(merge_iou),
            "dual_pass_merge_iomin": float(merge_iomin),
            "dual_pass_merge_pairs": 0,
        }

    iou_thr = float(merge_iou)
    iomin_thr = float(merge_iomin)
    candidates: list[tuple[float, int, int]] = []
    for i in range(n_a):
        for j in range(n_b):
            iou = _mask_iou_np(masks_a[i], masks_b[j])
            if iou < iou_thr:
                continue
            iomin = _mask_iomin_np(masks_a[i], masks_b[j])
            if iomin < iomin_thr:
                continue
            candidates.append((iou, i, j))
    candidates.sort(key=lambda x: x[0], reverse=True)

    matched_a: set[int] = set()
    matched_b: set[int] = set()
    pairs: list[tuple[int, int]] = []
    for _iou, i, j in candidates:
        if i in matched_a or j in matched_b:
            continue
        matched_a.add(i)
        matched_b.add(j)
        pairs.append((i, j))

    out = np.zeros((h, w), dtype=np.int32)
    next_id = 0

    def _assign(mask: np.ndarray) -> None:
        nonlocal next_id
        if not mask.any():
            return
        next_id += 1
        out[mask] = next_id

    for i, j in pairs:
        _assign(np.logical_or(masks_a[i], masks_b[j]))
    for i in range(n_a):
        if i not in matched_a:
            _assign(masks_a[i])
    added_from_rot = 0
    for j in range(n_b):
        if j not in matched_b:
            _assign(masks_b[j])
            added_from_rot += 1

    merged_n = int(out.max()) if out.size else 0
    info = {
        "dual_pass_pred_n_original": n_a,
        "dual_pass_pred_n_rotated": n_b,
        "dual_pass_pred_n_merged": merged_n,
        "dual_pass_added_from_rotation": added_from_rot,
        "dual_pass_merge_iou": iou_thr,
        "dual_pass_merge_iomin": iomin_thr,
        "dual_pass_merge_pairs": len(pairs),
        "dual_pass_merge_strategy": "one_to_one_greedy",
    }
    logger.info(
        "双次识别合并(180°): 原图 %d + 旋转 %d → 合并 %d（配对 %d，旋转独有 +%d，IoU≥%.2f IoMin≥%.2f）",
        n_a,
        n_b,
        merged_n,
        len(pairs),
        added_from_rot,
        iou_thr,
        iomin_thr,
    )
    return out, info


def _mask_centroid(m: torch.Tensor) -> tuple[float, float] | None:
    """返回 (cx, cy)，空掩码返回 None。"""
    idx = torch.nonzero(m.bool(), as_tuple=False)
    if idx.numel() == 0:
        return None
    cy = idx[:, 0].float().mean().item()
    cx = idx[:, 1].float().mean().item()
    return (cx, cy)


def _dilate_touch_any(a: np.ndarray, b: np.ndarray, gap_px: int) -> bool:
    """a,b 为 bool HxW；小间隙两侧碎片膨胀后是否相交。"""
    if gap_px <= 0:
        return bool((a & b).any())
    try:
        import cv2

        k = 2 * gap_px + 1
        kernel = np.ones((k, k), dtype=np.uint8)
        au = (a.astype(np.uint8) * 255)
        bu = (b.astype(np.uint8) * 255)
        da = cv2.dilate(au, kernel)
        return bool(((da > 0) & b).any() or ((a & (cv2.dilate(bu, kernel) > 0)).any()))
    except ImportError:
        pass
    try:
        from scipy.ndimage import binary_dilation

        st = np.ones((2 * gap_px + 1, 2 * gap_px + 1), dtype=bool)
        return bool((binary_dilation(a, structure=st) & b).any()) or bool(
            (binary_dilation(b, structure=st) & a).any()
        )
    except ImportError:
        return False


def _nms_instance_masks(
    seg: torch.Tensor,
    segments_info: list[dict[str, Any]],
    iou_threshold: float,
) -> tuple[torch.Tensor, list[dict[str, Any]]]:
    """同类实例间按分数贪心 NMS，去掉高 IoU 的重复 query 预测。"""
    if seg.dim() != 3 or seg.shape[0] == 0:
        return seg, segments_info
    n = seg.shape[0]
    masks = [
        (seg[i] > 0.5).bool().cpu() if seg.dtype != torch.bool else seg[i].bool().cpu()
        for i in range(n)
    ]
    scores = [float(s.get("score", 0.0)) for s in segments_info]
    labels = [int(s.get("label_id", 0)) for s in segments_info]
    order = sorted(range(n), key=lambda i: scores[i], reverse=True)
    keep_idx: list[int] = []
    for i in order:
        ok = True
        for j in keep_idx:
            if labels[i] != labels[j]:
                continue
            if _mask_iou(masks[i], masks[j]) >= iou_threshold:
                ok = False
                break
        if ok:
            keep_idx.append(i)
    keep_idx.sort()
    if len(keep_idx) == n:
        return seg, segments_info
    new_seg = torch.stack([masks[i] for i in keep_idx], dim=0).to(
        dtype=seg.dtype if seg.dtype != torch.bool else torch.float32
    )
    if seg.dtype != torch.bool:
        new_seg = new_seg.float()
    new_info = []
    for k, i in enumerate(keep_idx):
        d = dict(segments_info[i])
        d["id"] = k
        new_info.append(d)
    return new_seg, new_info


def _merge_fragment_masks(
    seg: torch.Tensor,
    segments_info: list[dict[str, Any]],
    gap_px: int,
    max_centroid_dist_frac: float,
) -> tuple[torch.Tensor, list[dict[str, Any]]]:
    """
    将「同一语义类、空间上应属一块岩石」的多个子掩码（如左半/右半）合并为一个。
    条件：质心距离 < max_centroid_dist_frac * min(H,W)，且（IoU>0 或 膨胀后相交）。
    """
    if seg.dim() != 3 or seg.shape[0] <= 1:
        return seg, segments_info
    n = seg.shape[0]
    h, w = seg.shape[-2:]
    min_side = float(min(h, w))
    max_d = max_centroid_dist_frac * min_side

    masks = [
        (seg[i] > 0.5).bool().cpu() if seg.dtype != torch.bool else seg[i].bool().cpu()
        for i in range(n)
    ]
    labels = [int(s.get("label_id", 0)) for s in segments_info]
    cents = [_mask_centroid(m) for m in masks]

    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(n):
        for j in range(i + 1, n):
            if labels[i] != labels[j]:
                continue
            if cents[i] is None or cents[j] is None:
                continue
            dx = cents[i][0] - cents[j][0]
            dy = cents[i][1] - cents[j][1]
            if (dx * dx + dy * dy) ** 0.5 > max_d:
                continue
            iou = _mask_iou(masks[i], masks[j])
            if iou > 0.02:
                union(i, j)
                continue
            if gap_px > 0:
                ai = masks[i].numpy()
                bj = masks[j].numpy()
                if _dilate_touch_any(ai, bj, gap_px) or _dilate_touch_any(bj, ai, gap_px):
                    union(i, j)

    groups: dict[int, list[int]] = {}
    for i in range(n):
        r = find(i)
        groups.setdefault(r, []).append(i)

    new_masks: list[torch.Tensor] = []
    new_info: list[dict[str, Any]] = []
    for _, idxs in groups.items():
        um = masks[idxs[0]].clone()
        for k in idxs[1:]:
            um = um | masks[k]
        sc = max(float(segments_info[i].get("score", 0.0)) for i in idxs)
        lb = labels[idxs[0]]
        new_masks.append(um)
        new_info.append(
            {
                "id": len(new_info),
                "label_id": lb,
                "score": sc,
                "was_fused": len(idxs) > 1,
            }
        )

    out = torch.stack(new_masks, dim=0)
    if seg.dtype != torch.bool:
        out = out.float()
    return out, new_info


def _refine_instance_masks_for_visualization(
    seg: torch.Tensor,
    segments_info: list[dict[str, Any]],
    *,
    nms_iou: float,
    merge_fragments: bool,
    merge_gap_px: int,
    merge_centroid_frac: float,
) -> tuple[torch.Tensor, list[dict[str, Any]]]:
    """
    Mask2Former 常对同一物体输出多个 query 的部分掩码（视觉上像左右两个圈）。
    先做 NMS 去重，再按质心距离 + 膨胀相交合并碎片，最后再 NMS。
    """
    if seg.dim() != 3:
        return seg, segments_info
    if len(segments_info) != seg.shape[0]:
        logger.warning(
            "segments_info 与 segmentation 数量不一致，跳过实例后处理"
        )
        return seg, segments_info
    n0 = seg.shape[0]
    seg2, info2 = _nms_instance_masks(seg, segments_info, nms_iou)
    if merge_fragments and seg2.shape[0] > 1:
        seg2, info2 = _merge_fragment_masks(
            seg2,
            info2,
            gap_px=merge_gap_px,
            max_centroid_dist_frac=merge_centroid_frac,
        )
        seg2, info2 = _nms_instance_masks(seg2, info2, nms_iou)
    n1 = seg2.shape[0]
    if n1 != n0:
        logger.info("实例后处理: %d → %d 个掩码（NMS + 碎片合并）", n0, n1)
    return seg2, info2


def _edge_thickness_by_short_edge(short_edge_px: int) -> int:
    """
    按原图短边 min(H,W) 分档选轮廓线宽（像素），避免大图上过细、小图上过粗。
    分档：短边 ≤768 → 2；≤2200 → 8；更大 → 12。
    """
    s = max(1, int(short_edge_px))
    if s <= 768:
        return 2
    if s <= 2200:
        return 8
    return 12


def _prepare_mask_for_contour_vis(
    mbool: np.ndarray,
    *,
    close_px: int,
    smooth_sigma: float,
) -> np.ndarray:
    """
    在提取轮廓前 optional 处理二值掩码：闭运算弥合细小缝隙，高斯平滑减轻锯齿折线。
    优先 OpenCV；若无则尝试 scipy；两者皆无时原样返回并可能打日志。
    """
    if not mbool.any():
        return mbool
    mbool = mbool.astype(bool, copy=False)

    try:
        import cv2

        u8 = (mbool.astype(np.uint8) * 255)
        if close_px >= 3:
            k = close_px if close_px % 2 == 1 else close_px + 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
            u8 = cv2.morphologyEx(u8, cv2.MORPH_CLOSE, kernel)
        if smooth_sigma > 0:
            u8 = cv2.GaussianBlur(u8, (0, 0), float(smooth_sigma))
            _, u8 = cv2.threshold(u8, 127, 255, cv2.THRESH_BINARY)
        return u8 > 127
    except ImportError:
        pass

    try:
        from scipy import ndimage

        m = mbool.astype(np.float32)
        if close_px >= 3:
            k = close_px if close_px % 2 == 1 else close_px + 1
            footprint = np.ones((k, k), dtype=bool)
            m = ndimage.binary_closing(m > 0.5, structure=footprint).astype(
                np.float32
            )
        if smooth_sigma > 0:
            m = ndimage.gaussian_filter(m, sigma=float(smooth_sigma))
            return m >= 0.5
        return m > 0.5
    except ImportError:
        if close_px >= 3 or smooth_sigma > 0:
            logger.warning(
                "未安装 opencv / scipy，跳过 mask_close_px / contour_smooth_sigma"
            )
        return mbool


def _blend_rgb_overlay(
    canvas: np.ndarray,
    mask: np.ndarray,
    color_rgb: np.ndarray,
    alpha: float,
) -> None:
    """canvas: float32 HxWx3，就地混合；mask: bool HxW；color_rgb: float32 (3,)。"""
    if alpha <= 0.0 or not np.any(mask):
        return
    a = float(alpha)
    inv = 1.0 - a
    c = color_rgb.reshape(1, 3)
    m = mask
    canvas[m] = canvas[m] * inv + c * a


def _draw_instance_outlines_on_rgb(
    rgb: np.ndarray,
    seg: torch.Tensor,
    rng: np.random.Generator,
    line_thickness: int = 2,
    *,
    mask_close_px: int = 0,
    contour_smooth_sigma: float = 0.0,
    slope_hatch: bool = True,
    overlay_alpha: float = 0.55,
) -> np.ndarray:
    """
    在 RGB 原图（uint8, HxWx3）上为每个实例掩码绘制外轮廓，便于叠在原图上比对。
    优先使用 OpenCV findContours；未安装时用 4-邻域腐蚀得到单像素边界。
    slope_hatch=True（默认）时在区域内画与轮廓同色的斜线填充。
    overlay_alpha：斜线与轮廓相对底图的不透明度，0~1，越小底图越清晰。
    """
    overlay = np.ascontiguousarray(rgb.copy())
    thick = max(1, int(line_thickness))
    yy, xx = np.indices(overlay.shape[:2])
    alpha = float(np.clip(overlay_alpha, 0.0, 1.0))

    try:
        import cv2

        h, w = overlay.shape[:2]
        canvas = overlay.astype(np.float32, copy=True)

        def stroke_mask(mbool: np.ndarray, color_rgb_f: np.ndarray) -> None:
            if not mbool.any():
                return
            mv = _prepare_mask_for_contour_vis(
                mbool,
                close_px=mask_close_px,
                smooth_sigma=contour_smooth_sigma,
            )
            if slope_hatch:
                # 条纹间距随线宽增大，避免粗笔刷膨胀后铺满整块掩码像「染色」
                hatch_step = max(10, thick * 4)
                hatch = (((xx + yy) % hatch_step) == 0) & mv
                if thick > 1:
                    kernel = np.ones((thick, thick), dtype=np.uint8)
                    hatch_u8 = (hatch.astype(np.uint8) * 255)
                    hatch = cv2.dilate(hatch_u8, kernel) > 0
                    hatch = hatch & mv
                _blend_rgb_overlay(canvas, hatch, color_rgb_f, alpha)
            u8 = (mv.astype(np.uint8) * 255)
            contours, _ = cv2.findContours(
                u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            stroke = np.zeros((h, w), dtype=np.uint8)
            cv2.drawContours(stroke, contours, -1, 255, thick)
            _blend_rgb_overlay(canvas, stroke > 0, color_rgb_f, alpha)

        if seg.dim() == 3:
            for i in range(seg.shape[0]):
                m = seg[i]
                if m.dtype != torch.bool:
                    m = m > 0.5
                mv = m.cpu().numpy()
                c = rng.integers(0, 256, size=3, dtype=np.uint8)
                stroke_mask(mv, c.astype(np.float32))
        elif seg.dim() == 2:
            sid = seg.cpu().numpy()
            for uid in np.unique(sid):
                if uid <= 0:
                    continue
                mv = sid == uid
                c = rng.integers(0, 256, size=3, dtype=np.uint8)
                stroke_mask(mv, c.astype(np.float32))
        else:
            raise RuntimeError(f"未知的 segmentation 形状: {tuple(seg.shape)}")

        return np.clip(canvas, 0.0, 255.0).astype(np.uint8)
    except ImportError:
        pass

    def outer_edge_4(m: np.ndarray) -> np.ndarray:
        m = m.astype(bool)
        if not m.any():
            return m
        er = np.zeros_like(m, dtype=bool)
        er[1:-1, 1:-1] = (
            m[1:-1, 1:-1]
            & m[:-2, 1:-1]
            & m[2:, 1:-1]
            & m[1:-1, :-2]
            & m[1:-1, 2:]
        )
        return m & ~er

    def thicken_hatch_binary(hatch: np.ndarray, mask: np.ndarray) -> np.ndarray:
        if thick <= 1:
            return hatch & mask
        out = hatch.copy()
        for _ in range(thick - 1):
            dil = out.copy()
            dil[1:, :] |= out[:-1, :]
            dil[:-1, :] |= out[1:, :]
            dil[:, 1:] |= out[:, :-1]
            dil[:, :-1] |= out[:, 1:]
            out = dil
        return out & mask

    canvas_fb = overlay.astype(np.float32, copy=True)

    if seg.dim() == 3:
        for i in range(seg.shape[0]):
            m = seg[i]
            if m.dtype != torch.bool:
                m = m > 0.5
            mv = m.cpu().numpy()
            if not mv.any():
                continue
            mv = _prepare_mask_for_contour_vis(
                mv,
                close_px=mask_close_px,
                smooth_sigma=contour_smooth_sigma,
            )
            c = rng.integers(0, 256, size=3, dtype=np.uint8).astype(np.float32)
            if slope_hatch:
                hs = max(10, thick * 4)
                hatch = (((xx + yy) % hs) == 0) & mv
                hatch = thicken_hatch_binary(hatch, mv)
                _blend_rgb_overlay(canvas_fb, hatch, c, alpha)
            edge = outer_edge_4(mv)
            _blend_rgb_overlay(canvas_fb, edge, c, alpha)
    elif seg.dim() == 2:
        sid = seg.cpu().numpy()
        for uid in np.unique(sid):
            if uid <= 0:
                continue
            mv = sid == uid
            mv = _prepare_mask_for_contour_vis(
                mv,
                close_px=mask_close_px,
                smooth_sigma=contour_smooth_sigma,
            )
            c = rng.integers(0, 256, size=3, dtype=np.uint8).astype(np.float32)
            if slope_hatch:
                hs = max(10, thick * 4)
                hatch = (((xx + yy) % hs) == 0) & mv
                hatch = thicken_hatch_binary(hatch, mv)
                _blend_rgb_overlay(canvas_fb, hatch, c, alpha)
            edge = outer_edge_4(mv)
            _blend_rgb_overlay(canvas_fb, edge, c, alpha)
    else:
        raise RuntimeError(f"未知的 segmentation 形状: {tuple(seg.shape)}")

    return np.clip(canvas_fb, 0.0, 255.0).astype(np.uint8)


def _build_predict_visualization(
    rgb_orig: np.ndarray,
    seg: torch.Tensor,
    predict_vis_mode: str,
    rng: np.random.Generator,
    edge_thickness: int,
    *,
    mask_close_px: int = 0,
    contour_smooth_sigma: float = 0.0,
    slope_hatch: bool = True,
    overlay_alpha: float = 0.55,
) -> np.ndarray:
    """由 seg 生成 RGB uint8 可视化图。"""
    orig_h, orig_w = rgb_orig.shape[:2]
    if predict_vis_mode == "overlay_edges":
        return _draw_instance_outlines_on_rgb(
            rgb_orig,
            seg,
            rng,
            line_thickness=edge_thickness,
            mask_close_px=mask_close_px,
            contour_smooth_sigma=contour_smooth_sigma,
            slope_hatch=slope_hatch,
            overlay_alpha=overlay_alpha,
        )
    vis = np.zeros((orig_h, orig_w, 3), dtype=np.uint8)
    if seg.dim() == 3:
        for i in range(seg.shape[0]):
            m = seg[i]
            if m.dtype != torch.bool:
                m = m > 0.5
            mv = m.cpu().numpy()
            color = rng.integers(64, 256, size=3, dtype=np.uint8)
            vis[mv] = color
    elif seg.dim() == 2:
        sid = seg.cpu().numpy()
        for uid in np.unique(sid):
            if uid <= 0:
                continue
            mv = sid == uid
            color = rng.integers(64, 256, size=3, dtype=np.uint8)
            vis[mv] = color
    else:
        raise RuntimeError(f"未知的 segmentation 形状: {tuple(seg.shape)}")
    return vis


def _filter_instances_for_visualization(
    seg: torch.Tensor,
    segments_info: list[dict[str, Any]],
    *,
    min_area_ratio: float = 0.0,
) -> tuple[torch.Tensor, list[dict[str, Any]]]:
    """
    可视化前按相对整图面积过滤实例，减轻碎线、杂轮廓。
    实例置信度仅由 post_process 的 threshold 控制。
    min_area_ratio>0 时：去掉面积占整幅图 (H×W) 比例 **严格小于** 该值的实例
    （即仅保留 area/(H*W) >= min_area_ratio 的实例）。
    """
    if seg.dim() != 3 or seg.shape[0] == 0:
        return seg, segments_info
    n = seg.shape[0]
    h, w = int(seg.shape[-2]), int(seg.shape[-1])
    image_area = float(max(1, h * w))
    use_ratio = float(min_area_ratio) > 0.0
    if not use_ratio:
        return seg, segments_info
    keep: list[int] = []
    for i in range(n):
        m = seg[i]
        if m.dtype != torch.bool:
            m = m > 0.5
        area = int(m.sum().item())
        if (area / image_area) < float(min_area_ratio):
            continue
        keep.append(i)
    if len(keep) == n:
        return seg, segments_info
    if not keep:
        h, w = seg.shape[-2:]
        return torch.zeros((0, h, w), dtype=seg.dtype, device=seg.device), []
    seg2 = seg[keep]
    info2 = [segments_info[i] for i in keep] if len(segments_info) == n else []
    logger.info(
        "可视化过滤实例: %d → %d（min_area_ratio=%s）",
        n,
        len(keep),
        f"{float(min_area_ratio):.6g}",
    )
    return seg2, info2


def _connected_component_patches(mask: np.ndarray) -> list[tuple[int, int, np.ndarray]]:
    """将 bool 掩码拆为若干连通域，返回 [(局部 y0, 局部 x0, patch), ...]。"""
    m = mask.astype(bool, copy=False)
    if not m.any():
        return []
    labels: np.ndarray
    fg_ids: list[int]
    try:
        import cv2

        n_cc, labels = cv2.connectedComponents(m.astype(np.uint8))
        if n_cc <= 2:
            return [(0, 0, m)]
        fg_ids = list(range(1, n_cc))
    except ImportError:
        try:
            from scipy import ndimage

            labels, n_fg = ndimage.label(m)
            if n_fg <= 1:
                return [(0, 0, m)]
            fg_ids = list(range(1, n_fg + 1))
        except ImportError:
            return [(0, 0, m)]

    patches: list[tuple[int, int, np.ndarray]] = []
    for label_id in fg_ids:
        comp = labels == label_id
        if not comp.any():
            continue
        ys, xs = np.nonzero(comp)
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        patches.append((y0, x0, comp[y0:y1, x0:x1].astype(bool, copy=False)))
    return patches if patches else [(0, 0, m)]


def _split_instance_seg_by_connected_components(
    seg: torch.Tensor,
    segments_info: list[dict[str, Any]],
) -> tuple[torch.Tensor, list[dict[str, Any]], int, int]:
    """
    若单个实例掩码含多个互不相连区域，拆成多个实例（在面积筛选前调用）。
    返回 (新 seg, 新 info, 被拆分的原实例数, 新增实例数)。
    """
    if seg.dim() != 3 or seg.shape[0] == 0:
        return seg, segments_info, 0, 0
    h, w = int(seg.shape[-2]), int(seg.shape[-1])
    n = int(seg.shape[0])
    new_masks: list[torch.Tensor] = []
    new_info: list[dict[str, Any]] = []
    n_split_src = 0
    n_added = 0

    for i in range(n):
        m = seg[i]
        if m.dtype != torch.bool:
            m = m > 0.5
        m_np = m.cpu().numpy()
        parts = _connected_component_patches(m_np)
        score = float(segments_info[i].get("score", 0.0)) if i < len(segments_info) else 0.0
        label_id = int(segments_info[i].get("label_id", 1)) if i < len(segments_info) else 1
        if len(parts) <= 1:
            dy, dx, part = parts[0]
            full = np.zeros((h, w), dtype=bool)
            ph, pw = part.shape
            full[dy : dy + ph, dx : dx + pw] = part
            new_masks.append(torch.from_numpy(full))
            new_info.append({"label_id": label_id, "score": score, "id": len(new_info)})
            continue
        n_split_src += 1
        n_added += len(parts) - 1
        for dy, dx, part in parts:
            if not part.any():
                continue
            full = np.zeros((h, w), dtype=bool)
            ph, pw = part.shape
            full[dy : dy + ph, dx : dx + pw] = part
            new_masks.append(torch.from_numpy(full))
            new_info.append({"label_id": label_id, "score": score, "id": len(new_info)})

    if not new_masks:
        return torch.zeros((0, h, w), dtype=seg.dtype, device=seg.device), [], n_split_src, n_added
    seg2 = torch.stack(new_masks, dim=0)
    if seg.dtype != torch.bool:
        seg2 = seg2.to(dtype=seg.dtype, device=seg.device)
    else:
        seg2 = seg2.to(device=seg.device)
    return seg2, new_info, n_split_src, n_added


def _iter_cjk_font_candidate_paths() -> list[Path]:
    """常见 Windows / macOS / Linux 中文字体路径（含 Supplemental、用户字体目录）。"""
    windir = Path(os.environ.get("WINDIR", r"C:\Windows"))
    static = [
        windir / "Fonts" / "msyh.ttc",
        windir / "Fonts" / "msyhbd.ttc",
        windir / "Fonts" / "simhei.ttf",
        windir / "Fonts" / "simsun.ttc",
        windir / "Fonts" / "msyh.ttf",
        Path("/System/Library/Fonts/PingFang.ttc"),
        Path("/System/Library/Fonts/STHeiti Light.ttc"),
        Path("/System/Library/Fonts/STHeiti Medium.ttc"),
        Path("/System/Library/Fonts/Hiragino Sans GB.ttc"),
        Path("/Library/Fonts/Microsoft/SimHei.ttf"),
        Path("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc"),
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        Path("/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc"),
    ]
    out: list[Path] = [p for p in static if p.is_file()]
    scan_dirs = [
        windir / "Fonts",
        Path("/System/Library/Fonts"),
        Path("/System/Library/Fonts/Supplemental"),
        Path("/Library/Fonts"),
        Path("/Library/Fonts/Microsoft"),
        Path.home() / "Library/Fonts",
    ]
    keys = (
        "pingfang",
        "stheit",
        "hiragino sans gb",
        "songti",
        "kaiti",
        "simhei",
        "simsun",
        "msyh",
        "yahei",
        "notosanscjk",
        "noto sans cjk",
        "wqy",
        "sourcehansans",
        "source han",
        "arial unicode",
    )
    seen = {p.resolve() for p in out}
    for d in scan_dirs:
        if not d.is_dir():
            continue
        try:
            for p in d.iterdir():
                if not p.is_file():
                    continue
                if p.suffix.lower() not in (".ttf", ".ttc", ".otf"):
                    continue
                low = p.name.lower()
                if any(k in low for k in keys):
                    rp = p.resolve()
                    if rp not in seen:
                        seen.add(rp)
                        out.append(p)
        except OSError:
            continue
    return out


def _load_predict_count_font(size: int = 24) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """优先加载可显示中文的 TrueType；失败则退回默认位图字体（中文会显示为方框）。"""
    explicit = (os.environ.get("ROCK_CJK_FONT") or "").strip()
    if explicit:
        try:
            return ImageFont.truetype(explicit, size=size)
        except OSError:
            logger.warning("ROCK_CJK_FONT 无法加载: %s", explicit)
    tried = 0
    for p in _iter_cjk_font_candidate_paths():
        tried += 1
        try:
            return ImageFont.truetype(str(p), size=size)
        except OSError:
            continue
    logger.warning(
        "未找到可用的中文字体文件（已尝试 %d 个路径），角标中文将显示为方框；"
        "可设置环境变量 ROCK_CJK_FONT=/path/to/xxx.ttf 或安装系统/思源黑体等字体。",
        tried,
    )
    return ImageFont.load_default()


def _matplotlib_cjk_fontproperties() -> Any | None:
    try:
        from matplotlib import font_manager as fm
    except ImportError:
        return None
    explicit = (os.environ.get("ROCK_CJK_FONT") or "").strip()
    if explicit and Path(explicit).is_file():
        try:
            return fm.FontProperties(fname=explicit)
        except OSError:
            pass
    for p in _iter_cjk_font_candidate_paths():
        try:
            return fm.FontProperties(fname=str(p))
        except OSError:
            continue
    return None


def _instance_areas_mm2_from_masks(seg: torch.Tensor, pixel_pitch_mm: float) -> list[float]:
    """各实例平面面积（mm²）；假定正方形像素，边长 pixel_pitch_mm（毫米）。"""
    if seg.numel() == 0 or seg.shape[0] == 0:
        return []
    pitch = float(pixel_pitch_mm)
    if pitch <= 0:
        return []
    nm = seg > 0.5 if seg.dtype != torch.bool else seg
    mm2_per_px = pitch * pitch
    return [float(int(nm[i].sum().item()) * mm2_per_px) for i in range(nm.shape[0])]


def _area_histogram_png_bytes(
    areas_mm2: list[float],
    *,
    pixel_pitch_mm: float,
    bins: int = 24,
) -> bytes | None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("未安装 matplotlib，跳过面积分布图（可 pip install matplotlib）")
        return None

    fp = _matplotlib_cjk_fontproperties()
    fkw = {"fontproperties": fp} if fp is not None else {}

    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    if not areas_mm2:
        ax.text(0.5, 0.5, "无岩石实例", ha="center", va="center", fontsize=12, **fkw)
        ax.set_axis_off()
    else:
        n_bins = max(5, min(int(bins), max(5, len(areas_mm2))))
        ax.hist(areas_mm2, bins=n_bins, color="steelblue", edgecolor="white", alpha=0.92)
        ax.set_xlabel("平面面积 / mm²", fontsize=10, **fkw)
        ax.set_ylabel("块数", fontsize=10, **fkw)
        ax.set_title(
            f"面积分布（假定正方形像素边长 {pixel_pitch_mm:g} mm）",
            fontsize=11,
            **fkw,
        )
        am = float(np.mean(areas_mm2))
        md = float(np.median(areas_mm2))
        ax.axvline(
            am,
            color="darkorange",
            linestyle="--",
            linewidth=1.5,
            label=f"均值 {am:.1f} mm²",
        )
        ax.axvline(
            md,
            color="seagreen",
            linestyle=":",
            linewidth=1.5,
            label=f"中位数 {md:.1f} mm²",
        )
        leg_kw: dict[str, Any] = {"loc": "upper right", "fontsize": 8}
        if fp is not None:
            leg_kw["prop"] = fp
        ax.legend(**leg_kw)
        ax.grid(axis="y", alpha=0.35)
    buf = io.BytesIO()
    fig.tight_layout()
    fig.savefig(buf, format="png", dpi=140)
    plt.close(fig)
    return buf.getvalue()


def _contour_points_from_mask(
    mask: np.ndarray,
) -> tuple[np.ndarray | None, float | None]:
    """提取最大外轮廓全部顶点 (N×2) 与周长 px。"""
    try:
        import cv2
    except ImportError:
        return None, None
    u8 = (np.asarray(mask, dtype=bool).astype(np.uint8) * 255)
    contours, _ = cv2.findContours(u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None, None
    contour = max(contours, key=cv2.contourArea)
    perimeter_px = float(cv2.arcLength(contour, True))
    pts = contour.reshape(-1, 2).astype(np.float64)
    return pts, perimeter_px


def _convex_hull_xy(pts: np.ndarray) -> np.ndarray:
    try:
        import cv2
    except ImportError:
        return pts
    if len(pts) < 3:
        return pts
    hull = cv2.convexHull(pts.astype(np.float32))
    return hull.reshape(-1, 2).astype(np.float64)


def _max_diameter_on_points(pts: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """点集凸包上最远两点（直径）及端点坐标。"""
    hull = _convex_hull_xy(pts)
    n = len(hull)
    if n == 0:
        z = np.zeros(2, dtype=np.float64)
        return 0.0, z, z
    if n == 1:
        return 0.0, hull[0], hull[0]
    best_d2 = -1.0
    best_i, best_j = 0, 1
    for i in range(n):
        for j in range(i + 1, n):
            dx = float(hull[i, 0] - hull[j, 0])
            dy = float(hull[i, 1] - hull[j, 1])
            d2 = dx * dx + dy * dy
            if d2 > best_d2:
                best_d2 = d2
                best_i, best_j = i, j
    return float(np.sqrt(best_d2)), hull[best_i], hull[best_j]


def _axes_from_enclosing_and_inscribed_circles(
    mask: np.ndarray,
    contour_pts: np.ndarray | None,
) -> tuple[float | None, float | None, float | None, np.ndarray | None, np.ndarray | None]:
    """
    长轴：最小外接圆直径，等价于轮廓（凸包）上最远两点的欧氏距离。
    短轴：最大内接圆直径（掩码内距离变换峰值 × 2）。
    朝向：长轴两端点连线相对水平轴逆时针角度（0~180°）。
    """
    try:
        import cv2
    except ImportError:
        return None, None, None, None, None
    if contour_pts is None or len(contour_pts) == 0:
        return None, None, None, None, None

    _center, r_out = cv2.minEnclosingCircle(contour_pts.astype(np.float32))
    major_px, p1, p2 = _max_diameter_on_points(contour_pts)
    if major_px <= 0:
        major_px = 2.0 * float(r_out)
    dx = float(p2[0] - p1[0])
    dy = float(p2[1] - p1[1])
    orient_deg = float(np.degrees(np.arctan2(dy, dx)) % 180.0)

    u8 = (np.asarray(mask, dtype=bool).astype(np.uint8) * 255)
    dist = cv2.distanceTransform(u8, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    minor_px = 2.0 * float(dist.max()) if dist.size else None

    return major_px, minor_px, orient_deg, p1, p2


def _shape_metrics_from_binary_mask(
    mask: np.ndarray,
    *,
    pixel_pitch_mm: float | None = None,
) -> dict[str, Any]:
    """
    单实例二值掩码的形态指标：主轴/短轴长度、主轴朝向、磨圆度。
    长轴 = 最小外接圆直径（轮廓最远两点距离）；短轴 = 最大内接圆直径。
    磨圆度 = 4*pi*A/P^2（完美圆=1）；主轴朝向为长轴相对水平轴逆时针角度（0~180°）。
    """
    mask = np.asarray(mask, dtype=bool)
    area_px = int(np.count_nonzero(mask))
    pitch = float(pixel_pitch_mm) if pixel_pitch_mm and float(pixel_pitch_mm) > 0 else None
    empty: dict[str, Any] = {
        "area_px": area_px,
        "major_axis_px": None,
        "minor_axis_px": None,
        "major_axis_mm": None,
        "minor_axis_mm": None,
        "major_axis_orientation_deg": None,
        "major_axis_x1_px": None,
        "major_axis_y1_px": None,
        "major_axis_x2_px": None,
        "major_axis_y2_px": None,
        "roundness": None,
    }
    if area_px <= 0:
        return empty

    major_px: float | None = None
    minor_px: float | None = None
    orient_deg: float | None = None
    perimeter_px: float | None = None

    contour_pts, perimeter_px = _contour_points_from_mask(mask)
    p1: np.ndarray | None = None
    p2: np.ndarray | None = None
    if contour_pts is not None:
        major_px, minor_px, orient_deg, p1, p2 = _axes_from_enclosing_and_inscribed_circles(
            mask, contour_pts
        )

    roundness: float | None = None
    if perimeter_px is not None and perimeter_px > 0:
        roundness = float(4.0 * np.pi * area_px / (perimeter_px * perimeter_px))
        roundness = min(1.0, roundness)

    return {
        "area_px": area_px,
        "major_axis_px": round(major_px, 3) if major_px is not None else None,
        "minor_axis_px": round(minor_px, 3) if minor_px is not None else None,
        "major_axis_mm": round(major_px * pitch, 4) if major_px is not None and pitch else None,
        "minor_axis_mm": round(minor_px * pitch, 4) if minor_px is not None and pitch else None,
        "major_axis_orientation_deg": round(orient_deg, 2) if orient_deg is not None else None,
        "major_axis_x1_px": round(float(p1[0]), 2) if p1 is not None else None,
        "major_axis_y1_px": round(float(p1[1]), 2) if p1 is not None else None,
        "major_axis_x2_px": round(float(p2[0]), 2) if p2 is not None else None,
        "major_axis_y2_px": round(float(p2[1]), 2) if p2 is not None else None,
        "roundness": round(roundness, 4) if roundness is not None else None,
    }


def instance_shape_metrics_from_label_map(
    label_hw: np.ndarray,
    pixel_pitch_mm: float | None = None,
) -> list[dict[str, Any]]:
    """由实例 ID 图逐块计算形态指标（0=背景，1..K=实例）。"""
    label_hw = np.asarray(label_hw, dtype=np.int32)
    ids = np.unique(label_hw)
    ids = ids[ids > 0]
    ids.sort()
    pitch = float(pixel_pitch_mm) if pixel_pitch_mm and float(pixel_pitch_mm) > 0 else None
    rows: list[dict[str, Any]] = []
    for iid in ids.tolist():
        sm = _shape_metrics_from_binary_mask(label_hw == int(iid), pixel_pitch_mm=pitch)
        sm["instance_id"] = int(iid)
        rows.append(sm)
    return rows


def instance_shape_metrics_from_mask_stack(
    seg: torch.Tensor,
    pixel_pitch_mm: float | None = None,
) -> list[dict[str, Any]]:
    """由 Mask2Former 实例掩码堆栈逐块计算形态指标。"""
    if seg.numel() == 0 or seg.ndim < 3 or seg.shape[0] == 0:
        return []
    pitch = float(pixel_pitch_mm) if pixel_pitch_mm and float(pixel_pitch_mm) > 0 else None
    rows: list[dict[str, Any]] = []
    for i in range(int(seg.shape[0])):
        m = seg[i]
        if m.dtype != torch.bool:
            m = m > 0.5
        sm = _shape_metrics_from_binary_mask(m.cpu().numpy(), pixel_pitch_mm=pitch)
        sm["instance_id"] = i + 1
        rows.append(sm)
    return rows


def rock_area_statistics_from_label_map(
    label_hw: np.ndarray,
    pixel_pitch_mm: float,
    *,
    area_histogram: bool = True,
) -> dict[str, Any]:
    """
    由单通道实例 ID 图（0=背景，1..K=实例）计算与 predict 一致的平面面积统计（mm²）及可选直方图 PNG 字节。
    假定正方形像素边长 pixel_pitch_mm（毫米）；≤0 时面积列表为空、直方图为 None。
    """
    label_hw = np.asarray(label_hw, dtype=np.int32)
    ids = np.unique(label_hw)
    ids = ids[ids > 0]
    ids.sort()
    pitch = float(pixel_pitch_mm) if pixel_pitch_mm and float(pixel_pitch_mm) > 0 else None
    shape_metrics = instance_shape_metrics_from_label_map(label_hw, pitch)
    if ids.size == 0:
        return {
            "pred_n": 0,
            "rock_areas_mm2": [],
            "rock_area_mean_mm2": None,
            "rock_area_median_mm2": None,
            "area_histogram_png": None,
            "pixel_pitch_mm": pitch,
            "instance_shape_metrics": shape_metrics,
        }
    layers = torch.stack(
        [torch.from_numpy(np.ascontiguousarray(label_hw == int(i))) for i in ids],
        dim=0,
    )
    areas_mm2 = _instance_areas_mm2_from_masks(layers, float(pixel_pitch_mm))
    mean_mm2: float | None = None
    median_mm2: float | None = None
    if areas_mm2:
        mean_mm2 = float(np.mean(areas_mm2))
        median_mm2 = float(np.median(areas_mm2))
    hist_png: bytes | None = None
    if area_histogram and areas_mm2 and float(pixel_pitch_mm) > 0:
        hist_png = _area_histogram_png_bytes(areas_mm2, pixel_pitch_mm=float(pixel_pitch_mm))
    return {
        "pred_n": len(areas_mm2),
        "rock_areas_mm2": areas_mm2,
        "rock_area_mean_mm2": mean_mm2,
        "rock_area_median_mm2": median_mm2,
        "area_histogram_png": hist_png,
        "pixel_pitch_mm": float(pixel_pitch_mm) if pixel_pitch_mm and float(pixel_pitch_mm) > 0 else None,
        "instance_shape_metrics": shape_metrics,
    }


def _count_gt_instances_in_instance_mask(arr: np.ndarray) -> int:
    """
    单通道实例 ID 掩码：0=背景；统计 >0 且非 255（常见 ignore）的不同 ID 个数。
    """
    if arr.ndim == 3:
        arr = arr[..., 0]
    flat = np.unique(arr)
    inst = flat[(flat > 0) & (flat != 255)]
    return int(inst.size)


def _resolve_gt_val_mask_path(
    image_path: Path,
    explicit_mask: str,
    *,
    allow_auto: bool,
) -> Path | None:
    """若 explicit_mask 非空且存在则用之；否则 val_images/x → 同级 val_masks 或 masks/x.png。"""
    if explicit_mask.strip():
        p = Path(explicit_mask).expanduser().resolve()
        return p if p.is_file() else None
    if not allow_auto:
        return None
    image_path = image_path.resolve()
    if image_path.parent.name != "val_images":
        return None
    parent = image_path.parent.parent
    stem = image_path.stem
    for masks_dir_name in ("val_masks", "masks"):
        masks_dir = parent / masks_dir_name
        if not masks_dir.is_dir():
            continue
        for ext in (".png", ".tif", ".tiff", ".jpg", ".jpeg"):
            cand = masks_dir / f"{stem}{ext}"
            if cand.is_file():
                return cand
    return None


def _read_gt_mask_numpy(mask_path: Path) -> np.ndarray | None:
    if not mask_path.is_file():
        return None
    try:
        return np.array(Image.open(mask_path))
    except OSError as e:
        logger.warning("无法读取 GT 掩码 %s: %s", mask_path, e)
        return None


def _load_gt_instance_count(mask_path: Path) -> int | None:
    if not mask_path.is_file():
        return None
    arr = _read_gt_mask_numpy(mask_path)
    if arr is None:
        return None
    return _count_gt_instances_in_instance_mask(arr)


def _mask_iou_np(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=bool).reshape(-1)
    b = np.asarray(b, dtype=bool).reshape(-1)
    inter = int(np.logical_and(a, b).sum())
    union = int(np.logical_or(a, b).sum())
    if union <= 0:
        return 0.0
    return float(inter) / float(union)


def _gt_binary_masks_from_label(arr: np.ndarray) -> list[np.ndarray]:
    if arr.ndim == 3:
        arr = arr[..., 0]
    ids = np.unique(arr)
    ids = ids[(ids > 0) & (ids != 255)]
    return [np.asarray(arr == int(uid), dtype=bool) for uid in ids]


def _pred_binary_masks_from_seg_vis(seg_vis: torch.Tensor) -> list[np.ndarray]:
    if seg_vis.dim() != 3 or seg_vis.shape[0] == 0:
        return []
    m = seg_vis if seg_vis.dtype == torch.bool else (seg_vis > 0.5)
    return [m[i].cpu().numpy().astype(bool, copy=False) for i in range(seg_vis.shape[0])]


def _resize_bool_mask(mask: np.ndarray, hw: tuple[int, int]) -> np.ndarray:
    h, w = hw
    if mask.shape == (h, w):
        return mask
    try:
        import cv2

        u8 = (mask.astype(np.uint8) * 255)
        rz = cv2.resize(u8, (w, h), interpolation=cv2.INTER_NEAREST)
        return rz > 127
    except ImportError:
        from scipy.ndimage import zoom

        zh = h / float(mask.shape[0])
        zw = w / float(mask.shape[1])
        z = zoom(mask.astype(np.float32), (zh, zw), order=0) > 0.5
        return z.astype(bool)


def _build_iou_matrix(
    gt_masks: list[np.ndarray], pred_masks: list[np.ndarray]
) -> np.ndarray:
    if not gt_masks or not pred_masks:
        return np.zeros((len(gt_masks), len(pred_masks)), dtype=np.float64)
    h, w = pred_masks[0].shape[:2]
    gtm = [_resize_bool_mask(g, (h, w)) for g in gt_masks]
    n_g, n_p = len(gtm), len(pred_masks)
    mat = np.zeros((n_g, n_p), dtype=np.float64)
    for i in range(n_g):
        for j in range(n_p):
            mat[i, j] = _mask_iou_np(gtm[i], pred_masks[j])
    return mat


def _instance_recall_from_iou_matrix(
    iou_mat: np.ndarray,
    iou_threshold: float,
) -> tuple[int, int]:
    """
    实例级召回：在 GT 与预测间做一对一匹配（匈牙利最小化 1-IoU，等价于最大化总 IoU），
    仅当匹配边 IoU≥阈值时计为「命中」。返回 (命中 GT 数, GT 实例总数)。
    无 scipy 时回退为贪心 IoU 匹配。
    """
    n_g, n_p = iou_mat.shape
    if n_g == 0:
        return 0, 0
    if n_p == 0:
        return 0, n_g

    try:
        from scipy.optimize import linear_sum_assignment

        cost = 1.0 - np.clip(iou_mat, 0.0, 1.0)
        ri, ci = linear_sum_assignment(cost)
        hits = 0
        for r, c in zip(ri, ci):
            if iou_mat[r, c] >= iou_threshold:
                hits += 1
        return hits, n_g
    except Exception:
        used_g = np.zeros(n_g, dtype=bool)
        used_p = np.zeros(n_p, dtype=bool)
        hits = 0
        while True:
            bi = bj = -1
            best_v = -1.0
            for i in range(n_g):
                if used_g[i]:
                    continue
                for j in range(n_p):
                    if used_p[j]:
                        continue
                    v = iou_mat[i, j]
                    if v > best_v:
                        best_v = v
                        bi, bj = i, j
            if bi < 0 or best_v < iou_threshold:
                break
            used_g[bi] = True
            used_p[bj] = True
            hits += 1
        return hits, n_g


def _compute_instance_recall(
    gt_label_arr: np.ndarray,
    seg_vis: torch.Tensor,
    *,
    iou_threshold: float,
) -> tuple[int, int] | None:
    """若无法解析则返回 None。"""
    gt_masks = _gt_binary_masks_from_label(gt_label_arr)
    pred_masks = _pred_binary_masks_from_seg_vis(seg_vis)
    if not gt_masks:
        return None
    iou_mat = _build_iou_matrix(gt_masks, pred_masks)
    return _instance_recall_from_iou_matrix(iou_mat, iou_threshold)


def _annotate_rock_count_on_vis(
    vis_rgb: np.ndarray,
    seg_vis: torch.Tensor,
    count: int,
    *,
    gt_instance_count: int | None = None,
    recall_hits: int | None = None,
    recall_n_gt: int | None = None,
    grid: int = 10,
) -> np.ndarray:
    """
    在「实例掩码并集」覆盖较少的网格格内绘制「岩石数：n」及可选「识别率」「召回」。
    识别率 = 预测岩石数 / GT 实例数 × 100%（GT 为 0 时显示「—」）。
    召回 = IoU 一对一匹配（匈牙利，无 scipy 则贪心）下命中 GT 数 / GT 实例数 × 100%。
    字号、行距、边距随图像短边 min(H,W) 缩放，避免小图字过大、大图字过小。
    seg_vis: NxHxW 或 HxW；count 为过滤后的预测实例数。
    """
    h, w = vis_rgb.shape[:2]
    short_edge = int(min(h, w))
    # 约短边的 2.0%，限制在 16～48 px（相对画面比例大致稳定）
    font_size = int(np.clip(round(short_edge * 0.02), 16, 48))
    line_sp = max(2, font_size // 10)
    pad = max(6, font_size // 4)

    gh = max(2, min(int(grid), h // 24))
    gw = max(2, min(int(grid), w // 24))
    cell_h = max(1, h // gh)
    cell_w = max(1, w // gw)

    if seg_vis.dim() == 3:
        if seg_vis.shape[0] == 0:
            union = np.zeros((h, w), dtype=bool)
        else:
            m = seg_vis if seg_vis.dtype == torch.bool else seg_vis > 0.5
            union = m.any(dim=0).cpu().numpy()
    elif seg_vis.dim() == 2:
        union = seg_vis.cpu().numpy() != 0
    else:
        union = np.zeros((h, w), dtype=bool)

    best_ci, best_cj = 0, 0
    best_score = 2.0
    for ci in range(gh):
        for cj in range(gw):
            patch = union[ci * cell_h : (ci + 1) * cell_h, cj * cell_w : (cj + 1) * cell_w]
            score = float(patch.mean()) if patch.size else 1.0
            if score < best_score:
                best_score = score
                best_ci, best_cj = ci, cj

    lines: list[str] = [f"岩石数：{count}"]
    if gt_instance_count is not None:
        if gt_instance_count <= 0:
            lines.append("识别率：—（GT=0）")
        else:
            pct = 100.0 * float(count) / float(gt_instance_count)
            lines.append(f"识别率：{pct:.1f}%")
    if (
        recall_hits is not None
        and recall_n_gt is not None
        and recall_n_gt > 0
    ):
        r_pct = 100.0 * float(recall_hits) / float(recall_n_gt)
        lines.append(f"召回：{r_pct:.1f}%")

    font = _load_predict_count_font(font_size)
    pil = Image.fromarray(vis_rgb)
    draw = ImageDraw.Draw(pil)
    bbs: list[tuple[int, int, int, int]] = []
    for ln in lines:
        bbs.append(draw.textbbox((0, 0), ln, font=font))
    tw = max(bb[2] - bb[0] for bb in bbs)
    th = sum(bb[3] - bb[1] for bb in bbs) + line_sp * (len(lines) - 1)
    x0 = best_cj * cell_w + pad
    y0 = best_ci * cell_h + pad
    x0 = int(np.clip(x0, pad, max(pad, w - tw - 2 * pad)))
    y0 = int(np.clip(y0, pad, max(pad, h - th - 2 * pad)))
    rect = [x0 - pad, y0 - pad, x0 + tw + pad, y0 + th + pad]
    draw.rectangle(rect, fill=(32, 32, 32))
    y_text = y0
    for ln, bb in zip(lines, bbs):
        h_line = bb[3] - bb[1]
        draw.text((x0, y_text), ln, font=font, fill=(248, 248, 248))
        y_text += h_line + line_sp
    return np.asarray(pil)


def resolve_predict_device(requested: str | torch.device | None) -> torch.device:
    """
    与 predict 子命令一致的设备解析：支持 cuda / mps / cpu。
    默认 requested 视为 cuda；若无 CUDA 则依次尝试 MPS、CPU。
    已解析的 torch.device 会直接返回（例如 rock_web 将模型所在设备传入过滤流程时）。
    """
    if isinstance(requested, torch.device):
        return requested
    req = (requested or "cuda").strip().lower()
    cuda_ok = torch.cuda.is_available()
    mps_ok = getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
    if req in ("cuda", "gpu") and cuda_ok:
        return torch.device("cuda")
    if req == "mps" and mps_ok:
        return torch.device("mps")
    if req == "cpu":
        return torch.device("cpu")
    if cuda_ok:
        return torch.device("cuda")
    if mps_ok:
        return torch.device("mps")
    return torch.device("cpu")


def _seg_filtered_stack_to_label_map_hw(seg_vis: torch.Tensor) -> np.ndarray:
    """
    将 post_process + 可视化过滤后的实例掩码转为单通道 ID 图：0=背景，1..K=实例（顺序与 seg_vis 维 0 一致）。
    seg_vis 为 (N,H,W) 布尔/浮点，或 (H,W) 整型标签（少见）。
    """
    if seg_vis.dim() == 2:
        return seg_vis.detach().cpu().numpy().astype(np.int32, copy=False)
    if seg_vis.dim() != 3:
        raise RuntimeError(f"不支持的 segmentation 维数: {tuple(seg_vis.shape)}")
    n, h, w = int(seg_vis.shape[0]), int(seg_vis.shape[1]), int(seg_vis.shape[2])
    if n == 0:
        return np.zeros((h, w), dtype=np.int32)
    m = seg_vis.detach()
    if m.dtype != torch.bool:
        m = m > 0.5
    m_np = m.cpu().numpy()
    out = np.zeros((h, w), dtype=np.int32)
    for i in range(n):
        out[m_np[i]] = i + 1
    return _compact_instance_label_hw(out)


def _compact_instance_label_hw(label_hw: np.ndarray) -> np.ndarray:
    """
    将标签图重排为连续 ID 1..K。
    K = 合并重叠后仍占有像素的实例数，与 slope 可视化中逐块绘制的数量一致。
    """
    lab = np.asarray(label_hw, dtype=np.int32)
    ids = np.unique(lab)
    ids = ids[ids > 0]
    if ids.size == 0:
        return lab
    out = np.zeros_like(lab)
    for new_id, old_id in enumerate(ids.tolist(), start=1):
        out[lab == int(old_id)] = new_id
    return out


def _instance_count_from_label_hw(label_hw: np.ndarray) -> int:
    """统计标签图中实际可见实例数（与 slope 可视化绘制块数一致）。"""
    lab = np.asarray(label_hw, dtype=np.int32)
    if lab.size == 0:
        return 0
    return int(np.sum(np.unique(lab) > 0))


def instance_label_map_to_png_bytes(label_hw: np.ndarray) -> bytes:
    """实例 ID 图转 PNG 字节（0=背景，1..K=实例），供 Web 交互悬停识别。"""
    label_hw = np.asarray(label_hw, dtype=np.int32)
    mx = int(label_hw.max()) if label_hw.size else 0
    if mx <= 255:
        arr = label_hw.astype(np.uint8)
    else:
        arr = label_hw.astype(np.uint16)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


@torch.inference_mode()
def _forward_mask2former_instance_seg_filtered(
    image: Image.Image,
    *,
    checkpoint: str | Path,
    model: Any | None,
    image_processor: Any | None,
    device: torch.device | str | None,
    image_height: int,
    image_width: int,
    threshold: float,
    vis_min_area_ratio: float = 0.0,
    split_disjoint: bool = True,
) -> tuple[torch.Tensor, list[dict[str, Any]], np.ndarray, int, int]:
    """
    与 predict 子命令一致：EXIF 转正、推理、threshold 置信度过滤与面积/相对面积过滤。
    返回 seg_vis, info_vis, rgb_orig uint8 (H,W,3), orig_h, orig_w。
    """
    if device is None:
        dev = resolve_predict_device("cuda")
    else:
        dev = torch.device(device) if not isinstance(device, torch.device) else device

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

    image = ImageOps.exif_transpose(image)
    image = image.convert("RGB")
    orig_w, orig_h = image.size
    rgb_orig = np.array(image, dtype=np.uint8)
    inputs = image_processor(images=[image], return_tensors="pt")
    inputs = {k: v.to(dev) for k, v in inputs.items()}
    outputs = model(**inputs)

    post = image_processor.post_process_instance_segmentation(
        outputs,
        threshold=threshold,
        target_sizes=[(orig_h, orig_w)],
        return_binary_maps=True,
    )[0]

    seg_raw = post.get("segmentation")
    if seg_raw is None:
        raise RuntimeError("post_process 未返回 segmentation")

    info_raw = post.get("segments_info") or []
    seg_mid, info_mid = seg_raw, info_raw
    if split_disjoint and seg_mid.dim() == 3 and seg_mid.shape[0] > 0:
        seg_mid, info_mid, n_split_src, n_split_added = _split_instance_seg_by_connected_components(
            seg_mid,
            info_mid,
        )
        if n_split_src > 0:
            logger.info(
                "连通域拆分: %d 个掩码含多块 → 实例数 %d → %d（新增 %d）",
                n_split_src,
                int(seg_raw.shape[0]),
                int(seg_mid.shape[0]),
                n_split_added,
            )
    seg_vis, info_vis = _filter_instances_for_visualization(
        seg_mid,
        info_mid,
        min_area_ratio=vis_min_area_ratio,
    )
    return seg_vis, info_vis, rgb_orig, orig_h, orig_w


@torch.inference_mode()
def run_predict_instance_label_map(
    image: Image.Image,
    *,
    checkpoint: str | Path,
    model: Any | None = None,
    image_processor: Any | None = None,
    device: torch.device | str | None = None,
    image_height: int = 512,
    image_width: int = 512,
    threshold: float = 0.58,
    vis_min_area_ratio: float = 0.0,
    split_disjoint: bool = True,
) -> tuple[np.ndarray, dict[str, Any], np.ndarray]:
    """
    与 CLI predict 使用同一套前处理与实例过滤，返回 (H,W) int32：0=背景，1..K=各实例。
    第三项为与推理一致的 RGB 原图 uint8 (H,W,3)，供后续按标签生成 slope 可视化。
    """
    seg_vis, info_vis, rgb_orig, orig_h, orig_w = _forward_mask2former_instance_seg_filtered(
        image,
        checkpoint=checkpoint,
        model=model,
        image_processor=image_processor,
        device=device,
        image_height=image_height,
        image_width=image_width,
        threshold=threshold,
        vis_min_area_ratio=vis_min_area_ratio,
        split_disjoint=split_disjoint,
    )
    lab = _seg_filtered_stack_to_label_map_hw(seg_vis)
    visible_n = _instance_count_from_label_hw(lab)
    stack_n = int(seg_vis.shape[0]) if seg_vis.dim() == 3 else visible_n
    if stack_n > visible_n:
        logger.info(
            "重叠遮挡后可见实例: %d（掩码栈 %d 个，%d 个在最终图上无可见像素）",
            visible_n,
            stack_n,
            stack_n - visible_n,
        )
    meta: dict[str, Any] = {
        "pred_n": visible_n,
        "instances_in_stack": stack_n,
        "instances_visible": visible_n,
        "split_disjoint": bool(split_disjoint),
        "orig_h": orig_h,
        "orig_w": orig_w,
        "rgb_shape_hw": tuple(int(x) for x in rgb_orig.shape[:2]),
    }
    return lab, meta, rgb_orig


@dataclass
class PredictPipelineResult:
    """整图预测统一产物：slope 图、完整 meta、实例标签图、RGB 原图。"""

    vis: np.ndarray
    meta: dict[str, Any]
    label_hw: np.ndarray
    rgb_orig: np.ndarray


def run_visualize_from_instance_label_map(
    rgb_orig: np.ndarray,
    label_hw: np.ndarray,
    *,
    edge_thickness: int = 0,
    mask_close_px: int = 0,
    contour_smooth_sigma: float = 0.0,
    slope_hatch: bool = True,
    overlay_alpha: float = 0.55,
    annotate_label: bool = True,
    gt_instance_count: int | None = None,
    recall_hits: int | None = None,
    recall_n_gt: int | None = None,
) -> np.ndarray:
    """
    由 RGB 原图与实例 ID 标签图生成与 predict 一致的 slope 叠图（uint8 HxWx3）。
    label_hw: int32 (H,W)，0=背景，1..K=实例（与 _build_predict_visualization 的二维 seg 约定一致）。
    """
    label_hw = np.asarray(label_hw, dtype=np.int32)
    if rgb_orig.dtype != np.uint8:
        rgb_orig = np.clip(rgb_orig, 0.0, 255.0).astype(np.uint8)
    if tuple(rgb_orig.shape[:2]) != tuple(label_hw.shape[:2]):
        raise ValueError(
            f"rgb_orig H×W={rgb_orig.shape[:2]} 与 label_hw {label_hw.shape[:2]} 不一致，无法叠图",
        )
    seg = torch.from_numpy(np.ascontiguousarray(label_hw))
    pred_n = _instance_count_from_label_hw(label_hw)
    rng = np.random.default_rng(42)
    short_edge = min(int(rgb_orig.shape[0]), int(rgb_orig.shape[1]))
    if edge_thickness <= 0:
        edge_px = _edge_thickness_by_short_edge(short_edge)
    else:
        edge_px = max(1, int(edge_thickness))
    vis = _build_predict_visualization(
        rgb_orig,
        seg,
        "overlay_edges",
        rng,
        edge_px,
        mask_close_px=mask_close_px,
        contour_smooth_sigma=contour_smooth_sigma,
        slope_hatch=slope_hatch,
        overlay_alpha=overlay_alpha,
    )
    if annotate_label:
        vis = _annotate_rock_count_on_vis(
            vis,
            seg,
            pred_n,
            gt_instance_count=gt_instance_count,
            recall_hits=recall_hits,
            recall_n_gt=recall_n_gt,
        )
    return vis


@torch.inference_mode()
def run_predict_pipeline(
    image: Image.Image,
    *,
    checkpoint: str | Path,
    model: Any | None = None,
    image_processor: Any | None = None,
    device: torch.device | str | None = None,
    image_height: int = 512,
    image_width: int = 512,
    threshold: float = 0.58,
    edge_thickness: int = 0,
    mask_close_px: int = 0,
    contour_smooth_sigma: float = 0.0,
    slope_hatch: bool = True,
    overlay_alpha: float = 0.55,
    vis_min_area_ratio: float = 0.0,
    split_disjoint: bool = True,
    annotate_label: bool = True,
    source_image_path: Path | str | None = None,
    gt_val_mask: str = "",
    no_auto_gt_mask: bool = False,
    recall_iou_threshold: float = 0.5,
    pixel_pitch_mm: float | None = None,
    area_histogram: bool = True,
) -> PredictPipelineResult:
    """
    整图预测统一路径：_forward → label_hw → slope + 完整 meta（GT/面积/直方图）。
    语义过滤与 CLI/网站应复用本函数产出的 label_hw，避免二次推理。
    """
    seg_vis, info_vis, rgb_orig, orig_h, orig_w = _forward_mask2former_instance_seg_filtered(
        image,
        checkpoint=checkpoint,
        model=model,
        image_processor=image_processor,
        device=device,
        image_height=image_height,
        image_width=image_width,
        threshold=threshold,
        vis_min_area_ratio=vis_min_area_ratio,
        split_disjoint=split_disjoint,
    )
    label_hw = _seg_filtered_stack_to_label_map_hw(seg_vis)
    pred_n = _instance_count_from_label_hw(label_hw)
    stack_n = int(seg_vis.shape[0]) if seg_vis.dim() == 3 else pred_n
    if stack_n > pred_n:
        logger.info(
            "重叠遮挡后可见实例: %d（掩码栈 %d 个，%d 个在最终图上无可见像素）",
            pred_n,
            stack_n,
            stack_n - pred_n,
        )

    img_p = (
        Path(source_image_path).resolve()
        if source_image_path is not None
        else Path("/__web_upload__/image.jpg")
    )
    gt_mask_p = _resolve_gt_val_mask_path(
        img_p,
        (gt_val_mask or "").strip(),
        allow_auto=not no_auto_gt_mask,
    )
    gt_n: int | None = None
    recall_hits: int | None = None
    recall_n_gt: int | None = None

    if (gt_val_mask or "").strip() and gt_mask_p is None:
        logger.warning(
            "gt_val_mask 不是有效文件: %s（识别率/召回将不计算）",
            gt_val_mask,
        )
    if gt_mask_p is not None:
        gt_arr = _read_gt_mask_numpy(gt_mask_p)
        if gt_arr is None:
            logger.warning("GT 掩码已找到但无法读取: %s", gt_mask_p)
        else:
            gt_n = _count_gt_instances_in_instance_mask(gt_arr)
            logger.info(
                "已加载 GT 掩码: %s（实例数=%d，召回匹配 IoU 阈值=%.2f）",
                gt_mask_p,
                gt_n,
                float(recall_iou_threshold),
            )
            rpair = _compute_instance_recall(
                gt_arr,
                seg_vis,
                iou_threshold=float(recall_iou_threshold),
            )
            if rpair is not None:
                recall_hits, recall_n_gt = rpair

    short_edge = min(orig_h, orig_w)
    if edge_thickness <= 0:
        edge_px = _edge_thickness_by_short_edge(short_edge)
        edge_note = "分档(2/8/12)"
    else:
        edge_px = max(1, int(edge_thickness))
        edge_note = "指定"

    vis_slope = run_visualize_from_instance_label_map(
        rgb_orig,
        label_hw,
        edge_thickness=edge_thickness,
        mask_close_px=mask_close_px,
        contour_smooth_sigma=contour_smooth_sigma,
        slope_hatch=slope_hatch,
        overlay_alpha=overlay_alpha,
        annotate_label=annotate_label,
        gt_instance_count=gt_n,
        recall_hits=recall_hits,
        recall_n_gt=recall_n_gt,
    )

    areas_mm2: list[float] = []
    area_mean_mm2: float | None = None
    area_median_mm2: float | None = None
    area_histogram_png: bytes | None = None
    if pixel_pitch_mm is not None and float(pixel_pitch_mm) > 0:
        st = rock_area_statistics_from_label_map(
            label_hw,
            float(pixel_pitch_mm),
            area_histogram=bool(area_histogram),
        )
        areas_mm2 = list(st.get("rock_areas_mm2") or [])
        area_mean_mm2 = st.get("rock_area_mean_mm2")
        area_median_mm2 = st.get("rock_area_median_mm2")
        if areas_mm2:
            logger.info(
                "平面面积(mm²): n=%d 均值=%.2f 中位数=%.2f（假定像素边长=%.4g mm）",
                len(areas_mm2),
                float(area_mean_mm2),
                float(area_median_mm2),
                float(pixel_pitch_mm),
            )
        else:
            logger.info(
                "平面面积(mm²): 无实例（假定像素边长=%.4g mm）",
                float(pixel_pitch_mm),
            )
        area_histogram_png = st.get("area_histogram_png")
        instance_shape_metrics = st.get("instance_shape_metrics") or []
        pitch_for_shape = float(pixel_pitch_mm)
    else:
        areas_mm2 = []
        area_mean_mm2 = None
        area_median_mm2 = None
        area_histogram_png = None
        pitch_for_shape = None
        instance_shape_metrics = instance_shape_metrics_from_label_map(label_hw, None)

    instance_label_png = instance_label_map_to_png_bytes(label_hw)

    meta: dict[str, Any] = {
        "pred_n": pred_n,
        "instances_in_stack": stack_n,
        "instances_visible": pred_n,
        "gt_n": gt_n,
        "recall_hits": recall_hits,
        "recall_n_gt": recall_n_gt,
        "edge_px": edge_px,
        "short_edge": short_edge,
        "edge_note": edge_note,
        "slope_hatch": slope_hatch,
        "overlay_alpha": float(np.clip(overlay_alpha, 0.0, 1.0)),
        "split_disjoint": bool(split_disjoint),
        "recall_iou_threshold": float(recall_iou_threshold),
        "orig_h": orig_h,
        "orig_w": orig_w,
        "threshold": float(threshold),
        "vis_min_area_ratio": float(vis_min_area_ratio),
        "pixel_pitch_mm": pitch_for_shape,
        "rock_areas_mm2": areas_mm2,
        "rock_area_mean_mm2": area_mean_mm2,
        "rock_area_median_mm2": area_median_mm2,
        "area_histogram_png": area_histogram_png,
        "instance_shape_metrics": instance_shape_metrics,
        "instance_label_png": instance_label_png,
        "tiled": False,
    }
    return PredictPipelineResult(
        vis=vis_slope,
        meta=meta,
        label_hw=label_hw,
        rgb_orig=rgb_orig,
    )


@torch.inference_mode()
def run_predict_visualization(
    image: Image.Image,
    *,
    checkpoint: str | Path,
    model: Any | None = None,
    image_processor: Any | None = None,
    device: torch.device | str | None = None,
    image_height: int = 512,
    image_width: int = 512,
    threshold: float = 0.58,
    edge_thickness: int = 0,
    mask_close_px: int = 0,
    contour_smooth_sigma: float = 0.0,
    slope_hatch: bool = True,
    overlay_alpha: float = 0.55,
    vis_min_area_ratio: float = 0.0,
    split_disjoint: bool = True,
    annotate_label: bool = True,
    source_image_path: Path | str | None = None,
    gt_val_mask: str = "",
    no_auto_gt_mask: bool = False,
    recall_iou_threshold: float = 0.5,
    pixel_pitch_mm: float | None = None,
    area_histogram: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    对单张 RGB 图像做 Mask2Former 推理并生成与 CLI predict 一致的可视化图（uint8 HxWx3）。
    若传入 model / image_processor 则复用（便于 Web 端缓存）；否则从 checkpoint 加载。
    会先按 EXIF Orientation 转正（与常见相册显示一致），再转 RGB。
    pixel_pitch_mm>0 时：按假定正方形像素边长（毫米）统计各实例平面面积(mm²)、均值/中位数，可选生成直方图 PNG 字节写入 meta["area_histogram_png"]。
    返回 (可视化 RGB 数组, 元信息 dict)。内部调用 run_predict_pipeline（统一整图路径）。
    """
    pipe = run_predict_pipeline(
        image,
        checkpoint=checkpoint,
        model=model,
        image_processor=image_processor,
        device=device,
        image_height=image_height,
        image_width=image_width,
        threshold=threshold,
        edge_thickness=edge_thickness,
        mask_close_px=mask_close_px,
        contour_smooth_sigma=contour_smooth_sigma,
        slope_hatch=slope_hatch,
        overlay_alpha=overlay_alpha,
        vis_min_area_ratio=vis_min_area_ratio,
        split_disjoint=split_disjoint,
        annotate_label=annotate_label,
        source_image_path=source_image_path,
        gt_val_mask=gt_val_mask,
        no_auto_gt_mask=no_auto_gt_mask,
        recall_iou_threshold=recall_iou_threshold,
        pixel_pitch_mm=pixel_pitch_mm,
        area_histogram=area_histogram,
    )
    return pipe.vis, pipe.meta


def _log_predict_save_result(out_path: Path, meta: dict[str, Any]) -> None:
    pred_n = int(meta["pred_n"])
    gt_n = meta.get("gt_n")
    recall_hits = meta.get("recall_hits")
    recall_n_gt = meta.get("recall_n_gt")
    edge_px = int(meta["edge_px"])
    short_edge = int(meta["short_edge"])
    edge_note = str(meta["edge_note"])
    slope_on = bool(meta["slope_hatch"])
    oa = float(meta["overlay_alpha"])
    riou = float(meta["recall_iou_threshold"])

    if gt_n is not None and gt_n > 0:
        count_ratio = pred_n / float(gt_n)
        count_pct = 100.0 * count_ratio
        if recall_hits is not None and recall_n_gt is not None and recall_n_gt > 0:
            r_ratio = recall_hits / float(recall_n_gt)
            r_pct = 100.0 * r_ratio
            logger.info(
                "已写入 slope 可视化: %s (岩石数=%d, GT=%d, 识别率=%.4f=%.2f%%, "
                "召回=%d/%d=%.4f=%.2f%% IoU≥%.2f, 线宽=%dpx, 短边=%d, 线宽=%s, 斜线=%s, overlay=%.2f)",
                out_path,
                pred_n,
                gt_n,
                count_ratio,
                count_pct,
                recall_hits,
                recall_n_gt,
                r_ratio,
                r_pct,
                riou,
                edge_px,
                short_edge,
                edge_note,
                "关" if not slope_on else "开",
                oa,
            )
        else:
            logger.info(
                "已写入 slope 可视化: %s (岩石数=%d, GT实例数=%d, 识别率=%.4f 即 %.2f%%, "
                "线宽=%dpx, 短边=%d, 线宽=%s, 斜线填充=%s, overlay=%.2f)",
                out_path,
                pred_n,
                gt_n,
                count_ratio,
                count_pct,
                edge_px,
                short_edge,
                edge_note,
                "关" if not slope_on else "开",
                oa,
            )
    elif gt_n is not None and gt_n == 0:
        logger.info(
            "已写入 slope 可视化: %s (岩石数=%d, GT实例数=0, 识别率=不适用, "
            "线宽=%dpx, 短边=%d, 线宽=%s, 斜线填充=%s, overlay=%.2f)",
            out_path,
            pred_n,
            edge_px,
            short_edge,
            edge_note,
            "关" if not slope_on else "开",
            oa,
        )
    else:
        logger.info(
            "已写入 slope 可视化: %s (岩石数=%d, 未加载 GT 掩码故无识别率, "
            "线宽=%dpx, 短边=%d, 线宽=%s, 斜线填充=%s, overlay=%.2f)",
            out_path,
            pred_n,
            edge_px,
            short_edge,
            edge_note,
            "关" if not slope_on else "开",
            oa,
        )


@torch.inference_mode()
def cmd_predict(args: argparse.Namespace) -> None:
    """转发至 rock_predict_main predict（统一路由与 meta）。"""
    import rock_predict_main as rpm

    rpm.cmd_predict(args)


def main() -> None:
    logging.basicConfig(
        format="%(asctime)s %(levelname)s %(message)s",
        level=logging.INFO,
    )
    parser = argparse.ArgumentParser(description="Mask2Former 岩石实例分割")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_train = sub.add_parser("train", help="微调 Mask2Former")
    p_train.add_argument(
        "--model_name_or_path",
        default="facebook/mask2former-swin-tiny-coco-instance",
        help="Hugging Face 上的 Mask2Former 实例分割权重",
    )
    p_train.add_argument("--train_images", type=str, required=True, help="训练图像目录")
    p_train.add_argument("--train_masks", type=str, required=True, help="训练实例掩码目录")
    p_train.add_argument("--val_images", type=str, default="")
    p_train.add_argument("--val_masks", type=str, default="")
    p_train.add_argument("--output_dir", type=str, default="./out_mask2former")
    p_train.add_argument("--image_height", type=int, default=512)
    p_train.add_argument("--image_width", type=int, default=512)
    p_train.add_argument("--epochs", type=float, default=10)
    p_train.add_argument("--batch_size", type=int, default=2)
    p_train.add_argument("--lr", type=float, default=1e-5)
    p_train.add_argument("--weight_decay", type=float, default=0.05)
    p_train.add_argument("--warmup_ratio", type=float, default=0.1)
    p_train.add_argument("--logging_steps", type=int, default=10)
    p_train.add_argument("--save_steps", type=int, default=500)
    p_train.add_argument("--num_workers", type=int, default=0)
    p_train.add_argument("--fp16", action="store_true")
    p_train.add_argument(
        "--num_queries",
        type=int,
        default=100,
        help="Mask2Former 检测 query 数；默认 100（与 COCO 预训练一致）。设为 180 等会扩展 query 嵌入层",
    )

    p_pred = sub.add_parser("predict", help="单张图推理")
    p_pred.add_argument(
        "--checkpoint",
        type=str,
        default="",
        help="权重目录；留空则使用 rock_predict_main 默认（out_mask2former_q180_v2）",
    )
    p_pred.add_argument("--image", type=str, required=True)
    p_pred.add_argument(
        "--out",
        type=str,
        default="",
        help=(
            "可选：自定义输出路径。留空则保存到本脚本同目录下 "
            "predict_vis/test outcome/<输入名>_slope.png（与终端 cwd 无关）"
        ),
    )
    p_pred.add_argument("--image_height", type=int, default=512)
    p_pred.add_argument("--image_width", type=int, default=512)
    p_pred.add_argument(
        "--threshold",
        type=float,
        default=0.58,
        help="Mask2Former post_process 实例置信度阈值：score 低于该值的实例不保留（默认 0.58）",
    )
    p_pred.add_argument("--device", type=str, default="cuda")
    p_pred.add_argument(
        "--edge_thickness",
        type=int,
        default=0,
        help=(
            "轮廓线宽（像素）。0（默认）= 按短边分档：≤768→2，≤2200→8，更大→12；"
            ">0 为固定线宽。需 opencv 时生效"
        ),
    )
    p_pred.add_argument(
        "--mask_close_px",
        type=int,
        default=0,
        help=(
            "可视化前对掩码做形态学闭运算，核大小（像素，≥3 启用，偶数会自动加 1）。"
            "0 关闭；可弥合细小裂缝。需 opencv，否则尝试 scipy"
        ),
    )
    p_pred.add_argument(
        "--contour_smooth_sigma",
        type=float,
        default=0.0,
        help=(
            "可视化前高斯平滑 σ（像素），减轻锯齿折线；0 关闭。"
            "可试 1~2。需 opencv，否则尝试 scipy"
        ),
    )
    p_pred.add_argument(
        "--no_slope_hatch",
        action="store_true",
        help="关闭轮廓内斜线填充（默认开启斜线填充；置此后仅画外轮廓）",
    )
    p_pred.add_argument(
        "--overlay_alpha",
        type=float,
        default=0.55,
        help=(
            "斜线与轮廓相对底图的不透明度 0~1（默认 0.55，越小底图越清晰；"
            "1 为完全不透明，等价于旧版实心叠加）"
        ),
    )
    p_pred.add_argument(
        "--vis_min_area_ratio",
        type=float,
        default=0.0,
        help=(
            "可视化前去掉「相对整幅图过小」的实例：面积占比 area/(H×W) 严格小于该值的掩码丢弃；"
            "0（默认）表示不按相对面积过滤。例如 0.002 表示单块至少占全图 0.2%% 像素"
        ),
    )
    p_pred.add_argument(
        "--no_split_disjoint",
        action="store_true",
        help="关闭连通域拆分：含多个不相连区域的掩码不拆成多个实例（默认开启，在面积筛选前执行）",
    )
    p_pred.add_argument(
        "--no_count_label",
        action="store_true",
        help="不在输出图上绘制「岩石数：n」角标（默认会绘制）",
    )
    p_pred.add_argument(
        "--gt_val_mask",
        type=str,
        default="",
        help=(
            "验证集 GT 实例掩码（单通道实例 ID，0=背景）。"
            "留空且输入在 .../val_images/ 下时，自动查找同级目录 masks/<同名>.png 等"
        ),
    )
    p_pred.add_argument(
        "--no_auto_gt_mask",
        action="store_true",
        help="关闭 val_images→masks 自动查找；仅当提供 --gt_val_mask 时才加载 GT",
    )
    p_pred.add_argument(
        "--recall_iou_threshold",
        type=float,
        default=0.5,
        help=(
            "实例级召回：GT 与预测一对一匹配（优先 scipy 匈牙利最小化 1-IoU）后，"
            "仅 IoU≥该阈值的匹配计为命中；无 scipy 时用贪心 IoU 匹配"
        ),
    )
    p_pred.add_argument(
        "--pixel_pitch_mm",
        type=float,
        default=1.0,
        help="统计平面面积：假定正方形像素边长（毫米）。≤0 关闭面积统计与直方图。",
    )
    p_pred.add_argument(
        "--ask_pixel_pitch",
        action="store_true",
        help="在终端交互输入单个像素边长（mm）；回车采用此时 --pixel_pitch_mm 的默认值。",
    )
    p_pred.add_argument(
        "--no_area_histogram",
        action="store_true",
        help="不保存面积分布直方图 PNG（仍输出面积均值/中位数到日志与 meta）",
    )
    p_pred.add_argument(
        "--area_histogram_out",
        type=str,
        default="",
        help="面积分布图保存路径；留空则 <主输出同目录>/<主输出stem>_area_hist.png",
    )

    args = parser.parse_args()
    if args.cmd == "train":
        cmd_train(args)
    elif args.cmd == "predict":
        cmd_predict(args)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
