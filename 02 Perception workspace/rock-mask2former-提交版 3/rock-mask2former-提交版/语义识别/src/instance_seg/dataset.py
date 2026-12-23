"""
Instance-level masks: single-channel label map, background = 0, each rock a unique positive int ID.
PNG may be 8-bit or 16-bit (use IMREAD_UNCHANGED).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


def find_mask_file(mask_dir: Path, image_path: Path) -> Path:
    """Same basename as image, else stem.png / stem.tif (common export conventions)."""
    candidates = [
        mask_dir / image_path.name,
        mask_dir / f"{image_path.stem}.png",
        mask_dir / f"{image_path.stem}.tif",
        mask_dir / f"{image_path.stem}.tiff",
    ]
    for p in candidates:
        if p.is_file():
            return p
    raise FileNotFoundError(f"No mask for image {image_path.name} under {mask_dir} (tried stem.png/tif too).")


def read_label_map(path: Path) -> np.ndarray:
    m = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if m is None:
        raise ValueError(f"Cannot read mask: {path}")
    if m.ndim == 3:
        # RGB instance coloring: reduce to single channel (loses uniqueness if colors repeat — prefer single-channel IDs)
        m = cv2.cvtColor(m, cv2.COLOR_BGR2GRAY)
    return m.astype(np.int32)


def instances_from_label_map(
    lab: np.ndarray,
    min_area_px: int,
) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray]]:
    """
    Returns boxes (N,4) xyxy float32, labels int64 all 1, list of binary uint8 masks (H,W).
    """
    ids = np.unique(lab)
    ids = ids[ids > 0]
    boxes: List[List[float]] = []
    labels: List[int] = []
    masks: List[np.ndarray] = []
    for inst_id in ids:
        binary = (lab == int(inst_id)).astype(np.uint8)
        area = int(binary.sum())
        if area < min_area_px:
            continue
        ys, xs = np.where(binary > 0)
        if len(xs) == 0:
            continue
        xmin, xmax = float(xs.min()), float(xs.max())
        ymin, ymax = float(ys.min()), float(ys.max())
        boxes.append([xmin, ymin, xmax, ymax])
        labels.append(1)
        masks.append(binary)
    if not boxes:
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
            [],
        )
    return np.asarray(boxes, dtype=np.float32), np.asarray(labels, dtype=np.int64), masks


def random_hflip(image: np.ndarray, lab: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    if np.random.random() < 0.5:
        return np.ascontiguousarray(image[:, ::-1]), np.ascontiguousarray(lab[:, ::-1])
    return image, lab


class RockInstanceDataset(Dataset):
    """
    One image file -> one label map with per-rock integer IDs.
    Torchvision Mask R-CNN expects target dict: boxes xyxy, labels (1..K-1), masks (N,H,W) uint8 {0,1}.
    """

    def __init__(
        self,
        images_dir: str,
        masks_dir: str,
        image_size: int = 512,
        min_instance_px: int = 30,
        augment: bool = False,
        image_ids: Optional[List[int]] = None,
    ) -> None:
        self.images_dir = Path(images_dir)
        self.masks_dir = Path(masks_dir)
        self.image_size = int(image_size)
        self.min_instance_px = int(min_instance_px)
        self.augment = bool(augment)

        paths = sorted(
            p
            for p in self.images_dir.iterdir()
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
        )
        if image_ids is not None:
            paths = [paths[i] for i in image_ids]
        self.image_paths: List[Path] = paths
        if not self.image_paths:
            raise ValueError(f"No images in {self.images_dir}")

    def __len__(self) -> int:
        return len(self.image_paths)

    def _build_target(self, lab_hw: np.ndarray) -> Dict[str, torch.Tensor]:
        boxes_np, labels_np, mask_list = instances_from_label_map(lab_hw, self.min_instance_px)
        if boxes_np.shape[0] == 0:
            return {
                "boxes": torch.zeros((0, 4), dtype=torch.float32),
                "labels": torch.zeros((0,), dtype=torch.int64),
                "masks": torch.zeros((0, lab_hw.shape[0], lab_hw.shape[1]), dtype=torch.uint8),
                "image_id": torch.zeros((1,), dtype=torch.int64),
                "area": torch.zeros((0,), dtype=torch.float32),
                "iscrowd": torch.zeros((0,), dtype=torch.uint8),
            }
        masks_np = np.stack(mask_list, axis=0).astype(np.uint8)
        areas = masks_np.reshape(masks_np.shape[0], -1).sum(axis=1).astype(np.float32)
        return {
            "boxes": torch.from_numpy(boxes_np),
            "labels": torch.from_numpy(labels_np),
            "masks": torch.from_numpy(masks_np),
            "image_id": torch.tensor([0], dtype=torch.int64),
            "area": torch.from_numpy(areas),
            "iscrowd": torch.zeros((boxes_np.shape[0],), dtype=torch.uint8),
        }

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        for _ in range(min(32, len(self.image_paths))):
            image_path = self.image_paths[index]
            mask_path = find_mask_file(self.masks_dir, image_path)
            image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image_bgr is None:
                index = (index + 1) % len(self)
                continue
            try:
                lab = read_label_map(mask_path)
            except ValueError:
                index = (index + 1) % len(self)
                continue

            if lab.shape[:2] != image_bgr.shape[:2]:
                lab = cv2.resize(lab.astype(np.float32), (image_bgr.shape[1], image_bgr.shape[0]), interpolation=cv2.INTER_NEAREST).astype(
                    np.int32
                )

            image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            if self.augment:
                image, lab = random_hflip(image, lab)

            h0, w0 = image.shape[:2]
            H = W = self.image_size
            image_r = cv2.resize(image, (W, H), interpolation=cv2.INTER_LINEAR)
            lab_r = cv2.resize(lab.astype(np.float32), (W, H), interpolation=cv2.INTER_NEAREST).astype(np.int32)

            target = self._build_target(lab_r)
            target["image_id"] = torch.tensor([index], dtype=torch.int64)

            if target["boxes"].shape[0] == 0:
                index = (index + 1) % len(self)
                continue

            image_t = torch.from_numpy(image_r).permute(2, 0, 1).contiguous()
            return image_t, target

        raise RuntimeError("RockInstanceDataset: could not find any sample with >=1 instance after retries.")
