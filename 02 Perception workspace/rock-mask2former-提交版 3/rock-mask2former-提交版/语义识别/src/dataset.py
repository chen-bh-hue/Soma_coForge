from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


def auxiliary_from_mask(mask_hw: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Derive boundary band + normalized interior distance transform from a binary mask (H,W) float in {0,1}.
    Returns (mask, boundary, dt) each (H,W) float32.
    """
    m = (mask_hw > 0.5).astype(np.uint8)
    h, w = m.shape[:2]
    if int(m.max()) == 0:
        z = np.zeros((h, w), dtype=np.float32)
        return mask_hw.astype(np.float32), z, z

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    er = cv2.erode(m, k)
    di = cv2.dilate(m, k)
    boundary = ((di.astype(np.int32) - er.astype(np.int32)) > 0).astype(np.float32)

    dt = cv2.distanceTransform(m, cv2.DIST_L2, 5).astype(np.float32)
    dmax = float(dt.max())
    if dmax > 1e-6:
        dt = dt / dmax
    dt = dt * m.astype(np.float32)

    return mask_hw.astype(np.float32), boundary, dt


class RockSegDataset(Dataset):
    @staticmethod
    def list_sorted_images(image_dir: str) -> List[Path]:
        root = Path(image_dir)
        return sorted([p for p in root.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}])

    def __init__(
        self,
        image_dir: str,
        mask_dir: str,
        img_size: Tuple[int, int] = (256, 256),
        indices: Optional[List[int]] = None,
        augment: bool = False,
        aux_targets: bool = False,
    ) -> None:
        self.image_dir = Path(image_dir)
        self.mask_dir = Path(mask_dir)
        self.img_size = img_size
        self.augment = augment
        self.aux_targets = bool(aux_targets)
        all_images = self.list_sorted_images(str(self.image_dir))
        if len(all_images) == 0:
            raise ValueError(f"No images found in {self.image_dir}")
        if indices is not None:
            self.images = [all_images[i] for i in indices]
        else:
            self.images = all_images
        if len(self.images) == 0:
            raise ValueError("No images selected for this split.")

    def __len__(self) -> int:
        return len(self.images)

    def _apply_augment(self, image: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if not self.augment:
            return image, mask

        if np.random.random() < 0.5:
            image = np.ascontiguousarray(image[:, ::-1])
            mask = np.ascontiguousarray(mask[:, ::-1])
        if np.random.random() < 0.5:
            image = np.ascontiguousarray(image[::-1])
            mask = np.ascontiguousarray(mask[::-1])

        k = np.random.randint(0, 4)
        if k:
            image = np.rot90(image, k)
            mask = np.rot90(mask, k)

        alpha = np.random.uniform(0.85, 1.15)
        beta = np.random.uniform(-0.06, 0.06)
        image = np.clip(image * alpha + beta, 0.0, 1.0)

        if np.random.random() < 0.25:
            noise = np.random.normal(0.0, 0.02, image.shape).astype(np.float32)
            image = np.clip(image + noise, 0.0, 1.0)

        return image, mask

    def __getitem__(self, index: int):
        image_path = self.images[index]
        mask_path = self.mask_dir / image_path.name
        if not mask_path.exists():
            raise FileNotFoundError(f"Mask not found for {image_path.name}: {mask_path}")

        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if image is None or mask is None:
            raise ValueError(f"Failed to read: {image_path} or {mask_path}")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, self.img_size, interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask, self.img_size, interpolation=cv2.INTER_NEAREST)

        image = image.astype(np.float32) / 255.0
        mask = (mask > 127).astype(np.float32)

        image, mask = self._apply_augment(image, mask)

        image = np.ascontiguousarray(image)
        mask = np.ascontiguousarray(mask)
        image = np.transpose(image, (2, 0, 1))

        if self.aux_targets:
            m_hw, bd_hw, dt_hw = auxiliary_from_mask(mask)
            tgt = np.stack([m_hw, bd_hw, dt_hw], axis=0)
            return torch.from_numpy(image), torch.from_numpy(tgt.astype(np.float32))
        mask = np.expand_dims(mask, axis=0)
        return torch.from_numpy(image), torch.from_numpy(mask)
