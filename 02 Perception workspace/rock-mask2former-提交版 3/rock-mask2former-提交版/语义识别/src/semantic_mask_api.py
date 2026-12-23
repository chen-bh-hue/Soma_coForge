"""
单张图语义分割（U-Net）接口，供外部项目（如 second/filter_instances_by_semantic.py）导入。
与 src/infer.py 默认分支一致：全分辨率二值掩码 255=岩石、0=背景，可选形态学 refine。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from model import build_model
from utils import predict_mask, refine_binary_mask_stone

_model_dev_cache: dict[tuple[str, str], tuple[torch.nn.Module, torch.device]] = {}


def resolve_semantic_cnn_device(requested: str | None) -> torch.device:
    if requested and str(requested).strip():
        return torch.device(str(requested).strip())
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_semantic_cnn_model(
    weights: str | Path,
    *,
    device: torch.device | str | None = None,
) -> tuple[torch.nn.Module, torch.device]:
    """加载权重（带简单进程内缓存，键为 绝对路径 + device）。"""
    wp = Path(weights).expanduser().resolve()
    if not wp.is_file():
        raise FileNotFoundError(f"语义分割权重不存在: {wp}")
    dev = device if isinstance(device, torch.device) else resolve_semantic_cnn_device(str(device) if device else None)
    key = (str(wp), str(dev))
    if key in _model_dev_cache:
        return _model_dev_cache[key]

    ckpt = torch.load(str(wp), map_location=dev)
    state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt

    arch = ""
    if isinstance(ckpt, dict):
        arch = str(ckpt.get("arch", "") or "").strip()
    if not arch:
        arch = "unet"

    out_ch = int(ckpt.get("out_channels", 1)) if isinstance(ckpt, dict) else 1
    if out_ch < 1:
        out_ch = 1
    model = build_model(arch, in_channels=3, out_channels=out_ch).to(dev)
    try:
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError:
        alt = "attention_unet" if arch == "unet" else "unet"
        model = build_model(alt, in_channels=3, out_channels=1).to(dev)
        model.load_state_dict(state_dict, strict=True)
    model.eval()
    _model_dev_cache[key] = (model, dev)
    return model, dev


def predict_semantic_mask_uint8(
    image_bgr: np.ndarray,
    *,
    weights: str | Path,
    device: torch.device | str | None = None,
    img_size: tuple[int, int] = (384, 384),
    threshold: float = 0.5,
    use_tta: bool = True,
    full_resolution: bool = True,
    no_morph_refine: bool = False,
    morph_kernel: int = 3,
    morph_open_iters: int = 1,
    morph_close_iters: int = 2,
) -> np.ndarray:
    """
    返回 uint8 (H,W)：255=岩石前景，0=背景。image_bgr 为 OpenCV BGR uint8。
    """
    model, dev = load_semantic_cnn_model(weights, device=device)
    mask = predict_mask(
        model,
        image_bgr,
        (int(img_size[0]), int(img_size[1])),
        dev,
        threshold=float(threshold),
        use_tta=use_tta,
        full_resolution=full_resolution,
    )
    if not no_morph_refine:
        mask = refine_binary_mask_stone(
            mask,
            kernel_size=int(morph_kernel),
            open_iters=int(morph_open_iters),
            close_iters=int(morph_close_iters),
        )
    return mask


def predict_semantic_mask_from_path(
    image_path: str | Path,
    **kwargs: Any,
) -> np.ndarray:
    """从文件路径读取 BGR 再推理。"""
    p = Path(image_path)
    bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"无法读取图像: {p}")
    return predict_semantic_mask_uint8(bgr, **kwargs)
