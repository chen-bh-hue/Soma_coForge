from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch


def predict_probability(
    model: torch.nn.Module,
    image_bgr: np.ndarray,
    img_size: Tuple[int, int],
    device: torch.device,
    use_tta: bool = True,
    full_resolution: bool = True,
) -> np.ndarray:
    """Rock probability map in [0, 1], shape (H, W) at full image size when full_resolution=True."""
    model.eval()
    h0, w0 = image_bgr.shape[:2]
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, img_size, interpolation=cv2.INTER_LINEAR)
    x = resized.astype(np.float32) / 255.0
    x = np.transpose(x, (2, 0, 1))
    x = np.expand_dims(x, axis=0)
    tensor = torch.from_numpy(x).to(device)
    with torch.no_grad():
        logits = model(tensor)
        if logits.shape[1] > 1:
            logits = logits[:, 0:1, :, :]
        if use_tta:
            logits_hf = model(torch.flip(tensor, dims=[3]))
            if logits_hf.shape[1] > 1:
                logits_hf = logits_hf[:, 0:1, :, :]
            logits = 0.5 * (logits + torch.flip(logits_hf, dims=[3]))
        prob = torch.sigmoid(logits)[0, 0].float().cpu().numpy()

    if full_resolution and (prob.shape[1] != w0 or prob.shape[0] != h0):
        prob = cv2.resize(prob, (w0, h0), interpolation=cv2.INTER_LINEAR)
    return prob.astype(np.float32)


def predict_mask(
    model: torch.nn.Module,
    image_bgr: np.ndarray,
    img_size: Tuple[int, int],
    device: torch.device,
    threshold: float = 0.5,
    use_tta: bool = True,
    full_resolution: bool = True,
) -> np.ndarray:
    """Resize to network input, optional horizontal-flip TTA, upsample probs to original size for crisp contours."""
    prob = predict_probability(model, image_bgr, img_size, device, use_tta=use_tta, full_resolution=full_resolution)
    return (prob > threshold).astype(np.uint8) * 255


def extract_instances_watershed(
    prob: np.ndarray,
    image_bgr: np.ndarray,
    threshold: float,
    min_area: int,
    opening_kernel: int = 3,
    opening_iters: int = 1,
    sure_fg_dist_ratio: float = 0.45,
    sure_bg_dilate_iter: int = 5,
) -> Tuple[List[np.ndarray], np.ndarray]:
    """
    Split touching foreground using distance-transform seeds + cv2.watershed on the BGR image.
    Returns (instances, union_mask) where union_mask is uint8 0/255 (union of instance regions, boundaries omitted).
    Falls back to plain connected-components on the opened binary mask if watershed yields no valid instance.
    """
    h, w = prob.shape[:2]
    fg = (prob >= float(threshold)).astype(np.uint8) * 255
    if int(fg.max()) == 0:
        return [], fg

    ksz = max(3, int(opening_kernel) | 1)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksz, ksz))
    oi = int(opening_iters)
    if oi <= 0:
        opened = fg
    else:
        opened = cv2.morphologyEx(fg, cv2.MORPH_OPEN, k, iterations=oi)
    if int(opened.max()) == 0:
        opened = fg

    dist = cv2.distanceTransform(opened, cv2.DIST_L2, 5)
    dmax = float(dist.max())
    if dmax < 1e-6:
        insts = extract_instances(opened, min_area=min_area)
        union = np.zeros_like(opened, dtype=np.uint8)
        for im in insts:
            union = cv2.bitwise_or(union, im)
        return insts, union if int(union.max()) > 0 else opened

    ratio = float(np.clip(sure_fg_dist_ratio, 0.05, 0.95))
    thr = ratio * dmax
    _, sure_fg = cv2.threshold(dist, thr, 255, cv2.THRESH_BINARY)
    sure_fg = sure_fg.astype(np.uint8)
    if int(sure_fg.max()) == 0:
        thr = max(0.08 * dmax, dmax * min(ratio * 0.45, 0.35))
        _, sure_fg = cv2.threshold(dist, thr, 255, cv2.THRESH_BINARY)
        sure_fg = sure_fg.astype(np.uint8)

    dil_it = max(1, int(sure_bg_dilate_iter))
    sure_bg = cv2.dilate(opened, k, iterations=dil_it)
    unknown = cv2.subtract(sure_bg, sure_fg)

    n_markers, markers = cv2.connectedComponents(sure_fg)
    markers = markers.astype(np.int32)
    markers = markers + 1
    markers[unknown == 255] = 0

    if image_bgr.shape[0] != h or image_bgr.shape[1] != w:
        img3 = cv2.resize(image_bgr, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        img3 = image_bgr.copy()

    cv2.watershed(img3, markers)

    instances: List[np.ndarray] = []
    for lid in range(2, int(markers.max()) + 1):
        inst = (markers == lid).astype(np.uint8) * 255
        area = int((inst > 0).sum())
        if area < min_area:
            continue
        instances.append(inst)

    if len(instances) == 0:
        instances = extract_instances(opened, min_area=min_area)

    union = np.zeros((h, w), dtype=np.uint8)
    for im in instances:
        union = cv2.bitwise_or(union, im)
    if int(union.max()) == 0:
        union = opened
    return instances, union


def draw_and_save_contours(original_bgr: np.ndarray, mask_255: np.ndarray, output_path: str) -> None:
    out = original_bgr.copy()
    mask = cv2.resize(mask_255, (out.shape[1], out.shape[0]), interpolation=cv2.INTER_NEAREST)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, (0, 0, 255), 2)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(output_path, out)


def refine_binary_mask_stone(
    mask_255: np.ndarray,
    kernel_size: int = 3,
    open_iters: int = 1,
    close_iters: int = 2,
) -> np.ndarray:
    """
    Morphology like stone/segment_and_extract_rocks: OPEN then CLOSE on binary mask.
    Reduces speckle and small gaps before connected-components / contour viz.
    """
    k = max(3, int(kernel_size) | 1)
    kernel = np.ones((k, k), dtype=np.uint8)
    m = np.asarray(mask_255, dtype=np.uint8).copy()
    if int(m.max()) == 0:
        return m
    oi = max(0, int(open_iters))
    ci = max(0, int(close_iters))
    if oi > 0:
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, kernel, iterations=oi)
    if ci > 0:
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel, iterations=ci)
    return m


def extract_instances(mask_255: np.ndarray, min_area: int = 30) -> List[np.ndarray]:
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats((mask_255 > 0).astype(np.uint8), connectivity=8)
    instances: List[np.ndarray] = []
    for label_id in range(1, num_labels):
        area = int(stats[label_id, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        inst = (labels == label_id).astype(np.uint8) * 255
        instances.append(inst)
    return instances


def _color_palette_bgr() -> List[Tuple[int, int, int]]:
    return [
        (30, 144, 255),
        (60, 179, 113),
        (138, 43, 226),
        (0, 140, 255),
        (255, 0, 255),
        (50, 205, 50),
        (0, 215, 255),
        (147, 20, 255),
        (255, 191, 0),
        (205, 90, 106),
        (127, 255, 0),
        (255, 105, 65),
    ]


def draw_overlay_and_contours(
    original_bgr: np.ndarray,
    instances: List[np.ndarray],
    alpha: float = 0.65,
) -> np.ndarray:
    out = original_bgr.copy()
    palette = _color_palette_bgr()
    h, w = out.shape[:2]
    for idx, inst in enumerate(instances):
        mask = cv2.resize(inst, (w, h), interpolation=cv2.INTER_NEAREST)
        color = palette[idx % len(palette)]
        binary = mask > 0
        if not np.any(binary):
            continue

        color_layer = np.zeros_like(out, dtype=np.uint8)
        color_layer[:, :] = color
        out[binary] = (alpha * color_layer[binary] + (1.0 - alpha) * out[binary]).astype(np.uint8)

        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, color, 2)
    return out


def draw_stone_style_contours(
    original_bgr: np.ndarray,
    instances: List[np.ndarray],
    min_area: int = 0,
    label_scale: float = 0.7,
    contour_thickness: int = 2,
) -> np.ndarray:
    """
    High-contrast viz similar to stone/segment_and_extract_rocks:
    green outer contours, red index at centroid (largest rocks first).
    """
    out = original_bgr.copy()
    h, w = out.shape[:2]
    green = (0, 255, 0)
    red = (0, 0, 255)

    scored: List[Tuple[int, np.ndarray]] = []
    for inst in instances:
        inst_r = cv2.resize(inst, (w, h), interpolation=cv2.INTER_NEAREST)
        area = int((inst_r > 0).sum())
        if area < min_area:
            continue
        scored.append((area, inst_r))
    scored.sort(key=lambda x: x[0], reverse=True)

    idx = 1
    for _area, inst in scored:
        contours, _ = cv2.findContours(inst.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        cv2.drawContours(out, contours, -1, green, contour_thickness)
        m = cv2.moments(inst.astype(np.uint8))
        if m["m00"] > 1e-6:
            cx = int(m["m10"] / m["m00"])
            cy = int(m["m01"] / m["m00"])
            fs = float(label_scale)
            cv2.putText(out, str(idx), (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, fs, red, 2, cv2.LINE_AA)
        idx += 1
    return out


def collect_instance_stats(instances: List[np.ndarray], scale_to_image: Tuple[int, int] | None = None) -> Dict[str, object]:
    areas: List[int] = []
    for inst in instances:
        if scale_to_image is not None:
            inst = cv2.resize(inst, scale_to_image, interpolation=cv2.INTER_NEAREST)
        areas.append(int((inst > 0).sum()))
    return {
        "rock_count": len(areas),
        "total_area_px": int(sum(areas)),
        "areas_px": areas,
    }
