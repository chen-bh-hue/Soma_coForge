"""
Run trained Mask R-CNN on images; save masks, stone-style contours, stats JSON/CSV.
Run from repo root:  python src/infer_instance_seg.py ...
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import List

_SRC = Path(__file__).resolve().parents[1]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import cv2
import numpy as np
import torch
from torchvision.models.detection import maskrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor

from utils import draw_stone_style_contours


def build_model(num_classes: int = 2) -> torch.nn.Module:
    model = maskrcnn_resnet50_fpn(weights=None, weights_backbone=None)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    model.roi_heads.mask_predictor = MaskRCNNPredictor(in_features_mask, 256, num_classes)
    return model


def parse_args():
    p = argparse.ArgumentParser(description="Infer Mask R-CNN rock instance segmentation.")
    p.add_argument("--weights", type=str, default="checkpoints/instance_seg/best.pth")
    p.add_argument("--input_dir", type=str, default="data/test_images")
    p.add_argument("--output_dir", type=str, default="outputs/instance_seg")
    p.add_argument("--img_size", type=int, default=512, help="Must match training resize if checkpoint stores this.")
    p.add_argument("--score_thresh", type=float, default=0.5, help="Filter predictions by score.")
    p.add_argument("--min_area", type=int, default=80, help="Drop instances smaller than this (full image px after resize back).")
    p.add_argument("--label_scale", type=float, default=0.7)
    return p.parse_args()


def predict_instances(
    model: torch.nn.Module,
    image_bgr: np.ndarray,
    img_size: int,
    device: torch.device,
    score_thresh: float,
) -> tuple[np.ndarray, List[np.ndarray]]:
    """
    Returns union mask uint8 0/255 at original resolution, list of instance masks uint8 0/255 same size.
    """
    h0, w0 = image_bgr.shape[:2]
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    resized = cv2.resize(rgb, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
    t = torch.from_numpy(resized).permute(2, 0, 1).contiguous()

    model.eval()
    with torch.no_grad():
        out = model([t.to(device)])[0]

    scores = out["scores"].cpu().numpy()
    masks = out["masks"].cpu().numpy()  # N,1,H,W probs
    keep = scores >= score_thresh
    masks = masks[keep]
    scores = scores[keep]

    inst_list_low: List[np.ndarray] = []
    for i in range(masks.shape[0]):
        m = (masks[i, 0] >= 0.5).astype(np.uint8) * 255
        inst_list_low.append(m)

    inst_full: List[np.ndarray] = []
    union = np.zeros((h0, w0), dtype=np.uint8)
    for m in inst_list_low:
        mf = cv2.resize(m, (w0, h0), interpolation=cv2.INTER_NEAREST)
        area = int((mf > 0).sum())
        if area < 1:
            continue
        inst_full.append(mf)
        union = cv2.bitwise_or(union, mf)

    return union, inst_full


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(args.weights, map_location=device)
    model = build_model(num_classes=int(ckpt.get("num_classes", 2))).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    img_size = int(ckpt.get("img_size", args.img_size))

    in_dir = Path(args.input_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(p for p in in_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"})
    if not files:
        raise ValueError(f"No images in {in_dir}")

    rows = []
    for fp in files:
        im = cv2.imread(str(fp), cv2.IMREAD_COLOR)
        if im is None:
            continue
        union, instances = predict_instances(model, im, img_size, device, args.score_thresh)
        # min_area filter
        filtered = [m for m in instances if int((m > 0).sum()) >= args.min_area]
        vis = draw_stone_style_contours(im, filtered, min_area=args.min_area, label_scale=args.label_scale)

        stem = fp.stem
        cv2.imwrite(str(out_dir / f"{stem}_mask.png"), union)
        cv2.imwrite(str(out_dir / f"{stem}_overlay_contour.png"), vis)
        areas = [int((m > 0).sum()) for m in filtered]
        stats = {"rock_count": len(areas), "total_area_px": int(sum(areas)), "areas_px": areas}
        with (out_dir / f"{stem}_stats.json").open("w", encoding="utf-8") as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)
        rows.append(
            {
                "image": fp.name,
                "rock_count": stats["rock_count"],
                "total_area_px": stats["total_area_px"],
                "areas_px": ";".join(str(a) for a in areas),
            }
        )
        print(f"Saved {stem}  rocks={stats['rock_count']}")

    csv_path = out_dir / "rock_instance_stats.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["image", "rock_count", "total_area_px", "areas_px"])
        w.writeheader()
        w.writerows(rows)
    print(f"Summary: {csv_path}")


if __name__ == "__main__":
    main()
