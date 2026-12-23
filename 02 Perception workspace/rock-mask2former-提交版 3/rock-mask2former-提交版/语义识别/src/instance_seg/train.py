"""
Train Mask R-CNN (ResNet50-FPN) on rock instance masks (per-pixel instance IDs).
Run from repo root:  python src/train_instance_seg.py ...
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import torch
from torch.optim import SGD
from torch.utils.data import DataLoader
from torchvision.models.detection import maskrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor

from instance_seg.dataset import RockInstanceDataset


def build_model(num_classes: int = 2, pretrained: bool = True) -> torch.nn.Module:
    """
    num_classes: background + rock => 2.
    If pretrained, load COCO Mask R-CNN weights then replace box/mask heads.
    """
    try:
        from torchvision.models.detection import MaskRCNN_ResNet50_FPN_Weights

        w = MaskRCNN_ResNet50_FPN_Weights.DEFAULT if pretrained else None
        model = maskrcnn_resnet50_fpn(weights=w)
    except Exception:
        model = maskrcnn_resnet50_fpn(weights="DEFAULT" if pretrained else None)  # type: ignore[arg-type]
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    model.roi_heads.mask_predictor = MaskRCNNPredictor(in_features_mask, 256, num_classes)
    return model


def collate_fn(batch):
    return tuple(zip(*batch))


def parse_args():
    p = argparse.ArgumentParser(description="Train Mask R-CNN instance segmentation for rocks.")
    p.add_argument("--images", type=str, default="data/images", help="Training images directory.")
    p.add_argument("--masks", type=str, default="data/masks", help="Instance ID label masks directory.")
    p.add_argument("--epochs", type=int, default=24)
    p.add_argument("--batch_size", type=int, default=2, help="Keep small; each sample is one image list.")
    p.add_argument("--lr", type=float, default=0.0025, help="SGD learning rate (Mask R-CNN default scale uses bs=2 reference).")
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--img_size", type=int, default=512, help="Square resize side for train/val.")
    p.add_argument("--min_instance_px", type=int, default=30, help="Drop instances smaller than this (in resized space).")
    p.add_argument("--val_ratio", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--checkpoint_dir", type=str, default="checkpoints/instance_seg")
    p.add_argument("--no_pretrained", action="store_true", help="Random init (not recommended for small data).")
    p.add_argument("--resume", type=str, default="", help="Path to checkpoint .pth to resume.")
    return p.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    full = RockInstanceDataset(
        args.images,
        args.masks,
        image_size=args.img_size,
        min_instance_px=args.min_instance_px,
        augment=True,
    )
    n = len(full)
    if n < 2:
        raise ValueError("Need at least 2 images for train/val split.")
    val_n = max(1, int(n * args.val_ratio))
    train_n = n - val_n
    indices = list(range(n))
    random.shuffle(indices)
    val_idx = sorted(indices[:val_n])
    train_idx = sorted(indices[val_n:])

    train_set = RockInstanceDataset(
        args.images,
        args.masks,
        image_size=args.img_size,
        min_instance_px=args.min_instance_px,
        augment=True,
        image_ids=train_idx,
    )
    val_set = RockInstanceDataset(
        args.images,
        args.masks,
        image_size=args.img_size,
        min_instance_px=args.min_instance_px,
        augment=False,
        image_ids=val_idx,
    )

    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=torch.cuda.is_available(),
    )

    model = build_model(num_classes=2, pretrained=not args.no_pretrained).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = SGD(params, lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay)

    start_epoch = 1
    if args.resume:
        ck = torch.load(args.resume, map_location=device)
        model.load_state_dict(ck["model_state_dict"])
        if "optimizer_state_dict" in ck:
            optimizer.load_state_dict(ck["optimizer_state_dict"])
        start_epoch = int(ck.get("epoch", 0)) + 1

    out_dir = Path(args.checkpoint_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "train_args.json").open("w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2)

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        train_loss = 0.0
        train_batches = 0
        for images, targets in train_loader:
            images = [im.to(device) for im in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            loss_dict = model(images, targets)
            losses = sum(loss_dict.values())

            optimizer.zero_grad(set_to_none=True)
            losses.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            optimizer.step()

            train_loss += float(losses.detach().cpu())
            train_batches += 1

        model.train()
        val_loss = 0.0
        val_batches = 0
        with torch.no_grad():
            for images, targets in val_loader:
                images = [im.to(device) for im in images]
                targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
                loss_dict = model(images, targets)
                val_loss += float(sum(loss_dict.values()).cpu())
                val_batches += 1

        tr = train_loss / max(train_batches, 1)
        va = val_loss / max(val_batches, 1)
        print(f"Epoch {epoch}/{args.epochs}  train_loss={tr:.4f}  val_loss={va:.4f}")

        ckpt = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_loss": va,
            "img_size": args.img_size,
            "num_classes": 2,
        }
        torch.save(ckpt, out_dir / "latest.pth")

        best_path = out_dir / "best.pth"
        save_best = True
        if best_path.exists():
            prev = torch.load(best_path, map_location="cpu")
            if va >= float(prev.get("val_loss", 1e18)):
                save_best = False
        if save_best:
            torch.save(ckpt, best_path)
            print(f"  saved best (val_loss={va:.4f}) -> {best_path}")


if __name__ == "__main__":
    main()
