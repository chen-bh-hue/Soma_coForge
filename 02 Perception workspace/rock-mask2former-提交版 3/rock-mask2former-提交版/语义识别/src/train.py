import argparse
import csv
import random
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import RockSegDataset
from losses import BCEDiceLoss, RockAuxGeometryLoss
from model import build_model
from progress_html import sync_root_progress_file


def parse_args():
    parser = argparse.ArgumentParser(description="Train CNN for rock segmentation.")
    parser.add_argument("--images", type=str, default="data/images", help="Training images folder.")
    parser.add_argument("--masks", type=str, default="data/masks", help="Training masks folder.")
    parser.add_argument(
        "--arch",
        type=str,
        default="attention_unet",
        help="Model architecture: attention_unet (recommended) or unet.",
    )
    parser.add_argument("--epochs", type=int, default=60, help="Number of epochs.")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Peak / initial learning rate.")
    parser.add_argument("--weight_decay", type=float, default=1e-4, help="AdamW weight decay.")
    parser.add_argument("--img_size", type=int, default=384, help="Input width and height.")
    parser.add_argument("--val_ratio", type=float, default=0.2, help="Validation split ratio.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--patience", type=int, default=12, help="Early stopping patience.")
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints", help="Checkpoint output directory.")
    parser.add_argument("--resume", type=str, default="", help="Path to a checkpoint (.pth) to resume training.")
    parser.add_argument(
        "--save_every",
        type=int,
        default=5,
        help="Save extra checkpoint every N epochs (in addition to latest/best).",
    )
    parser.add_argument("--bce_weight", type=float, default=0.5, help="Weight for BCE term in combined loss.")
    parser.add_argument("--dice_weight", type=float, default=0.5, help="Weight for Dice term in combined loss.")
    parser.add_argument("--eta_min", type=float, default=1e-6, help="Minimum LR for cosine schedule.")
    parser.add_argument(
        "--log_interval",
        type=int,
        default=10,
        help="Every N training/val batches print one line with loss/dice/iou (survives background logs). 0 = tqdm bar only.",
    )
    parser.add_argument(
        "--aux_targets",
        action="store_true",
        help="Auto-derived boundary + normalized DT auxiliary heads (3-channel output; no new human labels).",
    )
    parser.add_argument("--lambda_bd", type=float, default=0.12, help="Weight for boundary BCE auxiliary loss.")
    parser.add_argument("--lambda_dt", type=float, default=0.18, help="Weight for DT smooth-L1 auxiliary loss.")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_batch_metrics(logits: torch.Tensor, targets: torch.Tensor) -> Dict[str, float]:
    probs = torch.sigmoid(logits)
    preds = (probs > 0.5).float()
    targets = targets.float()
    intersection = (preds * targets).sum(dim=(1, 2, 3))
    union = (preds + targets - preds * targets).sum(dim=(1, 2, 3))
    pred_sum = preds.sum(dim=(1, 2, 3))
    tgt_sum = targets.sum(dim=(1, 2, 3))
    eps = 1e-6
    dice = ((2.0 * intersection + eps) / (pred_sum + tgt_sum + eps)).mean().item()
    iou = ((intersection + eps) / (union + eps)).mean().item()
    return {"dice": dice, "iou": iou}


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    desc: str,
    log_interval: int = 0,
) -> Dict[str, float]:
    is_train = optimizer is not None
    model.train(is_train)
    total_loss = 0.0
    total_dice = 0.0
    total_iou = 0.0
    n_batches = len(loader)
    pbar = tqdm(loader, desc=desc, file=sys.stdout, dynamic_ncols=True, mininterval=0.5)
    for step, (images, masks) in enumerate(pbar, start=1):
        images = images.to(device)
        masks = masks.to(device)
        if is_train:
            optimizer.zero_grad()

        with torch.set_grad_enabled(is_train):
            logits = model(images)
            loss = criterion(logits, masks)
            if masks.shape[1] >= 3:
                metrics = compute_batch_metrics(logits[:, 0:1], masks[:, 0:1])
            else:
                metrics = compute_batch_metrics(logits, masks)
            if is_train:
                loss.backward()
                optimizer.step()

        total_loss += loss.item()
        total_dice += metrics["dice"]
        total_iou += metrics["iou"]
        pbar.set_postfix(loss=f"{loss.item():.4f}", dice=f"{metrics['dice']:.4f}", iou=f"{metrics['iou']:.4f}")

        if log_interval > 0 and step % log_interval == 0:
            tqdm.write(
                f"  {desc} | batch {step}/{n_batches} | "
                f"loss={loss.item():.4f} dice={metrics['dice']:.4f} iou={metrics['iou']:.4f} | "
                f"epoch_mean loss={total_loss/step:.4f} dice={total_dice/step:.4f} iou={total_iou/step:.4f}"
            )

    n = max(1, len(loader))
    return {"loss": total_loss / n, "dice": total_dice / n, "iou": total_iou / n}


def save_curves(history: Dict[str, List[float]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = list(range(1, len(history["train_loss"]) + 1))
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 3, 1)
    plt.plot(epochs, history["train_loss"], label="train_loss")
    plt.plot(epochs, history["val_loss"], label="val_loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(alpha=0.3)

    plt.subplot(1, 3, 2)
    plt.plot(epochs, history["train_dice"], label="train_dice")
    plt.plot(epochs, history["val_dice"], label="val_dice")
    plt.xlabel("Epoch")
    plt.ylabel("Dice")
    plt.legend()
    plt.grid(alpha=0.3)

    plt.subplot(1, 3, 3)
    plt.plot(epochs, history["train_iou"], label="train_iou")
    plt.plot(epochs, history["val_iou"], label="val_iou")
    plt.xlabel("Epoch")
    plt.ylabel("IoU")
    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def append_epoch_metrics_csv(
    csv_path: Path,
    epoch_display: int,
    train_stats: Dict[str, float],
    val_stats: Dict[str, float],
    lr: float,
    best_val_loss: float,
    improved: bool,
) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(
                [
                    "epoch",
                    "train_loss",
                    "val_loss",
                    "train_dice",
                    "val_dice",
                    "train_iou",
                    "val_iou",
                    "lr",
                    "best_val_loss",
                    "improved",
                ]
            )
        w.writerow(
            [
                epoch_display,
                f"{train_stats['loss']:.6f}",
                f"{val_stats['loss']:.6f}",
                f"{train_stats['dice']:.6f}",
                f"{val_stats['dice']:.6f}",
                f"{train_stats['iou']:.6f}",
                f"{val_stats['iou']:.6f}",
                f"{lr:.2e}",
                f"{best_val_loss:.6f}" if best_val_loss < float("inf") else "",
                int(improved),
            ]
        )


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: CosineAnnealingLR,
    epoch: int,
    best_val_loss: float,
    history: Dict[str, List[float]],
    arch: str,
    save_path: Path,
    out_channels: int = 1,
    aux_targets: bool = False,
) -> None:
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "arch": arch,
            "out_channels": int(out_channels),
            "aux_targets": bool(aux_targets),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_val_loss": best_val_loss,
            "history": history,
        },
        str(save_path),
    )


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    all_paths = RockSegDataset.list_sorted_images(args.images)
    n = len(all_paths)
    if n == 0:
        raise ValueError(f"No images in {args.images}")
    val_size = max(1, int(n * args.val_ratio))
    train_size = n - val_size
    if train_size <= 0:
        raise ValueError("Training set is empty. Decrease --val_ratio or add more data.")

    indices = list(range(n))
    random.shuffle(indices)
    val_indices = indices[:val_size]
    train_indices = indices[val_size:]

    size_hw = (args.img_size, args.img_size)
    train_set = RockSegDataset(
        args.images, args.masks, size_hw, indices=train_indices, augment=True, aux_targets=args.aux_targets
    )
    val_set = RockSegDataset(
        args.images, args.masks, size_hw, indices=val_indices, augment=False, aux_targets=args.aux_targets
    )

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=0)
    out_ch = 3 if args.aux_targets else 1
    aux_note = " aux_targets=boundary+DT (3ch)" if args.aux_targets else ""
    print(f"Train samples: {len(train_set)}, Val samples: {len(val_set)}, arch={args.arch}, out_channels={out_ch}{aux_note}")

    model = build_model(args.arch, in_channels=3, out_channels=out_ch).to(device)
    if args.aux_targets:
        criterion = RockAuxGeometryLoss(
            bce_weight=args.bce_weight,
            dice_weight=args.dice_weight,
            lambda_boundary=args.lambda_bd,
            lambda_dt=args.lambda_dt,
        )
    else:
        criterion = BCEDiceLoss(bce_weight=args.bce_weight, dice_weight=args.dice_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(1, args.epochs), eta_min=args.eta_min)

    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    latest_ckpt = checkpoint_dir / "latest.pth"
    best_ckpt = checkpoint_dir / "best.pth"
    curve_path = checkpoint_dir / "training_curves.png"
    metrics_csv = checkpoint_dir / "metrics.csv"
    print(f"Per-epoch metrics CSV: {metrics_csv}")

    start_epoch = 0
    best_val_loss = float("inf")
    no_improve_epochs = 0
    history: Dict[str, List[float]] = {
        "train_loss": [],
        "val_loss": [],
        "train_dice": [],
        "val_dice": [],
        "train_iou": [],
        "val_iou": [],
        "lr": [],
    }

    if args.resume:
        resume_path = Path(args.resume)
        if not resume_path.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
        ckpt = torch.load(str(resume_path), map_location=device)
        resume_out = int(ckpt.get("out_channels", 1))
        resume_aux = bool(ckpt.get("aux_targets", False))
        if resume_out != out_ch or resume_aux != args.aux_targets:
            raise ValueError(
                f"Resume mismatch: checkpoint has out_channels={resume_out}, aux_targets={resume_aux}; "
                f"current run has out_channels={out_ch}, aux_targets={args.aux_targets}. Use matching flags or a fresh --checkpoint_dir."
            )
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        sched_state = ckpt.get("scheduler_state_dict")
        if sched_state is not None:
            scheduler.load_state_dict(sched_state)
        resume_arch = ckpt.get("arch")
        if resume_arch and resume_arch != args.arch:
            print(f"Warning: resume arch={resume_arch} differs from --arch={args.arch}; using saved weights only.")
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        loaded_history = ckpt.get("history", None)
        if isinstance(loaded_history, dict):
            for k in history.keys():
                history[k] = list(loaded_history.get(k, []))
        if len(history.get("lr", [])) != len(history["train_loss"]):
            history["lr"] = [0.0] * len(history["train_loss"])
        print(f"Resumed from: {resume_path} (start epoch {start_epoch + 1})")

    repo_root = Path(__file__).resolve().parent.parent
    sync_root_progress_file(
        repo_root,
        checkpoint_dir,
        history,
        {
            "updated": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "epoch_done": len(history["train_loss"]),
            "epochs_total": args.epochs,
            "best_val_loss": f"{best_val_loss:.4f}" if best_val_loss < float("inf") else "—",
            "no_improve": no_improve_epochs,
            "patience": args.patience,
            "arch": args.arch,
        },
    )
    dash_cn = repo_root / "查看训练进度.html"
    dash_en = repo_root / "OPEN_TRAINING_PROGRESS.html"
    print(
        "\n进度看板（每轮结束自动更新，用浏览器打开任一文件）:\n"
        f"  {dash_cn.resolve()}\n"
        f"  {dash_en.resolve()}   ← Cursor 里按 Ctrl+P 输入 OPEN 即可搜到\n"
    )

    for epoch in range(start_epoch, args.epochs):
        li = args.log_interval
        train_stats = run_epoch(
            model, train_loader, criterion, device, optimizer, desc=f"Train {epoch + 1}/{args.epochs}", log_interval=li
        )
        with torch.no_grad():
            val_stats = run_epoch(
                model, val_loader, criterion, device, None, desc=f"Val   {epoch + 1}/{args.epochs}", log_interval=li
            )

        scheduler.step()

        history["train_loss"].append(train_stats["loss"])
        history["val_loss"].append(val_stats["loss"])
        history["train_dice"].append(train_stats["dice"])
        history["val_dice"].append(val_stats["dice"])
        history["train_iou"].append(train_stats["iou"])
        history["val_iou"].append(val_stats["iou"])
        history["lr"].append(float(scheduler.get_last_lr()[0]))

        tqdm.write(
            f"Epoch {epoch + 1}/{args.epochs}: "
            f"train_loss={train_stats['loss']:.4f} val_loss={val_stats['loss']:.4f} "
            f"train_dice={train_stats['dice']:.4f} val_dice={val_stats['dice']:.4f} "
            f"train_iou={train_stats['iou']:.4f} val_iou={val_stats['iou']:.4f} "
            f"lr={scheduler.get_last_lr()[0]:.2e}"
        )

        save_checkpoint(
            model,
            optimizer,
            scheduler,
            epoch,
            best_val_loss,
            history,
            args.arch,
            latest_ckpt,
            out_channels=out_ch,
            aux_targets=args.aux_targets,
        )
        if args.save_every > 0 and (epoch + 1) % args.save_every == 0:
            save_checkpoint(
                model,
                optimizer,
                scheduler,
                epoch,
                best_val_loss,
                history,
                args.arch,
                checkpoint_dir / f"epoch_{epoch + 1}.pth",
                out_channels=out_ch,
                aux_targets=args.aux_targets,
            )

        improved = val_stats["loss"] < best_val_loss
        lr_now = scheduler.get_last_lr()[0]
        if improved:
            best_val_loss = val_stats["loss"]
            no_improve_epochs = 0
            save_checkpoint(
                model,
                optimizer,
                scheduler,
                epoch,
                best_val_loss,
                history,
                args.arch,
                best_ckpt,
                out_channels=out_ch,
                aux_targets=args.aux_targets,
            )
            tqdm.write(f"New best model saved: {best_ckpt} (val_loss={best_val_loss:.4f})")
        else:
            no_improve_epochs += 1
            tqdm.write(f"No improvement for {no_improve_epochs} epoch(s).")

        append_epoch_metrics_csv(
            metrics_csv,
            epoch + 1,
            train_stats,
            val_stats,
            lr_now,
            best_val_loss,
            improved,
        )

        save_curves(history, curve_path)
        sync_root_progress_file(
            repo_root,
            checkpoint_dir,
            history,
            {
                "updated": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "epoch_done": epoch + 1,
                "epochs_total": args.epochs,
                "best_val_loss": f"{best_val_loss:.4f}" if best_val_loss < float("inf") else "—",
                "no_improve": no_improve_epochs,
                "patience": args.patience,
                "arch": args.arch,
            },
        )
        if no_improve_epochs >= args.patience:
            tqdm.write(f"Early stopping at epoch {epoch + 1} (patience={args.patience}).")
            break

    tqdm.write(f"Training complete. Latest: {latest_ckpt}, Best: {best_ckpt}")
    tqdm.write(f"Curves saved to: {curve_path}")


if __name__ == "__main__":
    main()
