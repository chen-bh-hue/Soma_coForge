"""Print a compact training progress table from metrics.csv or latest.pth history."""

import argparse
import csv
from pathlib import Path
from typing import List

import torch


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Show rock segmentation training progress.")
    p.add_argument(
        "--checkpoint_dir",
        type=str,
        default="checkpoints/optimized_retrain",
        help="Directory containing metrics.csv and/or latest.pth.",
    )
    p.add_argument("--last", type=int, default=0, help="If >0, only show the last N epochs.")
    return p.parse_args()


def load_from_csv(path: Path) -> tuple[List[str], List[List[str]]]:
    if not path.exists():
        return [], []
    with path.open(encoding="utf-8") as f:
        rows = list(csv.reader(f))
    if not rows:
        return [], []
    return rows[0], rows[1:]


def load_from_checkpoint(path: Path) -> tuple[List[str], List[List[str]]]:
    if not path.exists():
        return [], []
    ckpt = torch.load(str(path), map_location="cpu")
    h = ckpt.get("history") or {}
    n = len(h.get("train_loss", []))
    if n == 0:
        return [], []
    header = ["epoch", "train_loss", "val_loss", "train_dice", "val_dice", "train_iou", "val_iou"]
    body: List[List[str]] = []
    for i in range(n):
        body.append(
            [
                str(i + 1),
                f"{h['train_loss'][i]:.6f}",
                f"{h['val_loss'][i]:.6f}",
                f"{h['train_dice'][i]:.6f}",
                f"{h['val_dice'][i]:.6f}",
                f"{h['train_iou'][i]:.6f}",
                f"{h['val_iou'][i]:.6f}",
            ]
        )
    return header, body


def print_table(header: List[str], rows: List[List[str]], last_n: int) -> None:
    if not rows:
        print("No completed epochs yet (metrics.csv missing or empty, history empty).")
        print("If training is running, wait until the first epoch finishes or watch the tqdm bar.")
        return
    if last_n > 0:
        rows = rows[-last_n:]
    widths = [max(len(header[i]), max((len(r[i]) for r in rows), default=0)) for i in range(len(header))]
    sep = " | "
    line = sep.join(h.ljust(widths[i]) for i, h in enumerate(header))
    print(line)
    print(sep.join("-" * widths[i] for i in range(len(header))))
    for r in rows:
        print(sep.join(r[i].ljust(widths[i]) for i in range(len(r))))


def main() -> None:
    args = parse_args()
    root = Path(args.checkpoint_dir)
    csv_path = root / "metrics.csv"
    ckpt_path = root / "latest.pth"

    header, body = load_from_csv(csv_path)
    if not body and ckpt_path.exists():
        header, body = load_from_checkpoint(ckpt_path)

    print(f"Checkpoint dir: {root.resolve()}")
    print()
    print_table(header, body, args.last)


if __name__ == "__main__":
    main()
