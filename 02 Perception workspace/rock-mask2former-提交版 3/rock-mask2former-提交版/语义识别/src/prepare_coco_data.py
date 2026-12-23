import argparse
import json
import shutil
import zipfile
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description="Convert COCO segmentation zip to training images and binary masks.")
    parser.add_argument("--zip_path", type=str, required=True, help="Path to COCO zip file.")
    parser.add_argument("--project_root", type=str, default=".", help="Project root path.")
    parser.add_argument("--split", type=str, default="train", help="Dataset split folder inside zip, default train.")
    parser.add_argument("--clean_output", action="store_true", help="Clean data/images and data/masks before writing.")
    return parser.parse_args()


def unzip_to_temp(zip_path: Path, target_dir: Path) -> None:
    if target_dir.exists():
        shutil.rmtree(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(target_dir)


def load_coco(json_path: Path) -> Dict:
    with json_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def clean_dirs(images_dir: Path, masks_dir: Path) -> None:
    for d in [images_dir, masks_dir]:
        d.mkdir(parents=True, exist_ok=True)
        for p in d.iterdir():
            if p.is_file():
                p.unlink()


def segmentation_to_mask(segmentation, mask: np.ndarray) -> None:
    if isinstance(segmentation, list):
        for poly in segmentation:
            if not poly or len(poly) < 6:
                continue
            pts = np.array(poly, dtype=np.float32).reshape(-1, 2)
            pts = np.round(pts).astype(np.int32)
            cv2.fillPoly(mask, [pts], 255)


def main():
    args = parse_args()
    zip_path = Path(args.zip_path)
    project_root = Path(args.project_root)
    split = args.split

    temp_dir = project_root / "data" / "_temp_coco"
    unzip_to_temp(zip_path, temp_dir)

    split_dir = temp_dir / split
    ann_path = split_dir / "_annotations.coco.json"
    if not ann_path.exists():
        raise FileNotFoundError(f"Annotation file not found: {ann_path}")

    data = load_coco(ann_path)
    images_dir = project_root / "data" / "images"
    masks_dir = project_root / "data" / "masks"
    if args.clean_output:
        clean_dirs(images_dir, masks_dir)
    else:
        images_dir.mkdir(parents=True, exist_ok=True)
        masks_dir.mkdir(parents=True, exist_ok=True)

    images_by_id: Dict[int, Dict] = {img["id"]: img for img in data.get("images", [])}
    anns_by_image: Dict[int, List[Dict]] = {}
    for ann in data.get("annotations", []):
        anns_by_image.setdefault(ann["image_id"], []).append(ann)

    converted = 0
    skipped = 0
    for image_id, image_info in images_by_id.items():
        file_name = image_info["file_name"]
        width = int(image_info["width"])
        height = int(image_info["height"])
        src_image = split_dir / file_name
        if not src_image.exists():
            skipped += 1
            continue

        mask = np.zeros((height, width), dtype=np.uint8)
        for ann in anns_by_image.get(image_id, []):
            segmentation_to_mask(ann.get("segmentation"), mask)

        dst_image = images_dir / file_name
        dst_mask = masks_dir / file_name
        shutil.copy2(src_image, dst_image)
        cv2.imwrite(str(dst_mask), mask)
        converted += 1

    print(f"Converted images: {converted}")
    print(f"Skipped images: {skipped}")
    print(f"Images dir: {images_dir}")
    print(f"Masks dir: {masks_dir}")


if __name__ == "__main__":
    main()
