import argparse
import csv
import json
import shutil
from pathlib import Path

import cv2
import torch

from model import build_model
from utils import (
    collect_instance_stats,
    draw_overlay_and_contours,
    draw_stone_style_contours,
    extract_instances,
    extract_instances_watershed,
    predict_mask,
    predict_probability,
    refine_binary_mask_stone,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Semantic rock segmentation: by default saves paired input image + binary mask (white rock, black background). "
        "Use --full_pipeline for overlays, JSON stats, CSV, watershed/instance export."
    )
    parser.add_argument("--weights", type=str, default="checkpoints/best.pth", help="Model checkpoint path.")
    parser.add_argument(
        "--arch",
        type=str,
        default="",
        help="Override architecture (unet / attention_unet). If empty, read from checkpoint or fall back to unet.",
    )
    parser.add_argument("--input_dir", type=str, default="data/test_images", help="Folder with images to infer.")
    parser.add_argument("--output_dir", type=str, default="outputs", help="Output folder.")
    parser.add_argument("--img_size", type=int, default=384, help="Network input width and height (training size).")
    parser.add_argument("--threshold", type=float, default=0.5, help="Binary threshold in [0,1].")
    parser.add_argument("--min_area", type=int, default=120, help="Drop instances smaller than this area in full-image pixels.")
    parser.add_argument(
        "--vis_style",
        type=str,
        default="stone",
        choices=("stone", "overlay"),
        help="stone: green contours + red indices (like stone project). overlay: colored semi-transparent fill per rock.",
    )
    parser.add_argument(
        "--no_morph_refine",
        action="store_true",
        help="Disable OPEN+CLOSE post-process on binary mask (default: on for non-watershed, clearer contours).",
    )
    parser.add_argument("--morph_kernel", type=int, default=3, help="Morphology kernel size (odd, >=3) when refine is on.")
    parser.add_argument("--morph_open_iters", type=int, default=1, help="OPEN iterations (0 skips open).")
    parser.add_argument("--morph_close_iters", type=int, default=2, help="CLOSE iterations (0 skips close).")
    parser.add_argument("--label_scale", type=float, default=0.7, help="Font scale for stone-style index labels.")
    parser.add_argument("--contour_thickness", type=int, default=2, help="Contour line thickness for stone-style output.")
    parser.add_argument("--alpha", type=float, default=0.68, help="Overlay alpha for rock color fill.")
    parser.add_argument("--no_tta", action="store_true", help="Disable test-time horizontal-flip averaging.")
    parser.add_argument("--low_res_mask", action="store_true", help="Keep mask at network resolution instead of upsampling to full image.")
    parser.add_argument("--save_instances", action="store_true", help="Save each rock as an instance mask.")
    parser.add_argument(
        "--watershed_split",
        action="store_true",
        help="Use distance-transform seeds + watershed on the prob map to split touching rocks (post-process only).",
    )
    parser.add_argument("--ws_open_kernel", type=int, default=3, help="Morphology open kernel size (odd, >=3) before watershed.")
    parser.add_argument("--ws_open_iters", type=int, default=1, help="Morphology open iterations (0 disables open).")
    parser.add_argument(
        "--ws_fg_dist_ratio",
        type=float,
        default=0.45,
        help="Sure-foreground seeds: dist_transform > ratio * max(dist). Lower -> more seeds (finer split, may oversegment).",
    )
    parser.add_argument(
        "--ws_bg_dilate",
        type=int,
        default=5,
        help="Dilate iterations on foreground to build sure-background ring for watershed.",
    )
    parser.add_argument(
        "--full_pipeline",
        action="store_true",
        help="Legacy path: instance extraction, overlay/contour vis, per-image JSON, rock_stats.csv, --save_instances, --watershed_split.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(args.weights, map_location=device)
    state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt

    arch = args.arch.strip() if args.arch else ""
    if not arch and isinstance(ckpt, dict):
        arch = str(ckpt.get("arch", "") or "")
    if not arch:
        arch = "unet"

    out_ch = int(ckpt.get("out_channels", 1)) if isinstance(ckpt, dict) else 1
    if out_ch < 1:
        out_ch = 1
    model = build_model(arch, in_channels=3, out_channels=out_ch).to(device)
    try:
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError as e:
        alt = "attention_unet" if arch == "unet" else "unet"
        print(f"Load failed with arch={arch!r} ({e}). Retrying with arch={alt!r}.")
        model = build_model(alt, in_channels=3, out_channels=1).to(device)
        model.load_state_dict(state_dict, strict=True)
    model.eval()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    image_files = sorted([p for p in input_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}])
    if len(image_files) == 0:
        raise ValueError(f"No images found in {input_dir}")

    use_tta = not args.no_tta
    full_res = not args.low_res_mask
    semantic_only = not args.full_pipeline

    stats_rows = []
    for image_path in image_files:
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            print(f"Skip unreadable image: {image_path}")
            continue

        if semantic_only and args.watershed_split:
            print("semantic_only mode: ignoring --watershed_split (pure network binary mask).")

        if not semantic_only and args.watershed_split:
            prob = predict_probability(
                model, image, (args.img_size, args.img_size), device, use_tta=use_tta, full_resolution=full_res
            )
            instances, mask = extract_instances_watershed(
                prob,
                image,
                args.threshold,
                min_area=args.min_area,
                opening_kernel=args.ws_open_kernel,
                opening_iters=args.ws_open_iters,
                sure_fg_dist_ratio=args.ws_fg_dist_ratio,
                sure_bg_dilate_iter=args.ws_bg_dilate,
            )
        else:
            mask = predict_mask(
                model,
                image,
                (args.img_size, args.img_size),
                device,
                threshold=args.threshold,
                use_tta=use_tta,
                full_resolution=full_res,
            )
            if not args.no_morph_refine:
                mask = refine_binary_mask_stone(
                    mask,
                    kernel_size=args.morph_kernel,
                    open_iters=args.morph_open_iters,
                    close_iters=args.morph_close_iters,
                )
            if not semantic_only:
                instances = extract_instances(mask, min_area=args.min_area)

        mask_path = output_dir / f"{image_path.stem}_mask.png"
        cv2.imwrite(str(mask_path), mask)

        if semantic_only:
            paired_path = output_dir / f"{image_path.stem}_input{image_path.suffix.lower()}"
            shutil.copy2(image_path, paired_path)
            print(f"Saved: {paired_path.name}, {mask_path.name} (binary mask 255=rock, 0=background)")
            continue

        if args.vis_style == "stone":
            vis = draw_stone_style_contours(
                image,
                instances,
                min_area=args.min_area,
                label_scale=args.label_scale,
                contour_thickness=args.contour_thickness,
            )
        else:
            vis = draw_overlay_and_contours(image, instances, alpha=args.alpha)
        stats = collect_instance_stats(instances, scale_to_image=(image.shape[1], image.shape[0]) if not full_res else None)

        contour_path = output_dir / f"{image_path.stem}_overlay_contour.png"
        json_path = output_dir / f"{image_path.stem}_stats.json"

        cv2.imwrite(str(contour_path), vis)
        with json_path.open("w", encoding="utf-8") as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)

        if args.save_instances:
            inst_dir = output_dir / f"{image_path.stem}_instances"
            inst_dir.mkdir(parents=True, exist_ok=True)
            for idx, inst in enumerate(instances, start=1):
                inst_full = cv2.resize(inst, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
                cv2.imwrite(str(inst_dir / f"instance_{idx:03d}.png"), inst_full)

        stats_rows.append(
            {
                "image": image_path.name,
                "rock_count": stats["rock_count"],
                "total_area_px": stats["total_area_px"],
                "areas_px": ";".join(str(v) for v in stats["areas_px"]),
            }
        )
        print(
            f"Saved: {mask_path.name}, {contour_path.name}, {json_path.name} "
            f"(rocks={stats['rock_count']}, total_area_px={stats['total_area_px']})"
        )

    if stats_rows:
        csv_path = output_dir / "rock_stats.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["image", "rock_count", "total_area_px", "areas_px"])
            writer.writeheader()
            writer.writerows(stats_rows)
        print(f"Summary CSV saved: {csv_path}")


if __name__ == "__main__":
    main()
