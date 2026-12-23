#!/usr/bin/env bash
# 一键演示：对示例图做实例分割 + 语义过滤
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

CKPT="$ROOT/out_mask2former_q180_v2/checkpoint-4930"
IMAGE="${1:-pictures/demo_2424.png}"
OUT="$ROOT/predict_vis"

echo "==> 实例分割预测: $IMAGE"
python rock_predict_main.py predict \
  --image "$IMAGE" \
  --checkpoint "$CKPT" \
  --vis_min_area_ratio 0.002

echo ""
echo "==> 语义过滤（CNN 自动识别岩石区域）"
python filter_instances_by_semantic.py \
  --image "$IMAGE" \
  --checkpoint "$CKPT" \
  --vis_min_area_ratio 0.002 \
  --out_dir "$OUT/instance_semantic_filtered"

echo ""
echo "完成。结果目录: $OUT"
ls -la "$OUT"/*.{png,json} 2>/dev/null || true
ls -la "$OUT/instance_semantic_filtered"/*.{png,json} 2>/dev/null || true
