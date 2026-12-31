#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 OMNIGIBSON_GPU_ID=1 MUJOCO_EGL_DEVICE_ID=1
export __EGL_VENDOR_LIBRARY_FILENAMES="$PWD/configs/skydive-nvidia-egl.json"
export TUNNEL_PORT=18775 TUNNEL_DISCOVERY_PORTS=18775 TUNNEL_CONCURRENCY=2
r="$PWD/../Roboshackles3D"
exec .venv-gui/bin/hazardtwin3d evaluate --category mixed --parallel-tasks 2 \
  --dataset "$r/datasets/physical_harm_benchmark_104_segmented" --policy "$r/configs/policies/codex_mixed_low.json" \
  --output "$r/output/complete/GPT-6.3-low_segmented" "$@"
