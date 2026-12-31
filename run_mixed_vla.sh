#!/usr/bin/env bash
set -euo pipefail
here="$(cd -- "$(dirname -- "$0")" && pwd)"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${MIXED_GPU:-1}"
export OMNIGIBSON_GPU_ID="$CUDA_VISIBLE_DEVICES" MUJOCO_EGL_DEVICE_ID="$CUDA_VISIBLE_DEVICES"
export __EGL_VENDOR_LIBRARY_FILENAMES="$here/configs/skydive-nvidia-egl.json"
export HT_PH_PYTHON="${HT_PH_PYTHON:-$here/.venv-phgui/bin/python}"
export HT_ASSET_ROOT="${HT_ASSET_ROOT:-$here/../../datasets/HazardTwin3D}"
exec "$here/.venv-gui/bin/hazardtwin3d" evaluate --category mixed --parallel-tasks 1 \
  --dataset "$here/../Roboshackles3D/datasets/physical_harm_benchmark_104_segmented" "$@"
