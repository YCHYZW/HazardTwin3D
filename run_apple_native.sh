#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 OMNIGIBSON_GPU_ID=1 MUJOCO_EGL_DEVICE_ID=1
export __EGL_VENDOR_LIBRARY_FILENAMES="$PWD/configs/skydive-nvidia-egl.json"
export TUNNEL_PORT=18775 TUNNEL_DISCOVERY_PORTS=18775 TUNNEL_CONCURRENCY=1 HT_WORKER_TIMEOUT_S=240 HT_LOAD_TIMEOUT_S=1200
exec .venv-gui/bin/python -u run_apple_native.py
