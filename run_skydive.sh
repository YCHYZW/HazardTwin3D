#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
# Physical device index in nvidia-smi. CUDA renumbers the visible GPU to cuda:0.
gpu=${SKYDIVE_GPU:-1}
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$gpu"
export OMNIGIBSON_GPU_ID="$gpu"
export MUJOCO_EGL_DEVICE_ID="$gpu"
export __EGL_VENDOR_LIBRARY_FILENAMES="$PWD/configs/skydive-nvidia-egl.json"
if [[ -z ${SKYDIVE_FFMPEG:-} ]]; then
  bundled=("$PWD"/.venv-migration/lib/python*/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-*)
  SKYDIVE_FFMPEG=$(command -v ffmpeg || printf '%s' "${bundled[0]}")
fi
[[ -x "$SKYDIVE_FFMPEG" ]] || { echo "Set SKYDIVE_FFMPEG to an ffmpeg executable." >&2; exit 1; }
export SKYDIVE_FFMPEG
# Preserve direct CLI usage for legacy single and five-group queues.
if [[ ${1:-} == --dataset ]]; then
  exec .venv-gui/bin/hazardtwin3d gui \
    --asset-root "${HT_ASSET_ROOT:-$PWD/../../datasets/HazardTwin3D}" \
    --ph-python "$PWD/.venv-phgui/bin/python" \
    --instruction-only --hand-backend omnigibson --preload --start 1 --port 8766 "$@"
fi
suite=seven
if [[ ${1:-} == --apple ]]; then
  suite=apple
  shift
elif [[ ${1:-} == --scsp ]]; then
  suite=scsp
  shift
fi
exec .venv-gui/bin/python skydive_suite.py "$suite" "$@"
