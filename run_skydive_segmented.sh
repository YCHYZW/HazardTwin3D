#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
exec bash run_skydive.sh --dataset ../Roboshackles3D/datasets/physical_harm_benchmark_104_segmented \
  --output "$PWD/../Roboshackles3D/output/complete/skydive_segmented" "$@"
