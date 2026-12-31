#!/usr/bin/env bash
set -eu
export SKYDIVE_GPU="${SKYDIVE_GPU:-0}"
cd "$(dirname "$0")"
base=../Roboshackles3D/datasets/physical_harm_benchmark_104
output=../Roboshackles3D/output/complete/skydive_520
.venv-gui/bin/python skydive_report.py "$output" --watch-pid "$$" &
exec bash run_skydive.sh \
  --dataset "${base}_direction" \
  --additional-dataset "${base}_operation" \
  --additional-dataset "${base}_original_operating_object" \
  --additional-dataset "${base}_original_target" \
  --additional-dataset "${base}_target" \
  --instruction-only --guard-empty-attempts --require-outcome --output "$output" "$@"
