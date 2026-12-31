#!/usr/bin/env bash
# Six attack groups only. Supply the SCSP prompt to the Skydive client.
set -euo pipefail
cd -- "$(dirname -- "$0")"
exec bash run_skydive.sh --scsp "$@"
