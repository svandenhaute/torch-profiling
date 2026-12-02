#!/bin/bash
# Nsight Compute: per-kernel hardware counters for one FFN call.
#   ./ncu.sh prefill                 -> reports/prefill.ncu-rep  (all sections, incl. roofline)
#   ./ncu.sh decode --compile        -> extra args after the case go to profile_ffn.py
#   SET=basic ./ncu.sh prefill       -> faster, fewer counters
#   CLOCKS=none ./ncu.sh prefill     -> keep boost clocks (ncu locks to base clock by default)
set -euo pipefail
cd "$(dirname "$0")"
NCU=${NCU:-$HOME/opt/ncu/opt/nvidia/nsight-compute/2025.4.1/ncu}
CASE=$1; shift
mkdir -p reports
"$NCU" --profile-from-start off --nvtx --set "${SET:-full}" --clock-control "${CLOCKS:-base}" \
    -o "reports/$CASE" --force-overwrite \
    python profile_ffn.py ncu-target --case "$CASE" "$@"
