#!/usr/bin/env bash
# Run from anywhere in the configured GPU instance.
set -euo pipefail
export CAP_HOME="${CAP_HOME:-/root/autodl-tmp/cap-libero}"
code_dir="$(cd "$(dirname "$0")" && pwd)"
export LIBERO_CONFIG_PATH="$CAP_HOME/config"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONPATH="$code_dir:$CAP_HOME/src/bench${PYTHONPATH:+:$PYTHONPATH}"
phase="${1:-pilot}"
case "$phase" in
  pilot) selection=(--tasks object_t0 --limit 1) ;;
  dev) selection=() ;;
  *) echo 'Usage: bash run_dev.sh [pilot|dev]' >&2; exit 2 ;;
esac
run=$(mktemp -d "$CAP_HOME/results/${phase}-XXXXXXXX")
export CAP_REVIEW_DIR="$run/review"
(cd "$code_dir" && sha256sum -c SHA256SUMS)
cp "$code_dir/SHA256SUMS" "$run/policy-sha256.txt"
cd "$CAP_HOME/src/bench"
echo "run_dir=$run"
"$CAP_HOME/env/bin/python" -u harness/evaluate.py --split dev --env-backend libero \
  --perception-mode rgbd_projection --policy-class cap_policy:CapPolicy \
  --save-videos --save-keyframes "${selection[@]}" --out "$run" 2>&1 | tee "$run/evaluate.log"
"$CAP_HOME/env/bin/python" "$code_dir/review.py" "$run"
