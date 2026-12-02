#!/usr/bin/env bash
# Run from anywhere in the configured GPU instance.
set -euo pipefail
export CAP_HOME="${CAP_HOME:-/root/autodl-tmp/cap-libero}"
code_dir="$(cd "$(dirname "$0")" && pwd)"
export LIBERO_CONFIG_PATH="$CAP_HOME/config"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONPATH="$code_dir:$CAP_HOME/src/bench${PYTHONPATH:+:$PYTHONPATH}"
task="${1:-object_t0}"
limit="${2:-5}"
if [[ ! "$task" =~ ^(object_t0|spatial_t0|goal_t0|long_t0)$ || ! "$limit" =~ ^([1-9]|1[0-9]|2[0-5])$ ]]; then
  echo 'Usage: bash run_dev.sh [object_t0|spatial_t0|goal_t0|long_t0] [dev episodes, 1–25]' >&2
  exit 2
fi
run=$(mktemp -d "$CAP_HOME/results/cap-v2-1-${task}-T${limit}-XXXXXXXX")
export CAP_REVIEW_DIR="$run/review"
(cd "$code_dir" && sha256sum -c SHA256SUMS)
cp "$code_dir/SHA256SUMS" "$run/policy-sha256.txt"
cd "$CAP_HOME/src/bench"
echo "run_dir=$run"
"$CAP_HOME/env/bin/python" -u harness/evaluate.py --split dev --env-backend libero \
  --perception-mode rgbd_projection --policy-class cap_policy:CapPolicy \
  --save-videos --save-keyframes --tasks "$task" --limit "$limit" --out "$run" 2>&1 | tee "$run/evaluate.log"
"$CAP_HOME/env/bin/python" "$code_dir/review.py" "$run"
