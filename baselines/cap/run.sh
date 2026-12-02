#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 4 || $# -gt 5 ]]; then
  echo "Usage: bash baselines/cap/run.sh VERSION SPLIT TASK OUT [--confirm-unseal]" >&2
  exit 2
fi

version="$1"
split="$2"
task="$3"
out="$4"
evaluate_args=(--split "$split" --tasks "$task")
case "$split:${5-}" in
  dev:) ;;
  test_id:--confirm-unseal|test_ood:--confirm-unseal)
    if [[ "$version" != v2_2 ]]; then
      echo "Use the frozen v2_2 strategy for formal evaluation." >&2
      exit 2
    fi
    evaluate_args+=(--confirm-unseal)
    ;;
  *)
    echo "Use dev, or select test_id/test_ood with --confirm-unseal." >&2
    exit 2
    ;;
esac
case "$version" in
  v0|v1|v1_1|v2|v2_1|v2_2) ;;
  *) echo "Unknown CaP version: $version" >&2; exit 2 ;;
esac
case "$task" in
  spatial_t0|object_t0|goal_t0|long_t0) ;;
  *) echo "Unknown task: $task" >&2; exit 2 ;;
esac

: "${CAP_HOME:?Set CAP_HOME to the absolute CaP environment directory.}"
export CAP_HOME
export LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-$CAP_HOME/config}"
export MUJOCO_GL="${MUJOCO_GL:-egl}" PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 MKL_NUM_THREADS=2

cap_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$cap_dir/../.." && pwd)"
policy_dir="$cap_dir/versions/$version"
python="$CAP_HOME/env/bin/python"
export PYTHONPATH="$policy_dir:$repo${PYTHONPATH:+:$PYTHONPATH}"
(cd "$policy_dir" && sha256sum -c SHA256SUMS)
(cd "$repo" && sha256sum -c "$cap_dir/split-file-sha256.txt")
mkdir -p -- "$(dirname "$out")"
mkdir -- "$out"
out="$(cd "$out" && pwd)"
cp "$policy_dir/SHA256SUMS" "$out/policy-sha256.txt"
export CAP_REVIEW_DIR="$out/review"

cd "$repo"
"$python" -u harness/evaluate.py "${evaluate_args[@]}" \
  --env-backend libero --perception-mode rgbd_projection --policy-class cap_policy:CapPolicy \
  --save-videos --save-keyframes --out "$out" 2>&1 | tee "$out/evaluate.log"
"$python" "$policy_dir/review.py" "$out"
