#!/usr/bin/env bash
set -euo pipefail

usage() {
  echo "Usage: $0 {dev|test_id|test_ood} OUT [--confirm-unseal]" >&2
  exit 2
}

[[ $# -ge 2 && $# -le 3 ]] || usage
args=(--split "$1")
case "$1:${3-}" in
  dev:) ;;
  test_id:--confirm-unseal|test_ood:--confirm-unseal)
    args+=(--confirm-unseal)
    ;;
  *) usage ;;
esac

method_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$method_dir/../../.." && pwd)"
export CAP_HOME="${CAP_HOME:-$repo/third_party/cap-env}"
export LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-$CAP_HOME/config}"
export MUJOCO_GL="${MUJOCO_GL:-egl}" PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONPATH="$method_dir:$repo${PYTHONPATH:+:$PYTHONPATH}"

python="$CAP_HOME/env/bin/python"
if [[ ! -x "$python" || ! -x "$CAP_HOME/vision/bin/python" || ! -d "$CAP_HOME/data/grounding-dino-tiny" ]]; then
  echo "Set up the simulator and Grounding DINO environments using the CaP README." >&2
  exit 1
fi

(cd "$method_dir" && sha256sum -c SHA256SUMS)
(cd "$repo" && sha256sum -c "$method_dir/split-file-sha256.txt")

mkdir -p -- "$(dirname -- "$2")"
mkdir -- "$2"
out="$(cd -- "$2" && pwd)"
export CAP_REVIEW_DIR="$out/review"

cd "$repo"
"$python" -u harness/evaluate.py "${args[@]}" \
  --env-backend libero --perception-mode rgbd_projection --policy-class cap_policy:CapPolicy \
  --save-videos --save-keyframes --out "$out" 2>&1 | tee "$out/evaluate.log"
"$python" "$method_dir/review.py" "$out"
