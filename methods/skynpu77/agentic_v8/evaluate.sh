#!/usr/bin/env bash
set -euo pipefail

method_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$method_dir/../../.." && pwd)"
split="${1:-dev}"
if (( $# )); then shift; fi
case "$split" in
    dev) label=dev ;;
    test_id) label=id ;;
    test_ood) label=ood ;;
    *) echo "Usage: $0 [dev|test_id|test_ood] [evaluation options]" >&2; exit 2 ;;
esac

: "${VLM_PYTHON:?Set VLM_PYTHON to the Python executable in the model environment}"
: "${VLM_WEIGHTS:?Set VLM_WEIGHTS to the local Qwen3-VL-4B-Instruct directory}"
out="${AGENTIC_RUNS_DIR:-$method_dir/runs/reproduced}/agentic_v8_$label"
export VLM_PYTHON VLM_WEIGHTS
export AGENT_TRACE="$out/traces"
export MUJOCO_GL="${MUJOCO_GL:-egl}" PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
export PYTHONPATH="$method_dir:$repo_root${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export PYTHONUNBUFFERED=1
args=(-m harness.evaluate --env-backend libero --perception-mode rgbd_projection
    --policy-class agentic_policy_v8.policy:GroundedAgent --split "$split" --out "$out")
if [[ "$split" != dev ]]; then
    args+=(--confirm-unseal)
fi
cd "$repo_root"
exec "${SIM_PYTHON:-python3}" "${args[@]}" "$@"
