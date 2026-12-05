#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
ACTION="${1:-check}"
if (( $# )); then shift; fi
case "$ACTION" in
  check)
    "$ACT" -c 'import torch; from lerobot.policies.act.modeling_act import ACTPolicy; print("CUDA/ACT ready:",torch.cuda.get_device_name(0))'
    "$BENCH" -c 'import numpy,mujoco;print("MuJoCo:",mujoco.__version__,"NumPy:",numpy.__version__)'
    ;;
  dev)
    VARIANT="$(printf '%s\0' "$@" | sha256sum | cut -c1-10)"
    "$BENCH" outputs/il_act_benchmark/parallel_eval.py --models outputs/il_act_benchmark/frozen_models.json --split dev --out "outputs/il_act_benchmark/dev_reproduce_$VARIANT" --jobs 4 --videos "$@"
    ;;
  report)
    "$BENCH" work/libero-rsi-bench/harness/stats_and_report.py --runs outputs/il_act_benchmark/runs/act_il_id --out outputs/il_act_benchmark/report_id
    "$BENCH" work/libero-rsi-bench/harness/stats_and_report.py --runs outputs/il_act_benchmark/runs/act_il_ood --out outputs/il_act_benchmark/report_ood
    ;;
  *) echo 'Usage: run.sh {check|dev|report}';exit 2 ;;
esac
