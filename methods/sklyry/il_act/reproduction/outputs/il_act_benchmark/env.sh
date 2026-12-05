#!/usr/bin/env bash
TASK_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$TASK_ROOT"
export LIBERO_CONFIG_PATH="$TASK_ROOT/work/libero-config"
export HF_HOME="$TASK_ROOT/work/hf-cache"
export TORCH_HOME="$TASK_ROOT/work/torch-cache"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="$MUJOCO_GL"
export MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export LP_NUM_THREADS=4
export NO_PROXY="127.0.0.1,localhost,${NO_PROXY:-}"
export no_proxy="$NO_PROXY"
export PYTHONUNBUFFERED=1
export TZ=Asia/Shanghai
ACT="$TASK_ROOT/work/venv-act/bin/python"
BENCH="$TASK_ROOT/work/venv-bench/bin/python"
