# Agentic Policy v8

Qwen3-VL-4B-Instruct 根据前视图像和任务指令选择抓取、投放或拉开抽屉等技能。执行器用 RGB-D 定位把手、罐盖和碗沿，并结合夹爪反馈生成 `macro_target_eef` 航点。模型权重全程固定。评测使用 LIBERO-plus、MuJoCo 2.3.7、robosuite 1.4.1 和 RTX 4080 SUPER。

| 划分 | 标准预算 | 延长预算 |
|---|---:|---:|
| 开发集 | 97/100 | 97/100 |
| 正式 ID | 89/100 | 90/100 |
| 正式 OOD | 105/112 | 106/112 |
| 正式合计 | 194/212 | 196/212 |

各版改动和逐任务结果见[实验报告](REPORT.md)。原始评测记录在 [runs](runs) 下，每个划分包含 `summary.json` 和 `episodes.jsonl`。

## 复现

从仓库根目录执行。按仓库环境说明安装 Python 3.10、LIBERO-plus 与模拟资源，并保留安装脚本生成的 LIBERO 配置。模型进程使用单独的 Python 环境，需安装与驱动匹配的 CUDA 版 PyTorch，并将 Qwen3-VL-4B-Instruct 权重下载到本地。下例的环境和权重目录请改成自己的绝对路径。

```bash
method=methods/skynpu77/agentic_v8
export SIM_PYTHON=/path/to/sim-env/bin/python
export VLM_PYTHON=/path/to/vl-env/bin/python
export VLM_WEIGHTS=/path/to/Qwen3-VL-4B-Instruct
# 使用自定义 LIBERO 配置目录时设置 LIBERO_CONFIG_PATH。
"$SIM_PYTHON" -m pip install -r "$method/requirements.txt"
"$VLM_PYTHON" -m pip install -r "$method/requirements-vlm.txt"

bash "$method/evaluate.sh" dev --limit 4
bash "$method/evaluate.sh" dev
bash "$method/evaluate.sh" test_id
bash "$method/evaluate.sh" test_ood
```

新生成的结果默认位于 `runs/reproduced/agentic_v8_<划分>/`。可用 `AGENTIC_RUNS_DIR` 指定输出根目录。模型决策日志保存在各运行目录的 `traces/` 下。
