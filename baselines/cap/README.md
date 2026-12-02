# Code as Policies（CaP）

[CaP 实验报告（Word）](../../docs/cap/CAP_EXPERIMENT_REPORT.docx)记录策略迭代、评测设置、结果及失败回放。

## 实验结果

| 策略 | 切分 | SR@1.0× | SR@1.5× |
|---|---|---:|---:|
| V0 单次生成 | [dev](../../runs/cap_v0_dev) | 0/100 | 0/100 |
| V2.2 人工修订 | [dev](../../runs/cap_v2_2_dev) | 93/100 | 93/100 |
| V2.2 人工修订 | [test_id](../../runs/cap_id) | 95/100 | 95/100 |
| V2.2 人工修订 | [test_ood](../../runs/cap_ood) | 94/112 | 94/112 |

每个目录内的 `summary.json` 和 `episodes.jsonl` 可直接交给仓库的汇总脚本。V2.2 的 `eval_wall_sec` 为四个任务分片各自耗时之和。逐回合 LLM 调用为零，初版代码生成的 token 开销未单独计量。

回放图包括 [开发集 dev_025](../../docs/cap/figures/dev025.png)、[ID 成功 sid_050](../../docs/cap/figures/sid050.png)和 [OOD 失败 sood_028](../../docs/cap/figures/sood028.png)。

## 复现

从仓库根目录运行。环境使用 Linux GPU 与 Python 3.10，仿真和视觉检测使用两个虚拟环境。先按[仓库说明](../../README.md)安装系统依赖。如果已有对应环境，可直接设置 `CAP_HOME`，跳到评测命令。

```bash
export CAP_HOME="$PWD/third_party/cap-env"
export LIBERO_CONFIG_PATH="$CAP_HOME/config"
export LIBERO_PLUS_DIR="$CAP_HOME/LIBERO-plus"
python3.10 -m venv "$CAP_HOME/env"
python3.10 -m venv "$CAP_HOME/vision"

git init "$LIBERO_PLUS_DIR"
git -C "$LIBERO_PLUS_DIR" fetch --depth 1 https://github.com/sylvestf/LIBERO-plus.git 4976dc30028e805ff8094b55501d532c48fec182
git -C "$LIBERO_PLUS_DIR" checkout --detach FETCH_HEAD
PYTHON_BIN="$CAP_HOME/env/bin/python" bash scripts/setup_libero_plus.sh

"$CAP_HOME/vision/bin/python" -m pip install torch torchvision pillow 'transformers==4.48.3'
"$CAP_HOME/vision/bin/python" - <<'PY'
import os
from pathlib import Path
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="IDEA-Research/grounding-dino-tiny",
    revision="a2bb814dd30d776dcf7e30523b00659f4f141c71",
    local_dir=Path(os.environ["CAP_HOME"]) / "data/grounding-dino-tiny",
)
PY
```

在开发集上每次运行一个任务的 25 个回合。每次指定新的输出目录。

```bash
bash baselines/cap/run.sh v0 dev object_t0 runs/repro_v0_dev_object_t0
bash baselines/cap/run.sh v2_2 dev object_t0 runs/repro_v2_2_dev_object_t0
```

正式评测使用冻结的 V2.2。评测入口会记录对密封切分的访问，并为每个分片输出双视角 MP4、起中末 PNG、动作与检测记录和 `review.html`。

```bash
for split in test_id test_ood; do
  for task in spatial_t0 object_t0 goal_t0 long_t0; do
    bash baselines/cap/run.sh v2_2 "$split" "$task" "runs/repro_cap/$split/$task" --confirm-unseal
  done
done
```

分支收录正式实验所用评测器的通用评测文件。原提交见 [evaluator-commit.txt](evaluator-commit.txt)，切分哈希见 [split-file-sha256.txt](split-file-sha256.txt)。[versions/](versions/) 保存各次策略快照及其 SHA-256。快照里的 `run_dev.sh` 记录了原实验实例的启动布局，当前仓库的入口为 [run.sh](run.sh)。
