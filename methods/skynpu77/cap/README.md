# Code as Policies（CaP V2.2）

提交人 `skynpu77`。冻结的 Python 策略通过 Grounding DINO 和 RGB-D 投影定位目标，再调用末端位姿与夹爪宏动作完成黑碗放盘、单罐入篮、拉抽屉和双罐入篮。该版本经开发集回放和人工修订，评测时固定代码，逐回合 LLM 调用为零。

## 评测结果

| 切分 | 标准步数 SR@1.0× | 扩展步数 SR@1.5× |
| --- | ---: | ---: |
| [开发集](runs/cap_dev/) | 93/100 | 93/100 |
| [域内 ID](runs/cap_id/) | 95/100 | 95/100 |
| [域外 OOD](runs/cap_ood/) | 94/112 | 94/112 |

`runs/` 中的 `summary.json` 和 `episodes.jsonl` 来自同一冻结版策略。原评测按任务分片，`eval_wall_sec` 为各分片耗时之和。实验设置、版本迭代和失败分析见 [CaP 实验报告](CAP_EXPERIMENT_REPORT.docx)。回放示例包括 [开发回合 dev_025](figures/dev025.png)、[ID 成功 sid_050](figures/sid050.png)和 [OOD 失败 sood_028](figures/sood028.png)。

## 环境

从仓库根目录运行。推荐 Linux、GPU 和 Python 3.10。先按 [评测器文档](../../../README.md) 安装 LIBERO-plus 所需的系统依赖。已有以下目录结构时，可以设置 `CAP_HOME` 指向现有环境并直接运行。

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

"$CAP_HOME/vision/bin/python" -m pip install -r methods/skynpu77/cap/requirements.txt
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

## 复现

每次使用新的输出目录。脚本调用公共评测器，并生成逐回合成绩、双视角视频、关键帧及 `review.html`。`SHA256SUMS` 记录冻结策略文件的哈希，`split-file-sha256.txt` 记录原评测切分哈希。

```bash
method=methods/skynpu77/cap
bash "$method/run.sh" dev "$method/runs/repro_cap_dev"
bash "$method/run.sh" test_id "$method/runs/repro_cap_id" --confirm-unseal
bash "$method/run.sh" test_ood "$method/runs/repro_cap_ood" --confirm-unseal
```
