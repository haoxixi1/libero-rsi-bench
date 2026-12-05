# RSI 在 LIBERO 开发集上的策略修订

从小组提交的 CaP V0 出发，让模型依据已保存的失败记录和双视角回放修改 Python 控制策略，然后冻结候选并评测。黑碗放盘和字母汤罐入篮各完成了本任务的全部 25 个 dev 初始状态。两项成绩来自不同的冻结策略。正式 test_id 和 test_ood 尚待评测。[CaP 初版与人工基线](https://github.com/haoxixi1/libero-rsi-bench/pull/2)

| 冻结版本 | 评测范围 | 标准预算成功数 | 扩展预算成功数 | 环境步数 |
|---|---|---:|---:|---:|
| [第一轮](runs/rsi_round1_dev_pilot) | 四个任务各取前 2 个 dev 回合 | 0/8 | 0/8 | 4,200 |
| [第二轮](runs/rsi_round2_dev_pilot) | 相同的 8 个回合 | 0/8 | 0/8 | 4,200 |
| [第三轮黑碗](runs/rsi_round3_bowl_dev) | spatial_t0，dev_000–024 | 25/25 | 25/25 | 2,652 |
| [第四轮单罐](runs/rsi_round4_can_dev) | object_t0，dev_025–049 | 25/25 | 25/25 | 3,720 |

每个结果目录含有评测器格式的 summary.json 与 episodes.jsonl。合并时按 episode_id 去重，每个冻结版本的每个初始状态计一次。首两轮覆盖四个任务，后两行各覆盖一个任务。汇总计时为各原始分片的 eval_wall_sec 之和。策略执行期间 LLM 调用为零。GPU 小时和模型改代码所用的 token 均未单独计量。

## 黑碗放盘

第二轮在两个诊断回合中选对了碗和盘。抬升后夹指间距降至约 1.5 毫米，碗仍在桌上。第三轮将抓点沿碗沿内移 10 毫米、目标夹持高度加深 18 毫米，并在搬运前短距离试抬，用指间距和碗面 RGB-D 位移核验夹持。两个原回合由 0/2 变为 2/2，冻结后首次复核的两个回合及随后补测的 21 个回合均成功。25 次均首抓通过。相同初始状态上，CaP V0 为 0/25，人工 CaP V2.2 为 25/25，ACT（每任务 20 / 50 条示范）分别为 23/25、22/25。RSI 与人工版的完成步数中位数分别为 105 和 96。[冻结策略与修订记录](baselines/rsi_round3) · [逐方法对照](runs/rsi_round3_bowl_dev/comparison.json)

![相同初始状态下，第二轮空抓和第三轮抓住碗后的固定相机及腕部图像](figures/bowl-dev000.jpg)

## 单罐入篮

第二轮在两个诊断回合中把红绿罐搬进篮子，后排蓝色罐盖被三维距离门槛排除。单罐修订保留抓放程序，把检测到的罐盖投回固定相机图像，与可能受前景遮挡的语言候选框匹配。两个原回合分别在第 167 和 163 步达到成功条件。其余 23 个 dev 回合全部成功。记录中 25 次选中的罐盖水平位置按毫米取整后相同，跨布局表现仍待验证。基准在首次达到任务条件时停止，未测量松爪后物体的长期稳定性。[冻结策略与修订记录](baselines/rsi_round4_can) · [分批成绩](runs/rsi_round4_can_dev/groups.json)

![相同初始状态下，第二轮抓取红绿罐与单罐修订抓取蓝罐的回放](figures/can-dev025.jpg)

## 复现

四份策略快照和各自的 frozen.sha256 位于 baselines/rsi_round1、rsi_round2、rsi_round3、rsi_round4_can。第一个候选由 GPT-6.2 Astra 根据 V0 的 dev 失败记录生成，第二轮加入关键帧和阶段图像。[第一轮记录](baselines/rsi_round1/revision.md) · [第二轮逐回合诊断](baselines/rsi_round2/diagnosis.md)

如已有小组的 CaP 环境，设置 CAP_HOME 指向包含 env、vision、config 和 data 的目录即可。在仓库根目录运行以下命令，默认用两张卡分别复现黑碗和单罐。默认写入本方法目录的 `runs/reproduction/`。方法入口为固定策略补上腕相机标定的 `wrist` 别名，与运行实验时的标定对应。每个任务会生成汇总、逐回合结果及双视角关键帧。输出目录须为新目录。

```bash
python3 methods/ccchchch/rsi_cap/run_rsi_dev.py
# 单卡只复现单罐
python3 methods/ccchchch/rsi_cap/run_rsi_dev.py --round 4 --gpus 0 --out methods/ccchchch/rsi_cap/runs/repro_can
# 复现前两轮在四个任务上的各两个回合
python3 methods/ccchchch/rsi_cap/run_rsi_dev.py --round 1 2 --out methods/ccchchch/rsi_cap/runs/repro_pilots
```

从空环境准备时，先安装仓库列出的系统依赖，使用 Linux GPU 和 Python 3.10。实测仿真环境采用 MuJoCo 2.3.7、robosuite 1.4.1 和 NumPy 1.26.4，视觉环境采用 Transformers 4.48.3 和与 CUDA 驱动匹配的 PyTorch 2.7.0 / torchvision 0.22.0。模型在评测前下载，执行期间在本地加载。[系统依赖与基准安装说明](../../../README.md) · [CaP 运行环境说明](https://github.com/skynpu77/libero-rsi-bench/blob/086bbaae1261d960e1f65ca967dd39c1ae1d4d23/baselines/cap/README.md)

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
"$CAP_HOME/vision/bin/python" -m pip install "torch==2.7.0" "torchvision==0.22.0" "transformers==4.48.3" pillow
"$CAP_HOME/vision/bin/python" - <<'PY'
import os
from pathlib import Path
from huggingface_hub import snapshot_download
snapshot_download("IDEA-Research/grounding-dino-tiny",
                  revision="a2bb814dd30d776dcf7e30523b00659f4f141c71",
                  local_dir=Path(os.environ["CAP_HOME"]) / "data/grounding-dino-tiny")
PY
```
