# `methods/il_bc` —— IL / Behavior Cloning 基线

> 方法类别：**IL（模仿学习）**
> 实现：带动作分块的 Behavior Cloning（ResNet18 双视角 + MLP）
> 定位：**ACT 的简化版**，作为 IL 的轻量基线与成本下界

---

## 1. 成绩

| split | 题数 | SR@1.0x | SR@1.5x | 平均步数 |
| :--- | ---: | ---: | ---: | ---: |
| `test_id` | 100 | **90.0%** | **90.0%** | 210.7 |
| `test_ood` | 112 | **61.6%** | **63.4%** | 303.3 |

**OOD 掉点 −26.6 pt。**

| 任务 | test_id | test_ood |
| :--- | ---: | ---: |
| `spatial_t0` | 100% | 88.9% |
| `object_t0` | 96% | 67.9% |
| `goal_t0` | 96% | 57.1% |
| `long_t0` | 68% | 39.3% |

**OOD 四轴（各 28 题）**：`language_instruction` 100% / `objects_layout` 60.7% / `robot_init_state` 57.1% / `camera_visual` **35.7%**

> `language_instruction` 为 100% 是因为本方法以 `obs["task_key"]` 为任务条件、**不读语言文本**，属于"绕开语言"而非语言理解，报告中已如实说明。

---

## 2. 方法

```
agentview (256→96/128) ┐
                       ├─ ResNet18（ImageNet 预训练，两视角共享主干）→ 1024
wrist     (256→96/128) ┘                     │
                                             ├─ concat 8 维本体状态
state: [eef_pos(3), eef_axisangle(3), gripper_qpos(2)]  │
                                             ▼
                              MLP: 1032 → 512 → 256 → 70
                                             ▼
                            动作块 10 步 × 7 维 osc_delta_eef
```

与 ACT 的差异：**保留动作分块，去掉 CVAE / Transformer / 时序集成**。

| 组件 | ACT | 本实现 |
| :--- | :--- | :--- |
| 动作分块 | ✅ k=100 | ✅ k=10 |
| 序列建模 | Transformer | MLP |
| 多模态建模（CVAE） | ✅ | ❌ |
| 时序集成 | ✅ | ❌ |
| 训练成本 | 数小时 | **26 分钟（4 任务）** |

---

## 3. 快速开始

### 3.1 环境

```bash
# 评测环境（mujoco 2.3.7 + robosuite 1.4.1 + libero），Python 3.10
bash scripts/setup_libero_plus.sh

# 训练/服务环境（torch >= 2.0 + torchvision）
pip install -r methods/il_bc/requirements.txt
```

> 两套环境**不要合并**（torch 新版与 `mujoco 2.3.7` 冲突），本方法采用 **HTTP 解耦**。

### 3.2 数据

```bash
export HF_ENDPOINT=https://hf-mirror.com
hf download HuggingFaceVLA/libero --repo-type dataset --local-dir ./datasets/libero_lerobot
```

> ⚠️ `task_index` 用**全局索引** 34 / 24 / 19 / 5（仓库 README 的 0/0/0/5 是 suite 内序号），
> 已用 `meta/tasks.parquet` 的任务文本核对。`train.py` 里写死了这张表。

### 3.3 训练（4 个任务，共约 26 分钟 / 单卡 4090）

```bash
python methods/il_bc/train.py --task-key spatial_t0 --steps 10000 --img 96
python methods/il_bc/train.py --task-key object_t0  --steps 20000 --img 128
python methods/il_bc/train.py --task-key goal_t0    --steps 10000 --img 96
python methods/il_bc/train.py --task-key long_t0    --steps 20000 --chunk 6 --grip-weight 3.0
```

### 3.4 起服务（训练环境，需 torch + torchvision）

```bash
python methods/il_bc/server.py \
  --ckpts '{"spatial_t0":"ckpts/spatial_t0.pt","object_t0":"ckpts/object_t0_v2.pt",
            "goal_t0":"ckpts/goal_t0.pt","long_t0":"ckpts/long_t0_v2.pt"}' \
  --port 8002 --repeat 1
# 预期：loaded=[...] repeat=1 / serving at http://127.0.0.1:8002
curl -s http://127.0.0.1:8002/health
```

### 3.5 评测（评测环境）

```bash
MUJOCO_GL=egl python harness/evaluate.py --split test_id  --env-backend libero \
  --policy-url http://127.0.0.1:8002 --demo-count 200 --gpu-hours 2.0 \
  --out methods/<你的名字>/il_bc/runs/il_bc_id

MUJOCO_GL=egl python harness/evaluate.py --split test_ood --env-backend libero \
  --policy-url http://127.0.0.1:8002 --demo-count 200 --gpu-hours 2.0 \
  --out methods/<你的名字>/il_bc/runs/il_bc_ood
```

---

## 4. 最终配置（冻结）

| 任务 | ckpt | 步数 | 分辨率 | chunk | 备注 |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `spatial_t0` | `spatial_t0.pt` | 10000 | 96 | 10 | 基线 |
| `object_t0` | `object_t0_v2.pt` | 20000 | **128** | 10 | 提升放置精度（dev 0.64→0.96） |
| `goal_t0` | `goal_t0.pt` | 10000 | 96 | 10 | 基线 |
| `long_t0` | `long_t0_v2.pt` | 20000 | 96 | **6** | 夹爪 loss ×3（dev 0.52→0.68） |

推理：`control_mode=osc_delta_eef`、`repeat=1`、动作反标准化 + 夹爪 `sign()` + `clip(-1,1)`。

---

## 5. 预算合规

| 项 | 用量 | 上限 | 是否合规 |
| :--- | :--- | :--- | :---: |
| 离线示范 | 162 条（41/45/43/33） | ≤50/任务、≤200 | ✅ |
| 训练步数 | 10000 / 20000 | ≤100 epochs **或** ≤50k steps | ✅ 见下 |
| 在线交互 | 0 | — | ✅ |
| 预训练基座 | ImageNet ResNet18 | 需申报 | ✅ |

> `object_t0` 的 20000 步 ≈ 115 epochs（超过 100），按"**等效 ≤50k gradient steps**"口径申报；
> 其余三任务双口径均未超（`spatial`/`goal` ≈90 epochs，`long_t0` ≈78 epochs）。

---

## 6. 已知局限

1. **无 CVAE** → 对多模态示范学成平均值，`val L1` 偏高（0.38–0.44）；
2. **无数据增强** → `camera_visual` 轴仅 35.7%，是最大短板；
3. **单任务模型** → 4 个独立模型，不能共享表征；
4. **依赖 `task_key` 条件化** → 语言改写轴天然满分，但不代表语言泛化能力。

---

## 7. 对基准仓库的补丁

`patches/harness_patch.diff`：修复 `harness/env_adapter.py` 在 `difficulty_level=null` 时的 `TypeError`
（不改则 `test_ood` 无法运行）。详见 `patches/PATCH_NOTES.md`。

```bash
cd <repo>
patch -p0 < methods/il_bc/patches/harness_patch.diff
```

---

## 8. 目录结构

```
methods/<你的名字>/il_bc/
├── README.md              本文件
├── policy.py              ILPolicy + BCNet（BasePolicy 实现）
├── server.py              HTTP 服务入口
├── train.py               训练脚本（含 --grip-weight）
├── requirements.txt       训练/服务环境依赖
├── configs/
│   └── frozen.md          最终配置（冻结记录）
├── patches/
│   ├── harness_patch.diff 对基准的单行修复
│   └── PATCH_NOTES.md     为什么改、影响面
└── runs/
    ├── il_bc_id/          test_id 100 题（summary.json + episodes.jsonl）
    └── il_bc_ood/         test_ood 112 题（同上）
```

> 本方法是独立实现，不依赖 `baselines/` 下的 IL 工具链；
> **模型权重不入库**（`.pt` 每个 45 MB，按仓库约定不提交），
> 用 `train.py` 重跑 26 分钟即可重建。
