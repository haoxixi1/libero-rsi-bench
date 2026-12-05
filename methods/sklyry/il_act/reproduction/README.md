# LIBERO 四任务模仿学习：ACT

使用 LeRobot ACT 学习四个机器人操作任务。输入为双相机 RGB 图像和机械臂状态；四个任务分别训练独立模型，通过公开 `task_key` 选择模型。

**165 条专家演示 · 4 个模型 · 24,000 次梯度更新 · 0.2712 GPU 小时训练计时。**

| 划分 | 回合数 | 标准时限成功率 | 放宽时限成功率 |
|---|---:|---:|---:|
| Dev | 100 | 89.0% | 90.0% |
| ID | 100 | 88.0% | 91.0% |
| OOD | 112 | 64.3% | 66.1% |

Dev 用于模型开发与选择；ID/OOD 是模型冻结后的正式结果。模型没有语言输入，语言扰动组结果不能作为语言理解能力的证据。

- [完整中文实验报告](REPORT.md)：任务、数据、模型、训练、评测、结果及局限。
- [复现说明](docs/REPRODUCE.md)：环境、数据、训练及模型恢复。
- [方法和详细超参数](outputs/il_act_benchmark/METHOD_NOTE.md)。
- [逐项成绩与 OOD 分组](outputs/il_act_benchmark/RESULTS.md)。
展示视频与全量逐回合视频保留在本机备份，不随组内 Git 提交。

## 方法流程

双相机 RGB + 机械臂状态 → ResNet18 + ACT → 预测 32 步动作 → 执行前 8 步 → 重新观测。

训练采用专家动作监督的行为克隆。视觉主干为通用 ImageNet 预训练 ResNet18，其余策略参数通过四任务演示学习。

## 文件布局

```text
README.md                       项目简介
REPORT.md                       完整中文实验报告
docs/REPRODUCE.md                复现与上传说明
scripts/verify_results.py        无 GPU 的原始结果核验
scripts/download_data.py         按固定清单下载专家演示
results/metrics.csv              可用于组内对比的总体成绩
outputs/il_act_benchmark/
  prepare_data.py                数据预处理
  train_act.py                   ACT 离线训练
  serve_act.py                   HTTP 策略接口
  parallel_eval.py               四任务评测与结果合并
  datasets_selection/            数据版本与演示回合清单
  checkpoints/                   模型配置及训练进度（不含权重）
  training_logs/                 原始训练记录
  provenance/                    版本、补丁、校验与开发记录
  （结果在 ../runs/il_act_dev/）                100 回合 Dev 结果
  （结果在 ../runs/il_act_id/）                 100 回合正式 ID 结果
  （结果在 ../runs/il_act_ood/）                112 回合正式 OOD 结果
  （视频未放入本提交）
```

## 查看和核验

在仓库根目录运行以下命令，只需要 Python 3 标准库，不需要显卡、模型或仿真环境：

```bash
python ../verify_results.py
```

组内汇总使用 `runs/act_il_id` 和 `runs/act_il_ood` 的 `summary.json` / `episodes.jsonl`。本仓库包括全部已计分回合的元数据及代表性视频，完整逐回合视频保留在原始本机备份中。

此目录是独立的 GitHub 发布快照，只包含 IL + ACT。权重、原始数据、虚拟环境和缓存保留本机，下载与恢复方式见复现文档。训练/服务原脚本保持原始字节，以便校验冻结哈希；日志中的原机器绝对路径是历史记录，不代表新机器目录。

## 来源

- 基准：[haoxixi1/libero-rsi-bench](https://github.com/haoxixi1/libero-rsi-bench)，提交 `b452ab36fb758ddd4f8374e563e69dbdafe6c83c`。
- 仿真：[LIBERO-plus](https://github.com/sylvestf/LIBERO-plus)，提交 `4976dc30028e805ff8094b55501d532c48fec182`。
- ACT 实现：[LeRobot v0.3.3](https://github.com/huggingface/lerobot/tree/v0.3.3)。
- 数据：`HuggingFaceVLA/libero` 固定 v2.1 提交，详见数据清单。

第三方组件与数据适用各自的许可证和使用条件。本发布包不重新分发这些库、数据集或预训练权重，也不替上游材料另行指定许可证。
