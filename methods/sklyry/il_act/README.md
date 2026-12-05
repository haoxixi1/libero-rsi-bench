# sklyry · IL + ACT 四任务实验

本目录按组内 `methods/<名字>/<方法>/` 规则提交。方法为专家演示监督的 ACT 模仿学习，四任务各用一个模型，公开 task_key 负责路由。使用 165 条演示、24,000 次梯度更新，训练计时 0.2712 GPU 小时。

| 划分 | 回合数 | 标准成功率 | 放宽成功率 |
|---|---:|---:|---:|
| Dev | 100 | 89.0% | 90.0% |
| ID | 100 | 88.0% | 91.0% |
| OOD | 112 | 64.3% | 66.1% |

## 报告与源码

- [中文实验报告](REPORT.md)：完整任务、数据、训练、评测与结果分析。
- [精确方法配置](reproduction/outputs/il_act_benchmark/METHOD_NOTE.md)。
- [详细分任务和 OOD 成绩](reproduction/outputs/il_act_benchmark/RESULTS.md)。
- [环境、数据与复现步骤](reproduction/docs/REPRODUCE.md)。按其中命令复现前先 `cd methods/sklyry/il_act/reproduction`，使原始路径敏感脚本能正确找到相对目录。

源码在 reproduction/outputs/il_act_benchmark，训练日志、数据选择、配置和冻结来源记录一并保存。原源码保持字节一致，不改公共 harness 或 protocol。模型权重、数据集、环境和视频不随 Git 提交，原始本机备份另存。历史文档中涉及随完整交付包提供的视频或模型，均指原本机完整包，本次组内提交仅含源代码、计分元数据和说明。

## 运行结果核验（无需 GPU）

在仓库根目录：

```bash
python methods/sklyry/il_act/verify_results.py
```

## 组长汇总入口

`runs/il_act_id/` 和 `runs/il_act_ood/` 直接提供 summary.json 与 episodes.jsonl，符合 methods/*/*/runs/*_id、*_ood 通配规则。每个已计分回合只保留一条有效记录。

```bash
python3 harness/stats_and_report.py --runs methods/sklyry/il_act/runs/il_act_id --out /tmp/sklyry_il_act_report_id
```

Dev 仅用于开发和模型选择；正式 ID/OOD 在模型冻结后运行。模型没有语言输入，不能将语言扰动组成绩解释成语言理解能力。本实验只有一个训练随机种子。

上游组件、版本与原始补丁记录见 reproduction/outputs/il_act_benchmark/provenance；第三方材料适用原许可证与使用条件。
