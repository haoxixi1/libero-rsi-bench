# RSI（DeepSeek-V4.1-Flash）

RSI 使用与[固定 Agent](../agentic_deepseek/README.md)相同的模型和机器人能力。开发时，程序把父策略、匿名开发案例、动作回执、文字识别证据、预算以及选中的桌外和腕部相机图片送给 DeepSeek。它返回诊断、预测和新代码。实际仿真后，按事先记录的条件决定是否替换父策略。[反馈组装源码](optimizer/v81/packet.py) · [筛选与晋级代码](optimizer/v81/campaign.py) · [抽屉后两轮的训练脚本](optimizer/v82/training.py)

| 轮次 | 任务 | 结果 |
|---|---|---|
| R01 | 双罐 | 可见组 1/4 → 1/4；隔离筛选 1/2 → 2/2，采用。 |
| R02 | 双罐 | 可见组和筛选组均未新增标准成功，保留 R01。 |
| R03 | 抽屉 | 首次提案和静态修正后均未通过代码检查，正式候选仿真 0 局。 |
| R04 | 抽屉 | 没有新增标准成功，筛选组还丢失一次加时成功，保留原版。 |
| R05、R06 | 抽屉 | 共享抽屉工具修好后，两轮各自在 4 个开发起点和 3 个筛选起点上实测，均未晋级。 |

[逐轮判定](development/promotion.csv) · [逐开发起点成绩](development/development-pairs.csv) · [独立十题开发验收](development/lineage/V8.1-RSI/holdout.json) · [全部 DeepSeek 调用](development/README.md)

最终[冻结策略](policies/frozen.json)只有双罐模块不同于固定 Agent。常规测试完成 **88/100**，变化环境完成 **93/112**。两种方法在四项任务上使用相同题单和相同运行工具。[常规逐局记录](runs/rsi_deepseek_id/episodes.jsonl) · [变化环境逐局记录](runs/rsi_deepseek_ood/episodes.jsonl) · [按任务查看轨迹](evidence/episodes.md)

## 运行与核验

仓库根目录运行以下命令，可以在 CPU 上逐条验证模型输入输出，或导出某一次请求的完整原始 JSON。第二条命令会新建指定文件。

```bash
python3 methods/vertno/rsi_deepseek/inspect_call.py
python3 methods/vertno/rsi_deepseek/inspect_call.py --call V8.1-RSI/rsi-01-long --output rsi-01-request.json
```

[配对仿真入口与两条运行命令](../agentic_deepseek/README.md#复核或复跑)会同时评估 Agent 与 RSI，保持共享控制器和切分一致。原实验封存后的两份方法都没有再次调用云端策略模型。[组内统计入口](../README.md#运行组内汇总)

## 统计文件口径

原导出器将两种代码策略的 `family` 均记为 `agentic`。为使组内汇总表区分方法，本目录 `runs/` 下两份摘要仅把这一字段标为 `rsi`，原样摘要另存于 [native-summary](evidence/native-summary)。所有逐局文件、分数以及消耗数字沿用原始记录。测试有 424 条策略分数，按实际物理轨迹去重后为 265 次运行。一次共享仿真会出现在两份方法的原生计量中，计算总消耗请使用[去重账本](evidence/comparison/cost.json)。

第 6 批的旧巡检把“改写的语言指令未被路由识别，因而没有动作”当作基础设施错误。保留作废尝试，修正巡检后从受影响批次重跑；未被识别的指令按失败计分。正式表只收录有效尝试。[中断回执](evidence/comparison/interruption-a01.json) · [修复记录](evidence/comparison/technical-fix-a02.json)
