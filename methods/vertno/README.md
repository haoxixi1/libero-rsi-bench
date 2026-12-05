# LIBERO 固定 Agent 与递归自我改进（RSI）

两种方法都用 DeepSeek-V4.1-Flash（high）写机械臂的 Python 任务程序。固定 Agent 执行初稿经过静态修正后的代码。RSI 在开发集上看过失败和成功的过程，写出候选程序，再根据事先登记的筛选条件决定是否采用。两组共用视觉、抓姿和机械臂控制组件，正式测试执行各自冻结的程序。

| 方法 | 常规测试，100 个起点 | 变化环境，112 个起点 | 合计 |
|---|---:|---:|---:|
| [固定 Agent](agentic_deepseek/README.md) | 80/100 | 86/112 | 166/212 |
| [RSI](rsi_deepseek/README.md) | 88/100 | 93/112 | 181/212 |

四项任务各有 53 个起点。黑碗放盘两组都是 49，单罐入篮都是 52，抽屉都是 44；这三项最终采用相同程序，同一起点共享一次实跑。双罐入篮分别为 21 和 36，两份不同程序逐题分别运行。双罐有 16 道从失败变成功，1 道从成功变失败。标准与加时判分在本次测试中一致。

## 查一局的经过

[逐任务索引](rsi_deepseek/evidence/episodes.md)列出全部 212 个起点。每一行可打开现场指令、工具返回值、底层动作和判分。双罐 `sid_076` 的固定策略反复检查包装标签，最终没有抓取。RSI 在第 86、214 步开始两次抓取，第 331 步环境判成功。`sid_083` 的结果恰好相反。两份策略的原始程序、生成时的模型输入输出和实际轨迹可通过[逐局来源表](rsi_deepseek/evidence/comparison/episode-to-policy.csv)对照。表内路径从本目录算起。

## 查模型为什么改、改了有没有用

从 SAM 3.1 版开始的 72 次真实开发调用均保留输入、输出和原始回执。每次调用也关联了留存的开发记录。V6 和 V6.1 各有一次静态修正，原账本有表结构但没有试运行记录。最终分支包含两次固定策略生成及静态修正、六轮 RSI 候选、第三轮的一次静态修正和一次冻结后读回。封存测试中云端 DeepSeek 调用为零。评测结果中的 `llm_calls` 统计本地视觉服务调用，两个口径要分开看。[按版本查看模型交互](rsi_deepseek/development/README.md) · [每轮候选的去留](rsi_deepseek/development/promotion.csv) · [各版本改进和结果](rsi_deepseek/development/history.md)

开发者编写共享工具、工具手册、案例选择和晋级规则。双罐 RSI 第一轮的手册补充了指定包装核验接口的限制，DeepSeek 据此修改了候选选择和抓取逻辑。测试结果是这两份冻结程序的实际差值，实验没有单独估算手册改进和模型改码各自贡献了几局。

## 运行组内汇总

在仓库根目录运行。两个命令各生成一份统计表、配对检验和三张图。

```bash
python3 harness/stats_and_report.py --runs methods/vertno/agentic_deepseek/runs/agentic_deepseek_id methods/vertno/rsi_deepseek/runs/rsi_deepseek_id --out runs/vertno_compare_id
python3 harness/stats_and_report.py --runs methods/vertno/agentic_deepseek/runs/agentic_deepseek_ood methods/vertno/rsi_deepseek/runs/rsi_deepseek_ood --out runs/vertno_compare_ood
```

当时的基准源码是提交 `b452ab36fb758ddd4f8374e563e69dbdafe6c83c`，本实验在方法内部修补了 OOD 抽屉遇到空难度字段时的转换错误。投稿时主分支的任务清单、锁定切分及统计脚本与实验版本一致，当前环境适配器还增加了深度输入清理。复核原分数使用本目录的原始逐局记录，复跑用[封存版本入口](agentic_deepseek/README.md)。全量关键帧、深度文件与本地备份保存在组员交接 ZIP；仓库提供完整的逐局文字记录、模型输入附件和少量对照图片。

所有实验统计使用已有运行，文件整理和复算没有新增仿真回合。
