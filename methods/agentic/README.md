# Agentic Policy 目录

请将 Agentic 策略代码、Prompt、视觉/规划工具脚本与实验说明放在本目录。

- 接口接入请参考 [`docs/INTEGRATION_GUIDE.md`](../../docs/INTEGRATION_GUIDE.md)（支持常规 `BasePolicy` 与 Code-as-Policies `ImperativePolicyBase`）。
- 最终评测结果请输出到 `methods/agentic/runs/agentic_<方法名>_{dev,id,ood}/`（提交 `summary.json` 与 `episodes.jsonl`）。
