# Recursive Self-Improvement（RSI）目录

请将 RSI 自我改进代码、迭代反思日志/演化产物与实验说明放在本目录。

- 迭代期请使用 [`harness/dev_env.py`](../../harness/dev_env.py) 在 `dev` 上试错（最多 10 轮、合计 ≤ 2,000 回合），底座模型需与 Agentic 对照组一致。
- 最终评测结果请输出到 `methods/rsi/runs/rsi_<方法名>_{dev,id,ood}/`（提交 `summary.json` 与 `episodes.jsonl`）。
