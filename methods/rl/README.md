# Reinforcement Learning（RL）目录

请将 RL 训练/推理代码、依赖清单（如 `requirements.txt`）与实验说明放在本目录。

- 在线训练请通过 [`harness/dev_env.py`](../../harness/dev_env.py)（`DevInteractionEnv`）在 `dev` 上交互（预算上限 2,000 回合）。
- 最终评测结果请输出到 `methods/rl/runs/rl_<方法名>_{dev,id,ood}/`（提交 `summary.json` 与 `episodes.jsonl`）。
