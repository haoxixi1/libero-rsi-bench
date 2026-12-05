# 组员方法与实验结果目录（`methods/`）

每位组员在自己负责的方向子目录下开发与提交，**代码、脚本、独立依赖和评测结果全部放在自己目录里**，彼此隔离、不撞 Git 冲突：

```text
methods/
├── il/       # 模仿学习后续改进（初版 ACT 基线保留在根目录 baselines/ 与 runs/il_act_*）
│   └── runs/
├── rl/       # 强化学习代码、脚本、说明与评测结果
│   └── runs/
├── agentic/  # Agentic Policy 代码、Prompt、工具脚本、说明与评测结果
│   └── runs/
└── rsi/      # RSI 自我改进代码、反思/演化产物、说明与评测结果
    └── runs/
```

---

## 提交步骤（新建自己的分支提交）

```bash
git pull origin main
git checkout -b feat/<你的方向或名字>    # 例如 feat/rl 或 feat/rsi

# 把你的代码、说明和 runs/ 放进对应的 methods/<方向>/ 目录后：
git add methods/<方向>/
git commit -m "Add <你的方法名> baseline and eval results"
git push -u origin feat/<你的方向或名字>
```
推上去后，在 GitHub 网页点 **Compare & pull request** 提 PR 合并到 `main` 即可。

---

## 3 条约定

1. **只改自己目录**：代码、训练/启动脚本、独立 `requirements.txt`、实验说明全部放 `methods/<方向>/`，尽量不改公共的 `harness/` 和 `protocol/`（如发现底座 Bug 请在群里同步）。
2. **评测结果落到自己目录的 `runs/` 下**：建议目录名带上方法前缀，例如：
   ```bash
   MUJOCO_GL=egl python3 harness/evaluate.py \
     --split test_id --env-backend libero \
     --policy-url http://127.0.0.1:8001 \
     --out methods/rl/runs/rl_ppo_id
   ```
   每个结果目录提交 `summary.json` 和 `episodes.jsonl` 即可。
3. **不要提交大文件**：模型权重（`.pt` / `.pth` / `.safetensors`）、数据集、整套视频不要推入 Git（需要展示的视频挑 1–2 条发群里或网盘即可）。

---

## 全组统一汇总出图命令

等大家结果都合入后，用一条命令即可把已有 IL 基线与 `methods/` 下的结果汇总成总对比表和 SVG 图：

```bash
python3 harness/stats_and_report.py --runs runs/il_act_50_id  methods/*/runs/*_id  --out runs/final_report_id
python3 harness/stats_and_report.py --runs runs/il_act_50_ood methods/*/runs/*_ood --out runs/final_report_ood
```
