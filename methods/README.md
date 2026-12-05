# 组员方法与实验结果提交说明（`methods/`）

每位组员按 **`methods/<你的名字>/<方法名>/`** 建目录，**该方法的源码、脚本、说明文档和评测结果全部放在一起**，彼此完全隔离、不撞 Git 冲突：

```text
methods/
└── <你的名字>/                     # 建议用英文名或拼音（不要空格），例如 zhangsan / alice
    └── <方法名>/                   # 例如 rl_ppo / agentic_v1 / rsi_cap / il_dp
        ├── README.md               # 简述思路、运行命令与主要成绩
        ├── ...                     # 你的代码、训练/启动脚本、独立 requirements.txt
        └── runs/                   # 该方法的评测结果（保留 summary.json 和 episodes.jsonl）
            ├── <方法名>_dev/
            ├── <方法名>_id/
            └── <方法名>_ood/
```

> 注：初版双目 ACT 模仿学习基线已合入根目录 `baselines/` 与 `runs/il_act_*`，保持原位不动以免破坏已有脚本引用；后续所有人（包括同一人做多个方法）统一放到 `methods/<你的名字>/<方法名>/`。

---

## 提交步骤（新建自己的分支提 PR）

```bash
git pull origin main
git checkout -b feat/<你的名字>-<方法名>      # 例如 feat/zhangsan-rl-ppo

# 把你的代码、说明和 runs/ 放进 methods/<你的名字>/<方法名>/ 后：
git add methods/<你的名字>/
git commit -m "Add <方法名> by <你的名字>"
git push -u origin feat/<你的名字>-<方法名>
```
推上去后，在 GitHub 网页点 **Compare & pull request** 提 PR 合入 `main` 即可。

---

## 3 条轻约定

1. **只动自己目录**：代码、脚本、独立 `requirements.txt` 与实验说明全放在 `methods/<你的名字>/<方法名>/`，尽量不改公共的 `harness/` 和 `protocol/`（发现底座 Bug 请在群里同步）。
2. **评测输出直接指到自己目录下的 `runs/`**：
   ```bash
   MUJOCO_GL=egl python3 harness/evaluate.py \
     --split test_id --env-backend libero \
     --policy-url http://127.0.0.1:8001 \
     --out methods/<你的名字>/<方法名>/runs/<方法名>_id
   ```
   提交 `summary.json` 和 `episodes.jsonl` 即可（子目录名带 `<方法名>_id` / `_ood` 方便汇总出图）。
3. **不要提交大文件**：模型权重（`.pt` / `.pth` / `.safetensors`）、数据集、大量视频不要推入 Git（展示视频挑 1–2 条发群里或网盘即可）。

---

## 全组统一汇总出图命令

```bash
python3 harness/stats_and_report.py --runs runs/il_act_50_id  methods/*/*/runs/*_id  --out runs/final_report_id
python3 harness/stats_and_report.py --runs runs/il_act_50_ood methods/*/*/runs/*_ood --out runs/final_report_ood
```
