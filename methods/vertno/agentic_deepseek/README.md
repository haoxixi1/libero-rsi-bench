# 固定 Agent（DeepSeek-V4.1-Flash）

模型一次收到四项任务、动作预算和工具手册，输出四份 Python 程序。第一次静态检查发现两段程序使用了执行器不支持的嵌套函数。第二次请求附上原回答与报错，由同一模型修改。两次请求均未附上演示、仿真得分或图片。可直接比较[首次请求](../rsi_deepseek/development/calls/V8.1/seed/input.txt)、[首次回答](../rsi_deepseek/development/calls/V8.1/seed/response.txt)、[静态修正请求](../rsi_deepseek/development/calls/V8.1/seed-static-repair/input.txt)和[实际采用的回答](../rsi_deepseek/development/calls/V8.1/seed-static-repair/response.txt)。

[冻结程序](policies/frozen.json)同时保存任务代码和共享助手。四个同目录的 Python 文件是逐字提取的任务程序。SAM 3.1 给相机图像做分割，深度用于三维定位。Qwen3.8-27B（GGUF）和 PP-OCRv6 提供包装证据，GraspGen 提出抓姿。代码根据工具的真实返回值选择接近、抓取、放置或拉抽屉。正式测试使用 RTX 4090、LIBERO 环境、`macro_target_eef` 控制和 RGB-D 三维投影。

| 测试 | 起点 | 标准成功 | 加时成功 |
|---|---:|---:|---:|
| [常规](runs/agentic_deepseek_id/summary.json) | 100 | 80 | 80 |
| [变化环境](runs/agentic_deepseek_ood/summary.json) | 112 | 86 | 86 |

各目录包含统一格式的 `summary.json` 和 `episodes.jsonl`。[所有正式起点](../rsi_deepseek/evidence/episodes.md)可按任务查看照片、动作和判分。固定策略在最终开发分支的 12 个公开起点和 16 个另外预留的起点分别完成 12 和 12 个。这两组在开发时使用。[开发组原记录](../rsi_deepseek/development/lineage/V8.1/summary.json)

## 复核或复跑

普通电脑可以从仓库根目录运行[两个组内汇总命令](../README.md#运行组内汇总)，也可以准备独立运行目录，核验封存的两份策略和尚需加载的源码。以下示例使用 Bash，并让所有生成物进入指定的新目录。

```bash
runner=methods/vertno/agentic_deepseek/run_frozen.py
work_dir="$(mktemp -d)"
python3 "$runner" prepare --work "$work_dir"
```

完整仿真使用 Linux、GPU 和已安装的 LIBERO-plus。模拟器环境的增补依赖在 [requirements.txt](requirements.txt)。原实验把模拟器、视觉、抓姿分在三个环境；单台 4090 上有两个本机服务。视觉服务监听 18772，由它管理 18773 的 llama-server；带种子的 GraspGen 服务监听 5567。[服务启动方法及资源记录](environment/README.md)

两种方法共用同一次配对评测。准备好模拟器、资源和服务后在同一模拟器环境运行：

```bash
export MUJOCO_GL=egl
python3 "$runner" freeze --work "$work_dir"
python3 "$runner" run --work "$work_dir"
```

`freeze` 核对两份策略和所加载的代码、服务配置；`run` 联机校验服务指纹并执行全部起点。新结果保存在 `$work_dir/agent-rsi-v8-2-final/results/official-format/`，与提交的已有成绩分开。复跑不需要 DeepSeek API 凭证。训练期使用过的模型及二进制可按[运行锁](environment/runtime-lock.json)核对。
