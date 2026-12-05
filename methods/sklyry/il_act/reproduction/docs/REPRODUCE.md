# 复现与上传说明

## 先看结果（不需要 GPU）

仓库已包含最终计分结果。运行 `python ../verify_results.py` 核验 312 个 dev/ID/OOD 回合、计数、锁定切分和发布文件完整性。报告数字可直接与 runs 中 summary.json、episodes.jsonl 对照。

## 环境与目录

原实验使用 Python 3.10、PyTorch 2.11.0+cu128、torchvision 0.26.0、LeRobot 0.3.3，仿真使用 NumPy 1.26.4、MuJoCo 2.3.7、robosuite 1.4.1。ACT 和仿真分为 work/venv-act、work/venv-bench 两个环境，通过 localhost HTTP 通信。安装快照见 provenance/requirements-*-installed.txt；它们是历史环境清单，含机器本地条目，不能当作跨机器一键安装锁文件。LeRobot 旧版本的依赖上限与此 PyTorch 版本不同，换机器需验证 ACT 训练、保存、加载和推理。

原脚本依据项目根目录解析路径，保留 outputs/il_act_benchmark 目录布局。先在仓库根目录获取固定版本的外部基准：

```bash
git clone https://github.com/haoxixi1/libero-rsi-bench work/libero-rsi-bench
git -C work/libero-rsi-bench checkout b452ab36fb758ddd4f8374e563e69dbdafe6c83c
git -C work/libero-rsi-bench apply ../../outputs/il_act_benchmark/provenance/benchmark-local.patch
```

补丁只补充 h5py 和处理 null difficulty_level，不改变成功条件。按外部基准 scripts/setup_libero_plus.sh 配置仿真、资源与 LIBERO_CONFIG_PATH；LIBERO-plus 固定为 4976dc30028e805ff8094b55501d532c48fec182。原资源目录前缀问题及处理见 REPOSITORY_NOTES.md。

## 准备数据与离线训练

在具备 huggingface_hub 的 ACT 环境中按本仓库固定清单下载数据。该命令会下载数据，不会启动训练：

```bash
work/venv-act/bin/python scripts/download_data.py --task spatial_t0
work/venv-act/bin/python outputs/il_act_benchmark/prepare_data.py --root work/datasets/spatial_t0
work/venv-act/bin/python outputs/il_act_benchmark/train_act.py --data work/datasets/spatial_t0/soup_128.npz --out outputs/il_act_benchmark/retrained_spatial_t0 --steps 3000
```

四个 task 参数为 spatial_t0、object_t0、goal_t0、long_t0。原模型最终步数分别为 3000/9000/3000/9000。复现原两阶段过程时，汤罐和双物体先训练 3000，再通过 --resume 指定 step_003000 目录续训 6000。重新训练产物属于新实验，应单独保存，不覆盖原冻结索引或成绩。

## 恢复原模型并验证策略

本仓库 checkpoints 每任务只有 config.json 与 training_progress.json。若需要原模型推理，将本机原备份的 model.safetensors 恢复到相同任务目录，再按 frozen_models.json 校验 SHA-256。权重没有公开下载地址；没有权重也可以核验和汇总现有成绩。

在 Linux/WSL 的仓库根目录、两环境准备好后：

```bash
bash outputs/il_act_benchmark/run.sh check
bash outputs/il_act_benchmark/run.sh dev --limit 4
bash outputs/il_act_benchmark/run.sh report
```

dev --limit 4 表示每任务 4 回合。完整数据与仿真资源需另行准备；本源码包不是已安装环境。原正式 ID/OOD 结果已保存，调试用 dev，不利用正式测试反复挑模型。

## 上传 GitHub

上传本目录内容，使 README.md 位于仓库首页。ZIP 是便于传输的压缩备份，应先解压，不把整个 ZIP 当成源码上传。文件较多时推荐本地 Git 提交；也可按目录上传。目录不包含 .git，尚未替你提交或推送。

建议仓库名 libero-il-act。此包包括全部计分元数据和少量视频；原权重与全量视频若日后需要公开，可另做 Release，并补充下载链接及许可证信息。无需上传 work、虚拟环境、数据缓存或原始训练分片。
