# 原实验运行环境

核验已提交的成绩、动作日志和模型请求只需 Python 标准库。实时评测使用 Linux、Python 3.10.12、RTX 4090 24 GB、LIBERO-plus 和两个本机推理服务。模拟器客户端、视觉服务和 GraspGen 使用独立的 Python 环境。原运行的包版本、模型及二进制指纹、夹爪配置与服务端口可逐项核对。[运行锁](runtime-lock.json) · [权重文件及哈希](model-files.json) · [模拟器依赖](../requirements.txt) · [抓姿环境版本](grasp-runtime-pinned.txt)

| 组件 | 实验中使用的配置 |
|---|---|
| 仿真 | MuJoCo 2.3.7、robosuite 1.4.1、LIBERO-plus、EGL，模拟器客户端读取 RGB-D、本体状态以及相机参数。 |
| 分割 | 授权模型 SAM 3.1，`sam3.1-still` 路径，`sam3.1_multiplex.pt`。需通过自己的模型仓库授权下载权重。 |
| 包装识别 | Qwen3.8-27B GGUF 的 `UD-Q4_K_XL` 和 `mmproj-F16.gguf`，由视觉服务管理 llama-server。另用 PP-OCRv6 medium det / rec ONNX 识字。 |
| 抓姿 | GraspGen 的 Franka Panda generator、discriminator 和 YAML。服务使用以请求内容生成的固定种子与内容缓存。 |

在已安装上游软件及模型的 Linux 环境中，先运行 [prepare](../README.md#复核或复跑)。以下命令从原实验 release 加载服务。三个终端使用同一个 `work_dir`。将环境变量 `SAM31_PT`、`OCR_DET`、`OCR_REC`、`LLAMA_SERVER`、`QWEN_GGUF` 和 `QWEN_MMPROJ` 指向本机已有文件或目录。以 `work_dir` 的绝对路径设置变量，便于切换终端重用。

```bash
code="$work_dir/agent-rsi-v5/releases/8b9c6b3e7664/layout/tools/agent_rsi_v2"
# 视觉环境
(cd "$code" && python -m providers.vision_server \
  --port 18772 --segmentation sam3.1-still --sam31-checkpoint "$SAM31_PT" \
  --ocr-det "$OCR_DET" --ocr-rec "$OCR_REC" --llama-server "$LLAMA_SERVER" \
  --gguf "$QWEN_GGUF" --mmproj "$QWEN_MMPROJ")
```

抓姿客户端会把服务报告的配置路径与原运行锁中的路径比对，并核验 YAML、两个权重和服务元数据。要复现这份锁，应在 GPU 主机将相同的模型目录挂载到锁中的 `grasp.metadata.gripper_config` 所在路径，再启动服务。`GRASP_CONFIG` 为该 YAML 的绝对路径。抓姿环境需安装原 GraspGen 和依赖；[原 pip freeze](grasp-runtime-pip.freeze) 的本地 wheel 路径用于追溯，安装时采用[版本清单](grasp-runtime-pinned.txt)。

```bash
# 抓姿环境
(cd "$code" && python -m providers.seeded_grasp_server \
  --config "$GRASP_CONFIG" --port 5567 --cache "$work_dir/grasp-pairs.sqlite")
```

第三个终端在模拟器环境执行 `freeze` 和 `run`。安装 LIBERO-plus 和场景资源可参考仓库的 [设置脚本](../../../../scripts/setup_libero_plus.sh)。复现原结果还需安装运行锁中列出的视觉实现、llama-server 及其关联库。锁会核验视觉服务指纹和抓姿服务配置。组内统计和离线模型请求验证可以独立完成。
