# 本地测评工作台

本空间已配置运行环境。在项目根目录选择一种方式启动服务。重复启动会显示已有服务的 PID 和地址。更换端口或 GPU 前请先停止服务。

```bash
bash web/start.sh                # 前台运行，Ctrl+C 停止
bash web/start.sh --background   # 后台运行，可关闭终端
tail -f .runtime/logs/web        # 查看后台日志
bash web/stop.sh                 # 停止服务和当前测评，释放端口
```

停止脚本核对项目路径和进程命令，再请求服务退出。若服务已被强制结束，脚本会根据本项目的测评标记检查残留进程组。重复停止不会报错。只想结束本轮测评并保留网页时，请在页面点击「停止测评」。

访问 [测评工作台](http://127.0.0.1:7860/)。远程工作空间可在端口面板转发 7860。默认监听 `0.0.0.0`，只适用于可信网络。服务没有登录鉴权，能访问的用户可以启动、停止测评和读取画面、日志。只需本机或 SSH 隧道访问时用 `HOST=127.0.0.1 PORT=7860 bash web/start.sh`。

## 跑一个回合

1. 在左侧选 RoboTwin、`click_bell`、规划专家、标准场景、种子 100000，回合数设为 1。点击「开始测评」。
2. 右侧显示初始化阶段、主相机和两路腕部相机。点击「日志」可查看最近 16 KB 输出。首次运行 RoboDojo 需要编译着色器、预热 cuRobo 和加载 USD，可能等待数分钟才出图。
3. 指标按已结束的有效回合计算。结束后选择回合播放或下载 MP4。点击历史记录会恢复对应配置，「导出 JSON」保存当前记录的配置、状态和逐回合结果。
4. 试用训练好的策略时，选择 RoboDojo、`deposit_coin`、ACT 时序聚合、种子 0。一次只运行一个任务，默认使用 GPU 0。停止任务时会终止同一进程组的模型、仿真和编码器，已完成的回合保留。关闭浏览器不会停止任务。

## 独立多任务 SGR-WAM

本机已有五任务联合模型。选择 RoboDojo、ARX X5 和 **SGR-WAM · 多任务**，查看[实际投币回放](http://127.0.0.1:7860/#b557f102316d4225)或[按键回放](http://127.0.0.1:7860/#32ec5d81d5f143ac)。参见[独立测试报告](../../SGR-WAM/docs/experiments/closed_loop.md)和[训练手册](../../SGR-WAM/docs/training.md)。服务根据本地检查点清单和权重摘要启用策略。没有检查点时不会展示随机模型。模型可在所有已登记的 RoboDojo 任务上调用，结果页区分训练任务、整任务留出与新任务。

| 策略标识 | 默认目录，相对于 SGR-WAM | 动作选择 |
| --- | --- | --- |
| `sgr_bc` | `checkpoints/bc` | 动作基线，始终使用第一条候选 |
| `sgr_general_first` | `checkpoints/general` | 联合模型，评分后仍使用第一条 |
| `sgr_general` | `checkpoints/general` | 联合模型，选择后果分数最高的候选 |

每个目录需要 `policy.json` 和 `policy.safetensors`。启动服务前可用 `SGR_BC_CHECKPOINT`、`SGR_WAM_CHECKPOINT` 分别指定自定义目录。若模型代码位于工作空间其他位置，设置 `SGR_ROOT`。由服务端选择路径，接口不接受任意文件路径。内置策略使用本地权重，请不要传 `fetch=true`。

回放下方按规划时刻列出所有候选分数，点击一行可定位对应画面。分数对应训练时选择的事件，可能是原生任务进展，也可能是刚体运动。动作基线只显示规划时刻和候选编号。更换检查点后刷新页面即可重新识别。已发起的任务仍使用启动时载入的权重。

## 早期投币实验的夹取决策

在测评工作台选 RoboDojo、`deposit_coin` 和 ARX X5。下表只适用于早期投币模型。下表中的标识也可用于 `POST /api/jobs`，保持 `fetch` 关闭。

| 场景 | 根据腕部画面决定 | 只记录预测 | 区别 |
| --- | --- | --- | --- |
| 正常 | `sgr` | `sgr_open` | 共享小模型、初始动作和运动控制 |
| 首次下探受限 | `sgr_miss` | `sgr_miss_open` | 仅首次下探受限，夹爪正常闭合。单列干扰实验 |
| 单分数，正常 | `sgr_probe` | `sgr_open` | 仅按搬运分数决定是否重抓，第二次仍低分则停 |
| 单分数，首次下探受限 | `sgr_probe_miss` | `sgr_miss_open` | 同一扰动，不使用重抓分数 |
| FastWAM 自然回合 | `sgr_fastwam` | `sgr_fastwam_open` | 前者可丢弃动作块并交由小模型接管，后者保留全程 FastWAM |
| FastWAM 即时重规划 | `sgr_fastwam_refresh` | `sgr_fastwam_open` | 低分时提前重算一次，原模型全程执行。界面记录丢弃的步数 |

播放回合时点下方的判断记录，录像会定位到那一步。每条记录包括哪只手、搬运分数、实际动作。小模型首次还显示原地重抓分数。分数针对执行选项后第 60 步硬币高出初始位置至少 8 厘米的事件。每个回合最多重抓一次，最终成功看原生判分。服务将判断写入该次运行的 `decisions.json`，可从 `GET /api/jobs/{id}` 的 `decisions` 读取。

[小模型配对回放](http://127.0.0.1:7860/sgr-review/)、[FastWAM 接管回放](http://127.0.0.1:7860/sgr-review/fastwam.html)、[即时重规划回放](http://127.0.0.1:7860/sgr-review/timing/)和[局部证据实验](http://127.0.0.1:7860/sgr-review/cues.html)由 [SGR-WAM 报告脚本](../../SGR-WAM/README.md)生成。回放中的硬币高度是事后测量。模型运行时只读相机和机器人状态。

多卡环境下，`EVAL_GPU=5 bash web/start.sh --background` 会将对应的 CUDA 设备映射到进程内的 0 号，同时把全局 Vulkan 渲染设备配置为 5。如果机器的 Vulkan 枚举顺序和 CUDA 不同，启动时可另设 `VULKAN_GPU`。更换设备前先确认没有正在进行的评测。

默认读取相邻的 `SGR-WAM/checkpoints/coin/`、本项目的 `checkpoints/Adaptive/model.safetensors` 和 [SGR_WAM 适配器](../XPolicyLab/policy/SGR_WAM/README.md)。可用 `SGR_ROOT` 指向模型项目绝对路径。FastWAM 迁移项仅在本机有 FastWAM 和配套基模时出现，全部布局固定使用种子 0 的 step 020000 权重。它另占用大模型显存。新增本地权重后，先确认没有任务在跑，再重启工作台以更新策略列表。

要观察另一轮训练，启动前设置 `SGR_CHECKPOINT` 为新检查点的绝对目录，例如在 `RoboDojo_AL` 执行 `SGR_CHECKPOINT="$(realpath ../SGR-WAM/checkpoints/iteration)" bash web/start.sh --background`。工作台记录每次加载的目录和权重摘要。配对回放始终对应离线报告中冻结的版本。

## 选择和下载策略

1. 在[策略库](http://127.0.0.1:7860/#library)选 RoboDojo 任务和种子，按模型名搜索，或筛选「可测评」「本地已有」「需下载」。目录取自 [RoboDojo 官方权重仓库](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/tree/7289160159f99f9a65d3dc56921b053e14676326/ckpt/RoboDojo) 的固定版本，共 48 个条目。打开详情可查看可用种子、文件大小和原始仓库。没有对应种子时，卡片会明确显示匹配到的种子。
2. 选择「在工作台配置」可修改回合数，或从详情直接测评。工作台优先使用本项目下载的权重，其次复用共享目录。缺少文件时，可确认下载并测评。已有共享权重时，如需独立副本，点「下载项目副本」，再选「仅下载」或「下载并测评」。下载前请核对体积，部分模型单个种子超过 40 GB。
3. 可直接测评 ACT、SmolVLA、X-VLA、FastWAM 和 VPP2。标记「仅权重」的条目支持下载，该工作台尚未集成它们的推理代码和依赖。下载不包含训练状态、脚本或第三方运行环境。RoboTwin 的两种基线独立于该库。
4. 下载页显示已处理字节、文件和校验状态。停止后保留未完成的 `.part`，重新提交同一任务和种子可续传。新下载文件按清单校验 SHA-256 或 Git blob ID 后原子替换。已存在的权重按路径和大小判断可用性。共享数据不写入。运行记录保留所选策略、权重来源、版本、路径、实际传输字节及逐回合结果。
5. 点击画面左上角的相机标签可放大单路画面，点击「全部视角」恢复。完成时用回合菜单切换录像，支持拖动、倍速、全屏和下载。监视器展示当前选中的记录，左侧配置用于下一轮测评。「已完成」表示过程正常结束，任务成败看成功率和回合标记。点击「详情」可查看权重信息及逐回合分数，并直接跳到对应录像。得分按原始分数乘 100 显示。

### HTTP 接口

写操作使用 JSON 并携带 `X-Eval-Console: 1`。该请求头不提供身份认证。一次只处理一个任务，占用时返回 HTTP 409。下例从共享目录已有的策略中选择 ACT，并要求在项目保留副本，然后测评。

```bash
url=http://127.0.0.1:7860
curl -fsS "$url/api/catalog"
curl -fsS "$url/api/policies?task=deposit_coin&seed=0"
curl -fsS "$url/api/jobs" -H 'X-Eval-Console: 1' -H 'Content-Type: application/json' \
  -d '{"benchmark":"RoboDojo","task":"deposit_coin","suite":"arx_x5","policy":"act","episodes":1,"seed":0,"fetch":true}'
```

- `POST /api/downloads` 只需 `task`、`seed`、`policy`，策略取 `/api/policies` 返回的 `id`。ACT 分块与时序聚合共用 `act` 权重。
- `POST /api/jobs` 的 `policy` 取自 `/api/catalog` 的相应任务列表。`fetch` 默认关闭，缺失时仍会下载。开启时优先保留项目副本。
- `GET /api/jobs/{id}` 读取进度和结果。追加 `/logs`、`/live.jpg` 或 `/1.mp4` 获取日志、预览或第一回合视频。使用 `POST /api/jobs/{id}/stop` 停止单个任务。
- 固定清单保存在 `web/weights.json`。要刷新时，在 `web/refresh_weights.py` 中核对版本，运行 `.runtime/web/bin/python -m web.refresh_weights`，复查路径、摘要及适配器后重启。启动服务无需连接 Hugging Face。

## VPP2 官方权重

在[策略库](http://127.0.0.1:7860/#library)搜索 VPP2，选「VPP2」进入工作台，选择任务和回合数。该接口使用 [XPolicyLab 适配器](../XPolicyLab/policy/VPP2/README.md) 与 `joint2b_s100000` 联合权重。`VPP2_preview` 是独立的旧条目，仅支持下载。

- 选择 VPP2 默认使用官方种子 1。工作台允许手动改为 0 或 2，三组种子共用同一套权重。切换种子会改变布局组和推理随机种子。单回合只能验证该布局，复现基准分数需使用对应的完整任务及布局集合。
- 模型使用三路 RGB、机器人状态和指令。单环境、ARX X5、EE16 末端动作、BF16，去噪 10 步，shift 1，每次预测 32 步并执行 24 步，历史间隔 25。运行详情和 `weights.json` 保留版本和推理设置。
- 默认使用 `web/vpp2_runtime.py` 分层加载。视频和文本的 Transformer 块在 CPU 内存中预读，推理时逐层传入 GPU。请为约 50 GiB 权重及仿真留足主机内存。加载和 Isaac Sim 初始化可能需要几分钟。当前 L40S 使用项目内 Python 3.11 和 PyTorch 2.7，未做量化或训练。显存充足时可在启动服务前设置 `VPP2_PLACEMENT=resident` 使用上游常驻模式，该模式未在本机验证。
- 已有权重时直接使用 `checkpoints/VPP2/official/`。缺失时可从策略库触发 ModelScope 直连下载。下载器和 Web 共用 [14 个文件的清单](../scripts/vpp2_eval.tsv)，合计 53.51 GB，包含可复用的编码器。启动前检查文件大小、发布清单摘要和推理配置。需要逐文件校验时执行 `bash scripts/download_vpp2.sh --verify`。

在已有 `web/setup.sh` 环境上首次安装，先结束正在运行的任务，再执行以下命令。安装脚本复用项目里的 PyTorch 和 CUDA 库，并校验固定版本的上游源码。下载 GitHub 源码直连失败时会使用环境中已有的代理。

```bash
bash web/setup_vpp2.sh
bash web/stop.sh
bash web/start.sh --background
```

提交一回合测评，返回的 `id` 可用于查询进度或打开 `http://127.0.0.1:7860/#<id>` 回放。

```bash
curl -fsS http://127.0.0.1:7860/api/jobs \
  -H 'X-Eval-Console: 1' -H 'Content-Type: application/json' \
  -d '{"benchmark":"RoboDojo","task":"deposit_coin","suite":"arx_x5","policy":"vpp2","episodes":1,"seed":1}'
```

## Coupled 双臂视觉反馈实验

RoboDojo 的 `deposit_coin` 任务可选择 Coupled。该策略仍处于探索阶段，本轮留出成功 0/8。[技术说明与复核方法](coupled/README.md) · [三组同场回放和反馈对照](http://127.0.0.1:7860/coupled-review/)

## BlackBox 随机循环网络

在 RoboDojo 的 `deposit_coin` 下选择 BlackBox。这个免训练实验在 8 个留出布局中成功 0 次。[查看网络、参数与诊断方法](blackbox/README.md) · [打开 20 局回放与干预对照](http://127.0.0.1:7860/black-review/)

## DojoNet 端到端神经策略

[DojoNet A](adaptive/README.md) 在 G 的基础上增加投币口复核、腕部修正和一次重抓。工作台选择 RoboDojo、`deposit_coin`、DojoNet A，接口 ID 为 `adaptive`。可在[优化记录](http://127.0.0.1:7860/adaptive-review/)查看同布局逐帧对照。

新版 [DojoNet G](dojonet/GENERAL.md) 增加主动观察和双臂交接，接口 ID 为 `dojonetg`。在 RoboDojo 的 `deposit_coin` 下选择该策略即可运行。[双版同步回放](http://127.0.0.1:7860/coin-review/) 需要本工作区的 `eval_result/DojoNetG/review` 归档。

在「测评工作台」选择 RoboDojo、`deposit_coin`、`DojoNet`，运行本地 ONNX 模型。接口 ID 为 `dojonet`，关闭 `fetch`。所有种子共用一个模型。构造脚本、输入输出、已知局限与验证方式见 [DojoNet 说明](dojonet/README.md)。

## CoinIK 免训练投币策略

在「测评工作台」选择 RoboDojo、`deposit_coin`、`CoinIK`。策略随项目提供，仅该任务可用。它通过 RGB、关节状态和末端位姿计算动作。参见 [参数含义和复测说明](coin/README.md)。接口中的策略 ID 为 `coinik`，无需下载或启用 `fetch`。

## 实验口径

| 基准 | 选项 | 实际执行方式 |
| --- | --- | --- |
| RoboDojo | ACT 时序聚合 | 按任务、种子选择 ARX X5 100 条示范训练的 joint 权重，epoch 6000。每步推理，融合重叠预测 |
| RoboDojo | ACT 分块执行 | 同一权重关闭时序聚合，预测 50 步后按顺序执行 |
| RoboDojo | SmolVLA | 任务和种子对应的 LeRobot 模型，按清单定位 010000 或 100000 检查点，输出 50 步关节动作 |
| RoboDojo | X-VLA | 多任务模型，100000 检查点，末端位姿控制，30 步预测 |
| RoboDojo | VPP2 | 联合视频与 Action2B 权重，100000 步检查点，EE16 末端控制，官方种子 1 |
| RoboDojo | FastWAM | 多任务模型，020000 检查点和配套统计量，24 步关节预测，仅种子 0。关闭占位策略 |
| RoboDojo | 零动作基线 | XPolicyLab 自带的 demo_policy，供检查链路 |
| RoboTwin | 规划专家 | SAPIEN 环境中的原生 play_once，使用场景真值。规划成功且通过原生 check_success 才计成功 |
| RoboTwin | 近邻示范 | 从该任务前 12 条示范的首帧中按主视角选最近一条，根据当前关节状态在后续 4 步内检索动作，调用 take_action，读取原生 eval_success |

- RoboDojo 经本地 WebSocket 对接 XPolicyLab 和仓库的 `src/eval_client/main.py`，单环境、开启相机，沿用原始奖励和布局筛选。种子 0、1、2 选择评测布局组，有分种子检查点的策略也切换权重。当前目录含 42 个基础任务和 12 个随机变体，其中 46 个配置有 ACT。随机变体复用基础任务权重。工作台显示仿真器得分，未调用外部 VLM 评分。
- RoboTwin 提供 50 个任务和标准、随机场景。种子逐回合递增，直接运行指定种子，不预筛专家可解性。近邻策略要求本空间 FastWAM 的数据排列，每个任务按名称排序占连续 550 条。得分为成功 100 或失败 0。两种基线用于本地实验，不应当作训练模型的官方排行榜分数。
- 任务列表按配置和本地文件自动生成，目录覆盖范围不代表所有组合都经过实测。历史表列出最近 100 条，文件长期保留在项目目录。

## 环境和文件

| 路径 | 内容 |
| --- | --- |
| `.runtime/web` | Python 3.11、FastAPI、Uvicorn |
| `.runtime/dojo` | Python 3.11、Isaac Sim 5.1.0、Isaac Lab、cuRobo、PyTorch 2.7.0 |
| `.runtime/twin` 和 `.runtime/RoboTwin` | RoboTwin 运行入口和 XPolicyLab 策略，复用相邻项目的 SAPIEN、PyTorch、仿真代码及资产 |
| `.runtime/vla` 和 `.runtime/xvla` | 复用现有 CUDA 和 PyTorch，隔离 LeRobot 与模型依赖 |
| `checkpoints/downloads/<版本>/<策略>/` | 按需下载的任务文件和种子权重 |
| `checkpoints/shared/` | 公用处理器、分词器和 Wan 基础模型的链接 |
| `.runtime/{cache,home,tmp,logs,kit107}` | 下载和编译缓存、临时目录、服务日志、局部 Vulkan 兼容层 |
| `Assets/` | 链接到 RoboDojo 资产，机器人目录在本项目生成 curobo.yml |
| `data/{RoboDojo,RoboTwin}` | 两个数据集的软链接 |
| `checkpoints/RoboDojo` 和 `checkpoints/torch` | 共享权重链接、项目内的 ResNet18 缓存 |
| `eval_result/web/<id>/` | 配置、状态、进度、日志、预览、按回合编号的 JSON 和 MP4 |
| `eval_result/RoboDojo/<任务>/<策略>/arx_x5/<种子>_web/<id>/` | 仿真器原生结果、各路相机视频 |

如需在同一工作空间重建环境，先确保有 uv、g++、Vulkan 开发头文件、CUDA 和 NVIDIA 图形驱动，且能访问 PyPI 和 NVIDIA 软件源。启动脚本沿用仓库 Docker 的 Isaac Sim 许可设置。先确认接受其许可条款。

```bash
export DOJO_DATA=/inspire/dataset/robodojo/v1
export TWIN_DATA=/inspire/dataset/fastwam-robotwin-libero/version-20260810/robotwin2.0/robotwin2.0
export TWIN_RUNTIME="$PWD/../NomosWAM/.runtime"
export WAN_ROOT="$PWD/../../pure_checkpoints/Wan-AI/Wan2.2-TI2V-5B"
bash web/setup.sh
source web/env.sh
"$R/web/bin/python" -m unittest web.test_server web.test_download
```

`WAN_ROOT` 用于 FastWAM，需要 T5、VAE 和 UMT5 分词器。缺失时会从可测评列表隐藏 FastWAM。

`TWIN_RUNTIME` 下需保留 `sim/RoboTwin` 和 `envs/rt311`。该路径提供仿真代码、资产和二进制依赖，FastWAM 数据目录只提供示范。安装脚本只在项目内写入，不修改被复用的环境。迁移时需一并处理这些链接。大文件下载较慢时，可设置 `KIT_WHEELS` 指向已下载的 Isaac Sim 5.1.0 的 kit 和 kit-sdk 两个 extscache wheel 所在目录。

本机 595.71.05 驱动的 Vulkan 查询返回无上限值，Kit 107 初始化场景会崩溃。构建脚本生成的层仅在 RoboDojo 客户端生效，将此值收窄为 32 位上限，不修改系统驱动或仿真器二进制。更换环境后可用 `DISABLE_KIT_LAYER=1 bash web/start.sh` 关闭。仿真环境依照仓库安装方案保留 Starlette 0.45.3，和 Isaac Lab 元数据固定的 0.49.1 有版本冲突，`uv pip check` 会提示。网页服务使用独立环境。
