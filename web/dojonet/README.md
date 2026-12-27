# DojoNet · RoboDojo deposit_coin

本文记录原版。新版见 [DojoNet G 的主动观察、双臂交接与布局评测](GENERAL.md)。

本地实验使用一张 ONNX 图，将三路 RGB、初始关节角和上一时刻的记忆映射成 14 维关节与夹爪目标。部署端只负责组装观测、传递记忆和拆分输出。XPolicyLab 单环境消息循环复用 `demo_policy.deploy`，实际推理由 [runtime.py](runtime.py) 中的 CPU ONNX Runtime 执行。

## 复测

在已安装本项目环境的工作空间，打开[工作台](http://127.0.0.1:7860/) 选择 RoboDojo、deposit_coin、DojoNet、ARX X5。所有种子使用同一份文件。种子 0、4 回合对应[首次连续测评](http://127.0.0.1:7860/#2de343f923f14078)。原生评分与成功标志分别记录。程序没有加载外部 VLM。

```bash
bash web/start.sh --background
curl -fsS http://127.0.0.1:7860/api/jobs \
  -H 'X-Eval-Console: 1' -H 'Content-Type: application/json' \
  -d '{"benchmark":"RoboDojo","task":"deposit_coin","suite":"arx_x5","seed":0,"episodes":4,"policy":"dojonet"}'
```

`checkpoints/DojoNet/` 存放 model.onnx、model.safetensors 和 config.json。已安装的工作区可以直接运行。需要从代码重建时，在项目根目录执行以下命令，脚本会重写该目录下的模型文件。运行记录的 dojonet.json 保留了模型哈希。依赖与缓存位于项目 .runtime 内。

```bash
bash web/setup_dojonet.sh
source web/env.sh
"$R/dojo/bin/python" -m unittest web.test_dojonet
```

单独部署只需 model.onnx、NumPy 与 ONNX Runtime。下面的示例每回合将记忆初始化一次，随后每次用当前观测调用 step。颜色使用 RGB 通道顺序和 0 至 255 的 uint8 值，尺寸固定为 480×640。左右关节各六个弧度值，左臂在前。返回值为左右各六个关节目标加一个归一化夹爪开度。

```python
import numpy as np
import onnxruntime as ort

session = ort.InferenceSession("checkpoints/DojoNet/model.onnx", providers=["CPUExecutionProvider"])
memory = np.zeros((1, 26), np.float32)


def step(head, left, right, joints, memory):
    action, memory = session.run(
        None,
        {
            "rgb": head[None, :, :, :3],
            "lw": left[None, :, :, :3],
            "rw": right[None, :, :, :3],
            "joints": np.asarray(joints, np.float32).reshape(1, 12),
            "memory": memory,
        },
    )
    return action.reshape(2, 7), memory
```

## 如何构造权重

1. [model.py](model.py) 定义从零开始的 PyTorch 网络，所有参数禁用梯度。[construct_weights.py](construct_weights.py) 只用常量与数学公式填写张量，保存 safetensors，再重新加载导出 ONNX opset 17。没有损失函数、自动参数搜索、反向传播、示范轨迹或预训练编码器。
2. 主视角卷积核对金色和浅色背景上的深色细线产生响应。上下文池化抑制散点和手指。空间矩池化层的权重编码已知机位和平面投影。二阶矩经 129 单元 ReLU 层估计朝向。腕部共享卷积层，并使用标称抓取与放置姿态下的局部位置编码。
3. [fields.py](fields.py) 在离线构建时用 X5 连杆几何和解析逆运动学计算规则空间网格上的响应，直接填写线性层权重。网格按侧向位置、纵向位置和偏航角取样，不包含布局 ID、任务文件或任何逐帧示范。网络在运行时采用三次基函数激活、张量积和稠密投影合成关节响应。超出工作范围的格点按几何边界饱和，边界附近精度可能下降。
4. 循环记忆含时间 1 维、首帧特征 7 维、初始双臂关节 12 维和腕部残差 6 维。主相机和关节仅在首步写入。腕部在第 64 步校正抓取，近距离分支还在第 213 步校正投币口。12 个平滑时间基函数混合条件运动特征。持续时间、抓放顺序及夹爪开度先验来自此前 CoinIK 实验。时间门固定，缺少滑脱检测和重抓能力。传入的关节角用于保存回位目标，未做逐步关节误差反馈。
5. [runtime.py](runtime.py) 不引入 PyTorch、OpenCV、CoinIK 或构建脚本。图中没有自定义算子、外部规划器、控制流或三角函数求解器。模型属于带有强几何与时序先验的手工构造网络。各次试验可在仿真中观察误差，但无需为每个布局生成参数。

## 参数审计

| 项目 | 标量数 |
| --- | ---: |
| 主相机 | 80,048 |
| 腕部相机 | 109,134 |
| 远端抓取投影及基函数 | 674,118 |
| 近端抓取投影及基函数 | 423,538 |
| 投币投影及基函数 | 96,218 |
| 搬运、路由、时序、偏置 | 332 |
| PyTorch 全部 state_dict | 1,383,388 |

导出后共享相同张量，ONNX 初始化器共 1,381,715 个元素。额外 Constant 节点包含 485 个元素。以较大的 PyTorch 数量加上全部 ONNX 常量，保守计数为 1,383,873。模型结构、算子属性和通用运行库不属于参数。双格式文件是同一个模型的两种表示。

## 验证范围

[测试](../test_dojonet.py) 覆盖从零重建、预算、ONNX 算子、输入扰动、记忆重置、无目标画面、整段动作及跨后端对照。工作区 eval_result/DojoNet/checks.json 记录另外 39 组仿真观测上的 PyTorch 与 ONNX 单步对照，最大绝对误差低于 0.000001。对照用相同输入和记忆，不能替代物理仿真。

相机位置、物体颜色、固定工作平面和 X5 机构是明确假设。此前 CoinIK 的标定和时序设计提供了先验，开发时用过仿真位姿。DojoNet 权重构造不读仿真真值或训练数据。不同物理重置、光照、遮挡和远端夹持均会影响结果。目标检测失败会保持起始姿态。所有失败回合照常计入。

## 固定权重的八回合记录

[离线回放](../../eval_result/DojoNet/review/index.html)和[核验数据](../../eval_result/DojoNet/review/verification.json)包含全部回合。解压归档后请保留相对路径。种子 0 由工作台发起，另外两组使用相同入口 `python -m web.dojo` 单独启动。每组从布局 0 顺序运行，未挑选成功片段，三组模型哈希相同。

| 种子 | 按布局顺序的原生分数 | 成功数 |
| --- | --- | --- |
| 0 | 100、0、20、100 | 2 / 4 |
| 1 | 100、0 | 1 / 2 |
| 2 | 100、0 | 1 / 2 |

总计 4 / 8，平均分 52.5。所有完整成功均为 291 步。三个首布局参与过开发检查，余下五个布局成功一次。此前 CoinIK 试验接触过部分相同场景，因此不把上述五个布局视作严格独立的留出集。仅凭这八个回合无法估计整个 benchmark 的成功率。
