[English](./README.md) | 简体中文

# CondLaneNet（CULane 车道线检测）

适用平台为 **NX-3000-D008-M** 和 **NX-5000-D016-M**。

CondLaneNet 车道线检测模型系列（CULane 权重，含 `ResNet-18`、`ResNet-34`、`ResNet-101`，800x320 输入）。模型由 BSTNNX 8.3.1 为这两个平台编译。本仓库提供编译后的模型包、Python 与 C++ 示例、转换配置和测试报告。

## 概述

- **任务**：车道线检测
- **论文 / 参考**：https://arxiv.org/abs/2105.05003
- **上游实现**：[aliyun/conditional-lane-detection](https://github.com/aliyun/conditional-lane-detection)
- **工具链**：BSTNNX 8.3.1 (`8.3.1-de1720ad`)
- **板端运行时**：libbsnnrt 0.13.0

训练代码不包含在本仓库中。

### 部署说明

- 输入：800x320 平面 uint8 图像（具体颜色格式见 `.meta`）；归一化由 NPU 输入级完成。
- 输出：proposal 热力图、动态卷积参数与 mask 特征；条件车道线解码配合 `runtime/data/*_range_mlp.bin` 在 CPU 上完成。

## 支持的模型

| 模型 | 任务 | 输入 | 段数 | NX-3000-D008-M (FPS) | NX-5000-D016-M (FPS) |
|-|-|-|-:|-:|-:|
| `condlanenet-resnet18-lane` | 车道线检测 | 1x3x320x800 | 1 | [132.45](benchmarks/a1000/condlanenet-resnet18-lane-a1000/lane.md) | [255.42](benchmarks/c1200/condlanenet-resnet18-lane-c1200/lane.md) |
| `condlanenet-resnet34-lane` | 车道线检测 | 1x3x320x800 | 1 | [82.14](benchmarks/a1000/condlanenet-resnet34-lane-a1000/lane.md) | [157.29](benchmarks/c1200/condlanenet-resnet34-lane-c1200/lane.md) |
| `condlanenet-resnet101-lane` | 车道线检测 | 1x3x320x800 | 1 | [28.17](benchmarks/a1000/condlanenet-resnet101-lane-a1000/lane.md) | [43.58](benchmarks/c1200/condlanenet-resnet101-lane-c1200/lane.md) |

每个模型包使用随机输入，batch 为 1。首次预热后，在板端用单调时钟仅测量 `bsnn_run` 和 `bsnn_wait`，不计输入复制、显式内存同步及 CPU 前后处理。每轮执行 N 次并计算平均时延，取 3 轮平均时延的中位数。折算 FPS 为 1000 除以时延（毫秒）。单包速率采用工具未舍入的时延换算，分段合计采用报告中各段的毫秒值。稳定性测试独立计数。 [测试方法](./evaluator/README_cn.md)

## 精度

| 模型 | 评测集 | 指标 | FP32（ONNX Runtime） | NX-3000-D008-M (INT8) | NX-5000-D016-M (INT8) |
|-|-|-|-:|-:|-:|
| `condlanenet-resnet18-lane` | 105 held-out road frames | Lane agreement F1 (vs FP32) | 1.0000 | - | 0.9779 |
| `condlanenet-resnet34-lane` | 105 held-out road frames | Lane agreement F1 (vs FP32) | 1.0000 | - | 0.9563 |
| `condlanenet-resnet101-lane` | 105 held-out road frames | Lane agreement F1 (vs FP32) | 1.0000 | - | 0.9143 |

评测方法见 [evaluator/README_cn.md](./evaluator/README_cn.md)。

## 模型包

| 平台 | 模型 | 包目录（按执行顺序） | 大小 | 编译配置 | 测试报告 |
|-|-|-|-:|-|-|
| NX-3000-D008-M | `condlanenet-resnet18-lane` | `condlanenet-resnet18-lane-a1000` | 11.7 MiB | [1](conversion/configs/a1000/condlanenet-resnet18-lane-a1000/lane.yaml) | [1](benchmarks/a1000/condlanenet-resnet18-lane-a1000/lane.md) |
| NX-5000-D016-M | `condlanenet-resnet18-lane` | `condlanenet-resnet18-lane-c1200` | 11.7 MiB | [1](conversion/configs/c1200/condlanenet-resnet18-lane-c1200/lane.yaml) | [1](benchmarks/c1200/condlanenet-resnet18-lane-c1200/lane.md) |
| NX-3000-D008-M | `condlanenet-resnet34-lane` | `condlanenet-resnet34-lane-a1000` | 21.4 MiB | [1](conversion/configs/a1000/condlanenet-resnet34-lane-a1000/lane.yaml) | [1](benchmarks/a1000/condlanenet-resnet34-lane-a1000/lane.md) |
| NX-5000-D016-M | `condlanenet-resnet34-lane` | `condlanenet-resnet34-lane-c1200` | 21.4 MiB | [1](conversion/configs/c1200/condlanenet-resnet34-lane-c1200/lane.yaml) | [1](benchmarks/c1200/condlanenet-resnet34-lane-c1200/lane.md) |
| NX-3000-D008-M | `condlanenet-resnet101-lane` | `condlanenet-resnet101-lane-a1000` | 48.6 MiB | [1](conversion/configs/a1000/condlanenet-resnet101-lane-a1000/lane.yaml) | [1](benchmarks/a1000/condlanenet-resnet101-lane-a1000/lane.md) |
| NX-5000-D016-M | `condlanenet-resnet101-lane` | `condlanenet-resnet101-lane-c1200` | 48.6 MiB | [1](conversion/configs/c1200/condlanenet-resnet101-lane-c1200/lane.yaml) | [1](benchmarks/c1200/condlanenet-resnet101-lane-c1200/lane.md) |

模型包在本仓库 `model/<芯片>/<包目录>/` 下，克隆后可直接在板端使用。执行 `sh tools/verify.sh --chip <芯片> <模型>` 按 `manifest.yaml` 校验每个文件的 SHA256。

## 目录结构

```text
.
├── README.md / README_cn.md
├── LICENSE                                # MIT 许可
├── manifest.yaml                          # 模型索引与逐文件 SHA256
├── model/<chip>/<package>/                # 编译后的模型包
├── conversion/                            # 浮点资产与编译配置
├── benchmarks/<chip>/<package>/<task>.md  # 逐包测试报告
├── runtime/{common,cpp*,python}/          # Python 与 C++ 示例、公共头文件
├── evaluator/                             # 性能与精度评测说明
├── test_data/                             # 示例输入与参考输出
└── tools/                                 # zoo.py、校验 / 运行 / 测速脚本、bsnn_bench
```

## 快速开始

板端需要：libbsnnrt 0.13.0 与 PyBSNN，Python 3 及 numpy、opencv-python、PyYAML，C++ 示例需要 g++ / CMake。

在板端执行 `python3 -c "import pybsnn"` 检查依赖。若未安装，请从目标板系统镜像配套的 SDK 发布包获取匹配 Python ABI 和 libbsnnrt 的 wheel，复制到板端后执行以下命令。仓库不含 wheel。

```bash
read -r -p "PyBSNN wheel path: " PYBSNN_WHEEL
sh tools/install_pybsnn.sh "$PYBSNN_WHEEL"
```

```bash
# 板端，在仓库根目录执行（在 NX-3000-D008-M 平台上使用 --chip a1000）
python3 tools/zoo.py list
sh tools/verify.sh --chip c1200 condlanenet-resnet18-lane
sh tools/run.sh condlanenet-resnet18-lane --chip c1200
sh tools/benchmark.sh condlanenet-resnet18-lane --chip c1200

# Python 示例（PyBSNN）
(cd runtime/python && python3 pybsnn_demo.py)

# C++ 示例（板端原生编译）
sh tools/build.sh
(cd runtime/cpp && bash run_demo.sh)
```

自行编译模型请参考 [conversion/README_cn.md](./conversion/README_cn.md)。

## 许可

本仓库中的代码与文档遵循 MIT 许可，见 [LICENSE](./LICENSE)。

模型衍生自以下第三方项目与数据集，使用和分发编译后的模型同样须遵守其对应许可：

| 组件 | 来源 | 许可 |
|-|-|-|
| Model code and weights | [aliyun/conditional-lane-detection](https://github.com/aliyun/conditional-lane-detection) | Apache-2.0 |
