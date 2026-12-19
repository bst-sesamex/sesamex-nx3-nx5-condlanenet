English | [简体中文](./README_cn.md)

# CondLaneNet (CULane)

Supported platforms: **NX-3000-D008-M** and **NX-5000-D016-M**.

CondLaneNet lane detection family trained on CULane (`ResNet-18`, `ResNet-34`, `ResNet-101`, 800x320 input). Models are compiled with BSTNNX 8.3.1 for both platforms. This repository provides the compiled packages, Python and C++ samples, conversion configs and test reports.

## Overview

- **Task**: Lane detection
- **Paper / Reference**: https://arxiv.org/abs/2105.05003
- **Upstream**: [aliyun/conditional-lane-detection](https://github.com/aliyun/conditional-lane-detection)
- **Toolchain**: BSTNNX 8.3.1 (`8.3.1-de1720ad`)
- **Board runtime**: libbsnnrt 0.13.0

Training code is not part of this repository.

### Deployment notes

- Input: 800x320 BGR planar uint8 (`RGB888P`/BGR config in `.meta`); normalization runs on NPU input stage.
- Output: proposal heatmap, dynamic convolution parameters and mask features; conditional lane decoding runs on CPU using `runtime/data/*_range_mlp.bin`.

## Supported models

| Model | Task | Input | Parts | NX-3000-D008-M (FPS) | NX-5000-D016-M (FPS) |
|-|-|-|-:|-:|-:|
| `condlanenet-resnet18-lane` | Lane detection | 1x3x320x800 | 1 | [132.45](benchmarks/a1000/condlanenet-resnet18-lane-a1000/lane.md) | [255.42](benchmarks/c1200/condlanenet-resnet18-lane-c1200/lane.md) |
| `condlanenet-resnet34-lane` | Lane detection | 1x3x320x800 | 1 | [82.14](benchmarks/a1000/condlanenet-resnet34-lane-a1000/lane.md) | [157.29](benchmarks/c1200/condlanenet-resnet34-lane-c1200/lane.md) |
| `condlanenet-resnet101-lane` | Lane detection | 1x3x320x800 | 1 | [28.17](benchmarks/a1000/condlanenet-resnet101-lane-a1000/lane.md) | [43.58](benchmarks/c1200/condlanenet-resnet101-lane-c1200/lane.md) |

Each package runs with random inputs and batch size 1. After one warm-up, a monotonic clock on the board measures only `bsnn_run` and `bsnn_wait`. Input copies, explicit memory synchronization and CPU pre- and post-processing are excluded. Each of three rounds averages N calls. The reported latency is the median of the three round means. Equivalent FPS is 1000 divided by latency in milliseconds. Single-package rates use the unrounded latency. Split-model sums use the displayed millisecond values. Stability is measured separately. [Method](./evaluator/README.md)

## Accuracy

| Model | Dataset | Metric | FP32 (ONNX Runtime) | NX-3000-D008-M (INT8) | NX-5000-D016-M (INT8) |
|-|-|-|-:|-:|-:|
| `condlanenet-resnet18-lane` | 105 held-out road frames | Lane agreement F1 (vs FP32) | 1.0000 | - | 0.9779 |
| `condlanenet-resnet34-lane` | 105 held-out road frames | Lane agreement F1 (vs FP32) | 1.0000 | - | 0.9563 |
| `condlanenet-resnet101-lane` | 105 held-out road frames | Lane agreement F1 (vs FP32) | 1.0000 | - | 0.9143 |

For the evaluation method, see [evaluator/README.md](./evaluator/README.md).

## Model packages

| Platform | Model | Package directories (execution order) | Size | Config | Report |
|-|-|-|-:|-|-|
| NX-3000-D008-M | `condlanenet-resnet18-lane` | `condlanenet-resnet18-lane-a1000` | 11.7 MiB | [1](conversion/configs/a1000/condlanenet-resnet18-lane-a1000/lane.yaml) | [1](benchmarks/a1000/condlanenet-resnet18-lane-a1000/lane.md) |
| NX-5000-D016-M | `condlanenet-resnet18-lane` | `condlanenet-resnet18-lane-c1200` | 11.7 MiB | [1](conversion/configs/c1200/condlanenet-resnet18-lane-c1200/lane.yaml) | [1](benchmarks/c1200/condlanenet-resnet18-lane-c1200/lane.md) |
| NX-3000-D008-M | `condlanenet-resnet34-lane` | `condlanenet-resnet34-lane-a1000` | 21.4 MiB | [1](conversion/configs/a1000/condlanenet-resnet34-lane-a1000/lane.yaml) | [1](benchmarks/a1000/condlanenet-resnet34-lane-a1000/lane.md) |
| NX-5000-D016-M | `condlanenet-resnet34-lane` | `condlanenet-resnet34-lane-c1200` | 21.4 MiB | [1](conversion/configs/c1200/condlanenet-resnet34-lane-c1200/lane.yaml) | [1](benchmarks/c1200/condlanenet-resnet34-lane-c1200/lane.md) |
| NX-3000-D008-M | `condlanenet-resnet101-lane` | `condlanenet-resnet101-lane-a1000` | 48.6 MiB | [1](conversion/configs/a1000/condlanenet-resnet101-lane-a1000/lane.yaml) | [1](benchmarks/a1000/condlanenet-resnet101-lane-a1000/lane.md) |
| NX-5000-D016-M | `condlanenet-resnet101-lane` | `condlanenet-resnet101-lane-c1200` | 48.6 MiB | [1](conversion/configs/c1200/condlanenet-resnet101-lane-c1200/lane.yaml) | [1](benchmarks/c1200/condlanenet-resnet101-lane-c1200/lane.md) |

The model packages are stored in this repository under `model/<chip>/<package>/` and can be used on the board right after cloning. Run `sh tools/verify.sh --chip <chip> <model>` to check every file against the SHA256 in `manifest.yaml`.

## Layout

```text
.
├── README.md / README_cn.md
├── LICENSE                                # MIT
├── manifest.yaml                          # model index and per-file SHA256
├── model/<chip>/<package>/                # compiled model packages
├── conversion/                            # export assets and compile configs
├── benchmarks/<chip>/<package>/<task>.md  # per-package test report
├── runtime/{common,cpp*,python}/          # Python and C++ samples, shared headers
├── evaluator/                             # benchmark and accuracy instructions
├── test_data/                             # sample inputs and reference outputs
└── tools/                                 # zoo.py, verify / run / benchmark scripts, bsnn_bench
```

## Quick start

Requirements on the board: libbsnnrt 0.13.0 with PyBSNN, Python 3 with numpy, opencv-python and PyYAML, and g++ / CMake for the C++ sample.

Check the board installation with `python3 -c "import pybsnn"`. To install PyBSNN, obtain a wheel matching the board image, Python ABI and libbsnnrt from the corresponding SDK release. Copy it to the board. The repository does not include a wheel.

```bash
read -r -p "PyBSNN wheel path: " PYBSNN_WHEEL
sh tools/install_pybsnn.sh "$PYBSNN_WHEEL"
```

```bash
# On the board, from the repository root (use --chip a1000 on NX-3000-D008-M where supported)
python3 tools/zoo.py list
sh tools/verify.sh --chip c1200 condlanenet-resnet18-lane
sh tools/run.sh condlanenet-resnet18-lane --chip c1200
sh tools/benchmark.sh condlanenet-resnet18-lane --chip c1200

# Python sample (PyBSNN)
(cd runtime/python && python3 pybsnn_demo.py)

# C++ sample (native build on the board)
sh tools/build.sh
(cd runtime/cpp && bash run_demo.sh)
```

To compile the models yourself, see [conversion/README.md](./conversion/README.md).

## License

The code and documentation in this repository are licensed under the MIT License, see [LICENSE](./LICENSE).

The models are derived from the third-party projects and datasets below. Use and redistribution of the compiled models must also follow their licenses:

| Component | Source | License |
|-|-|-|
| Model code and weights | [aliyun/conditional-lane-detection](https://github.com/aliyun/conditional-lane-detection) | Apache-2.0 |
