English | [简体中文](./README_cn.md)

# CondLaneNet (CULane) Evaluation

This document describes how the benchmark and accuracy figures in this repository are measured.

## Requirements

- Board: NX-3000-D008-M or NX-5000-D016-M with libbsnnrt `0.13.0` and PyBSNN.
- Model packages under `model/<chip>/` verified by `sh tools/verify.sh --chip <chip>`.

## NPU inference benchmark

2026-12-18 · libbsnnrt 0.13.0 · firmware master-v8.0.0 · automatic engine selection.

| Board | System | Kernel | bstnpu driver |
|---|---|---|---|
| NX-3000-D008-M | 2.1.0_20261117-001338_371859 | 5.10.59+2.0.0-rt52 | 0.1.5 |
| NX-5000-D016-M | V2.1.1_20261210-224245_391612 | 6.1.64-rt17 | 0.2.3 |

Each package runs with random inputs and batch size 1. After one warm-up, a monotonic clock on the board measures only `bsnn_run` and `bsnn_wait`. Input copies, explicit memory synchronization and CPU pre- and post-processing are excluded. Each of three rounds averages N calls. The reported latency is the median of the three round means. Equivalent FPS is 1000 divided by latency in milliseconds.

An independent two-call probe sets N to 50 below 15 ms, 20 from 15 to under 80 ms, 8 from 80 to under 300 ms, or 3 at 300 ms and above. Single-package rates use unrounded latency. Split estimates add the reported millisecond values. A separate stability test runs for at least five seconds and counts calls by completion status. Numbered links lead to the reports. Timing does not verify accuracy.

| Model | Packages | NX-3000-D008-M (ms / FPS) | NX-5000-D016-M (ms / FPS) |
|---|---:|---:|---:|
| `condlanenet-resnet18-lane` | 1 | 7.550 / 132.45 ([1](../benchmarks/a1000/condlanenet-resnet18-lane-a1000/lane.md)) | 3.915 / 255.42 ([1](../benchmarks/c1200/condlanenet-resnet18-lane-c1200/lane.md)) |
| `condlanenet-resnet34-lane` | 1 | 12.175 / 82.14 ([1](../benchmarks/a1000/condlanenet-resnet34-lane-a1000/lane.md)) | 6.358 / 157.29 ([1](../benchmarks/c1200/condlanenet-resnet34-lane-c1200/lane.md)) |
| `condlanenet-resnet101-lane` | 1 | 35.494 / 28.17 ([1](../benchmarks/a1000/condlanenet-resnet101-lane-a1000/lane.md)) | 22.944 / 43.58 ([1](../benchmarks/c1200/condlanenet-resnet101-lane-c1200/lane.md)) |

### Reproduce on the board

Install g++ with C++17 support and the libbsnnrt and libbsrpc development files on the board. Start Bash at the repository root and select the target platform.

```bash
CHIP=c1200  # NX-5000-D016-M: c1200, NX-3000-D008-M: a1000
sh tools/bench/build.sh
sh tools/verify.sh --chip "$CHIP" condlanenet-resnet18-lane
sh tools/benchmark.sh condlanenet-resnet18-lane --chip "$CHIP"
```

## Accuracy

| Model | Dataset | Metric | FP32 (ONNX Runtime) | NX-3000-D008-M (INT8) | NX-5000-D016-M (INT8) |
|-|-|-|-:|-:|-:|
| `condlanenet-resnet18-lane` | 105 held-out road frames | Lane agreement F1 (vs FP32) | 1.0000 | - | 0.9779 |
| `condlanenet-resnet34-lane` | 105 held-out road frames | Lane agreement F1 (vs FP32) | 1.0000 | - | 0.9563 |
| `condlanenet-resnet101-lane` | 105 held-out road frames | Lane agreement F1 (vs FP32) | 1.0000 | - | 0.9143 |

Inspect the evaluation options from the repository root. Prepare the held-out data described in the script. Use the host for float references and scoring, and the board for PyBSNN inference.

Use `lane_agree.py` with the same 800×320 BGR PNG images. Generate reference JSON with `ref` on the host and predictions with `board` on the board, then compare them with `cmp` on the host. Agreement F1 differs from CULane task F1. The separate `culane_eval.py` evaluation requires the original CULane images, annotations and test list.

```bash
python3 evaluator/lane_agree.py --help
python3 evaluator/culane_eval.py --help
```
