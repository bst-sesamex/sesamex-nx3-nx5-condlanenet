[English](./README.md) | 简体中文

# CondLaneNet（CULane 车道线检测） 评测说明

本文说明本仓库性能与精度数据的测试方法。

## 准备

- 板卡：NX-3000-D008-M 或 NX-5000-D016-M，已安装 libbsnnrt `0.13.0` 与 PyBSNN。
- `model/<芯片>/` 下的模型包已通过 `sh tools/verify.sh --chip <芯片>` 校验。

## NPU 推理基准

2026-12-18 · libbsnnrt 0.13.0 · 固件 master-v8.0.0 · 自动选核。

| 板卡 | 系统 | 内核 | bstnpu 驱动 |
|---|---|---|---|
| NX-3000-D008-M | 2.1.0_20261117-001338_371859 | 5.10.59+2.0.0-rt52 | 0.1.5 |
| NX-5000-D016-M | V2.1.1_20261210-224245_391612 | 6.1.64-rt17 | 0.2.3 |

每个模型包使用随机输入，batch 为 1。首次预热后，在板端用单调时钟仅测量 `bsnn_run` 和 `bsnn_wait`，不计输入复制、显式内存同步及 CPU 前后处理。每轮执行 N 次并计算平均时延，取 3 轮平均时延的中位数。折算 FPS 为 1000 除以时延（毫秒）。

先独立探测两次调用的平均时延。低于 15 ms、15 至不足 80 ms、80 至不足 300 ms、300 ms 及以上分别使用 50、20、8、3 次。单包折算速率由工具使用未舍入时延计算。多包使用各段报告中的毫秒值相加。稳定性测试另行连续运行至少 5 秒，按执行状态统计调用次数。数字链接指向逐包报告。本次测试不验证精度。

| 模型 | 包数 | NX-3000-D008-M (ms / FPS) | NX-5000-D016-M (ms / FPS) |
|---|---:|---:|---:|
| `condlanenet-resnet18-lane` | 1 | 7.550 / 132.45 ([1](../benchmarks/a1000/condlanenet-resnet18-lane-a1000/lane.md)) | 3.915 / 255.42 ([1](../benchmarks/c1200/condlanenet-resnet18-lane-c1200/lane.md)) |
| `condlanenet-resnet34-lane` | 1 | 12.175 / 82.14 ([1](../benchmarks/a1000/condlanenet-resnet34-lane-a1000/lane.md)) | 6.358 / 157.29 ([1](../benchmarks/c1200/condlanenet-resnet34-lane-c1200/lane.md)) |
| `condlanenet-resnet101-lane` | 1 | 35.494 / 28.17 ([1](../benchmarks/a1000/condlanenet-resnet101-lane-a1000/lane.md)) | 22.944 / 43.58 ([1](../benchmarks/c1200/condlanenet-resnet101-lane-c1200/lane.md)) |

### 复测步骤

在目标板安装 g++（C++17）、libbsnnrt 和 libbsrpc 开发文件。从仓库根目录在 Bash 中执行，按板卡选择一个平台。

```bash
CHIP=c1200  # NX-5000-D016-M: c1200, NX-3000-D008-M: a1000
sh tools/bench/build.sh
sh tools/verify.sh --chip "$CHIP" condlanenet-resnet18-lane
sh tools/benchmark.sh condlanenet-resnet18-lane --chip "$CHIP"
```

## 精度

| 模型 | 评测集 | 指标 | FP32（ONNX Runtime） | NX-3000-D008-M (INT8) | NX-5000-D016-M (INT8) |
|-|-|-|-:|-:|-:|
| `condlanenet-resnet18-lane` | 105 held-out road frames | Lane agreement F1 (vs FP32) | 1.0000 | - | 0.9779 |
| `condlanenet-resnet34-lane` | 105 held-out road frames | Lane agreement F1 (vs FP32) | 1.0000 | - | 0.9563 |
| `condlanenet-resnet101-lane` | 105 held-out road frames | Lane agreement F1 (vs FP32) | 1.0000 | - | 0.9143 |

从仓库根目录查看评测参数。请按脚本说明准备独立评测数据，浮点参考与计分在主机执行，PyBSNN 推理在板端执行。

`lane_agree.py` 比较同一组 800×320 BGR PNG 图像的车道线预测。用主机上的 `ref` 与板端的 `board` 分别生成 JSON，再用主机的 `cmp` 比对。该指标与 CULane 任务 F1 不同。`culane_eval.py` 另需 CULane 原图、标注与测试列表。

```bash
python3 evaluator/lane_agree.py --help
python3 evaluator/culane_eval.py --help
```
