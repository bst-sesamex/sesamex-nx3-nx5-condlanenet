# CondLaneNet (CULane) · `condlanenet-resnet34-lane-c1200`

Lane detection · NX-5 (C1200) · BSTNNX `8.3.1-de1720ad` · model `condlanenet-resnet34-lane`

## Test environment

| Item | Value |
|---|---|
| Board | Aura · NX-5 (C1200) |
| System | BST OS `V2.1.1_20261210-224245_391612`, kernel `6.1.64-rt17` |
| Runtime | libbsnnrt `0.13.0`, bstnpu `0.2.3`, firmware `master-v8.0.0`, auto engine |
| Tool | `tools/bench/bsnn_bench` (native C++17 build) |
| Method | Random input, batch 1. One untimed warm-up. Each of three rounds averages N synchronous `bsnn_run` + `bsnn_wait` calls. Report the median of the round means. Exclude input copies, explicit memory synchronization, CPU preprocessing and postprocessing. |
| Round length | A separate probe selects 50, 20, 8 or 3 calls per round at thresholds of 15, 80 and 300 ms. |
| Stability | Separate back-to-back run for at least 5 seconds after timing. |
| Date | 2026-12-18 |

## Results

| Item | Value |
|---|---|
| Timing status | Completed |
| Latency (median) | **6.358 ms** (rounds: 6.376, 6.358, 6.356 ms, 50 inferences per round) |
| Equivalent rate | **157.29 FPS** |
| Probe latency | 6.347 ms |
| NPU memory | 45.4 MiB (weights 21.3 MiB, internal 23.0 MiB, I/O 1.2 MiB) |
| Stability | 772 inferences in 5.01 s, 0 failures |
| Model UID | `0x957594b8` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

## Inputs and outputs

| Tensor | Shape | Type | Format | Layout |
|-|-|-|-|-|
| input `input` | 1x3x320x800 | UINT8 | RGB888P | WHD |
| outputs | 3 tensors | | | |

## Package

Directory `model/c1200/condlanenet-resnet34-lane-c1200/`, compiled from [`conversion/configs/c1200/condlanenet-resnet34-lane-c1200/lane.yaml`](../../../conversion/configs/c1200/condlanenet-resnet34-lane-c1200/lane.yaml).

| File | Size (bytes) | SHA256 |
|-|-:|-|
| `condlanenet-resnet34-lane.ModelGraph.bin` | 544 | `1f176adef1c3793001d392453c335b10946a1c7ae9e8312d260eccafd3f692d1` |
| `condlanenet-resnet34-lane.ModelGraph.bin.txt` | 9,504 | `58fdbb4acbe70c10d4e3176a9d2ab05b7a85284753abee9c84e1a93808772f8b` |
| `condlanenet-resnet34-lane.meta` | 6,069 | `b848c1a534f277e706fc29960d44d8c5db1eeeb2b31cd9bcbe4a2e324b4f59b8` |
| `condlanenet-resnet34-lane.sdag.bin` | 47,616 | `e4e7ca6f2d1b736c1a11c4002136bd6e482050d893818ec3fda247e8691a1d79` |
| `weights.bin` | 22,332,544 | `556e1b8a8cdd413311281d72275c5b6ea484d543adcad07770f670792882b5f5` |

## Reproduce

On the board, from the repository root:

```bash
sh tools/verify.sh --chip c1200 condlanenet-resnet34-lane
sh tools/benchmark.sh condlanenet-resnet34-lane --chip c1200
```
