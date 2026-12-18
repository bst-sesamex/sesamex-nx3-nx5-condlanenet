# CondLaneNet (CULane) · `condlanenet-resnet18-lane-c1200`

Lane detection · NX-5 (C1200) · BSTNNX `8.3.1-de1720ad` · model `condlanenet-resnet18-lane`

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
| Latency (median) | **3.915 ms** (rounds: 3.915, 3.915, 3.918 ms, 50 inferences per round) |
| Equivalent rate | **255.42 FPS** |
| Probe latency | 3.913 ms |
| NPU memory | 26.1 MiB (weights 11.6 MiB, internal 13.3 MiB, I/O 1.2 MiB) |
| Stability | 1238 inferences in 5.00 s, 0 failures |
| Model UID | `0x67b21ea8` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

## Inputs and outputs

| Tensor | Shape | Type | Format | Layout |
|-|-|-|-|-|
| input `input` | 1x3x320x800 | UINT8 | RGB888P | WHD |
| outputs | 3 tensors | | | |

## Package

Directory `model/c1200/condlanenet-resnet18-lane-c1200/`, compiled from [`conversion/configs/c1200/condlanenet-resnet18-lane-c1200/lane.yaml`](../../../conversion/configs/c1200/condlanenet-resnet18-lane-c1200/lane.yaml).

| File | Size (bytes) | SHA256 |
|-|-:|-|
| `condlanenet-resnet18-lane.ModelGraph.bin` | 400 | `91b4d6892b2972aadab6c3f99bbfa4768986c45fe27ae7eee88c23af480771bf` |
| `condlanenet-resnet18-lane.ModelGraph.bin.txt` | 6,939 | `a3e5dd32deec8755ebb8de607dd52201087def8ad4da3313af8e7d6697cc737e` |
| `condlanenet-resnet18-lane.meta` | 6,116 | `03db1ef4d41f4648801b96f430ab54f237889c2ad62446b38ae5de7f8575f77f` |
| `condlanenet-resnet18-lane.sdag.bin` | 33,536 | `24b09e7a8d689533d020f6a4790956c589a55708834c74d929d92b06cc30c68f` |
| `weights.bin` | 12,172,416 | `3f2155c41e71d55fc52565251ad20af6c28e40f28814e9f6c3b82d0093ca8b4f` |

## Reproduce

On the board, from the repository root:

```bash
sh tools/verify.sh --chip c1200 condlanenet-resnet18-lane
sh tools/benchmark.sh condlanenet-resnet18-lane --chip c1200
```
