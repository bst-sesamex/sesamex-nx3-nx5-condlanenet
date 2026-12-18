# CondLaneNet (CULane) · `condlanenet-resnet18-lane-a1000`

Lane detection · NX-3 (A1000) · BSTNNX `8.3.1-de1720ad` · model `condlanenet-resnet18-lane`

## Test environment

| Item | Value |
|---|---|
| Board | Kalos · NX-3 (A1000) |
| System | BST OS `2.1.0_20261117-001338_371859`, kernel `5.10.59+2.0.0-rt52` |
| Runtime | libbsnnrt `0.13.0`, bstnpu `0.1.5`, firmware `master-v8.0.0`, auto engine |
| Tool | `tools/bench/bsnn_bench` (native C++17 build) |
| Method | Random input, batch 1. One untimed warm-up. Each of three rounds averages N synchronous `bsnn_run` + `bsnn_wait` calls. Report the median of the round means. Exclude input copies, explicit memory synchronization, CPU preprocessing and postprocessing. |
| Round length | A separate probe selects 50, 20, 8 or 3 calls per round at thresholds of 15, 80 and 300 ms. |
| Stability | Separate back-to-back run for at least 5 seconds after timing. |
| Date | 2026-12-18 |

## Results

| Item | Value |
|---|---|
| Timing status | Completed |
| Latency (median) | **7.550 ms** (rounds: 7.550, 7.549, 7.550 ms, 50 inferences per round) |
| Equivalent rate | **132.45 FPS** |
| Probe latency | 7.553 ms |
| NPU memory | 26.7 MiB (weights 11.6 MiB, internal 13.9 MiB, I/O 1.2 MiB) |
| Stability | 645 inferences in 5.00 s, 0 failures |
| Model UID | `0x0235415c` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

## Inputs and outputs

| Tensor | Shape | Type | Format | Layout |
|-|-|-|-|-|
| input `input` | 1x3x320x800 | UINT8 | RGB888P | WHD |
| outputs | 3 tensors | | | |

## Package

Directory `model/a1000/condlanenet-resnet18-lane-a1000/`, compiled from [`conversion/configs/a1000/condlanenet-resnet18-lane-a1000/lane.yaml`](../../../conversion/configs/a1000/condlanenet-resnet18-lane-a1000/lane.yaml).

| File | Size (bytes) | SHA256 |
|-|-:|-|
| `condlanenet-resnet18-lane.ModelGraph.bin` | 432 | `1651a2498a73b377db8f393802a8ef58a4f4e9e3faf218708b6f9eec94a7610b` |
| `condlanenet-resnet18-lane.ModelGraph.bin.txt` | 7,507 | `280b7433411f639aa9e1acb378f6e6947e41f080ced9fd35773daf065c0646a1` |
| `condlanenet-resnet18-lane.meta` | 6,116 | `a5da4cb9ccd79b54f0a000af0a060d0c1166df6520b4a9cb30b26ebaf2d7d690` |
| `condlanenet-resnet18-lane.sdag.bin` | 37,632 | `0c2126b96b607cc21683d30ad89e82d5a9c699a582753f55f62766e5689b1df4` |
| `weights.bin` | 12,182,656 | `65bdae79032780380d31fe773983d794254f8937406974c9f2bd8ad3488377aa` |

## Reproduce

On the board, from the repository root:

```bash
sh tools/verify.sh --chip a1000 condlanenet-resnet18-lane
sh tools/benchmark.sh condlanenet-resnet18-lane --chip a1000
```
