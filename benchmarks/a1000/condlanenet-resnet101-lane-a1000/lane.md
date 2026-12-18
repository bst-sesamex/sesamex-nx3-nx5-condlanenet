# CondLaneNet (CULane) · `condlanenet-resnet101-lane-a1000`

Lane detection · NX-3 (A1000) · BSTNNX `8.3.1-de1720ad` · model `condlanenet-resnet101-lane`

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
| Latency (median) | **35.494 ms** (rounds: 35.495, 35.485, 35.494 ms, 20 inferences per round) |
| Equivalent rate | **28.17 FPS** |
| Probe latency | 35.524 ms |
| NPU memory | 190.3 MiB (weights 48.5 MiB, internal 139.9 MiB, I/O 1.9 MiB) |
| Stability | 140 inferences in 5.00 s, 0 failures |
| Model UID | `0x6865fab8` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

## Inputs and outputs

| Tensor | Shape | Type | Format | Layout |
|-|-|-|-|-|
| input `input` | 1x3x320x800 | UINT8 | RGB888P | WHD |
| outputs | 3 tensors | | | |

## Package

Directory `model/a1000/condlanenet-resnet101-lane-a1000/`, compiled from [`conversion/configs/a1000/condlanenet-resnet101-lane-a1000/lane.yaml`](../../../conversion/configs/a1000/condlanenet-resnet101-lane-a1000/lane.yaml).

| File | Size (bytes) | SHA256 |
|-|-:|-|
| `condlanenet-resnet101-lane.ModelGraph.bin` | 880 | `26593f557003886f4196d78d570aac5ac46ee8818a6009252bcac82b71cf2fa3` |
| `condlanenet-resnet101-lane.ModelGraph.bin.txt` | 15,507 | `9b0c0811c215688316da1075e9870672dc5eb432b097c7235186da8dbd55dbdd` |
| `condlanenet-resnet101-lane.meta` | 6,106 | `2ebfa02e694416e7bc278a317423b076c009a9e88eb608d2bb611d0d2828788a` |
| `condlanenet-resnet101-lane.sdag.bin` | 81,408 | `c6e7d1edba1f2323c2f55453cc79d1c49ec272811ada38f128cd3a06cd300a8c` |
| `weights.bin` | 50,867,840 | `1df7ae0bc1cf660c2af63f29846eb580512572a88e89d4aa756be2dfb5951bf7` |

## Reproduce

On the board, from the repository root:

```bash
sh tools/verify.sh --chip a1000 condlanenet-resnet101-lane
sh tools/benchmark.sh condlanenet-resnet101-lane --chip a1000
```
