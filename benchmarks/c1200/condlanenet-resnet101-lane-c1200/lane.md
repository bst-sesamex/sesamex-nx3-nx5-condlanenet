# CondLaneNet (CULane) · `condlanenet-resnet101-lane-c1200`

Lane detection · NX-5 (C1200) · BSTNNX `8.3.1-de1720ad` · model `condlanenet-resnet101-lane`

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
| Latency (median) | **22.944 ms** (rounds: 22.944, 22.934, 22.947 ms, 20 inferences per round) |
| Equivalent rate | **43.58 FPS** |
| Probe latency | 22.936 ms |
| NPU memory | 189.4 MiB (weights 48.5 MiB, internal 139.0 MiB, I/O 1.9 MiB) |
| Stability | 217 inferences in 5.01 s, 0 failures |
| Model UID | `0x61621c77` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

## Inputs and outputs

| Tensor | Shape | Type | Format | Layout |
|-|-|-|-|-|
| input `input` | 1x3x320x800 | UINT8 | RGB888P | WHD |
| outputs | 3 tensors | | | |

## Package

Directory `model/c1200/condlanenet-resnet101-lane-c1200/`, compiled from [`conversion/configs/c1200/condlanenet-resnet101-lane-c1200/lane.yaml`](../../../conversion/configs/c1200/condlanenet-resnet101-lane-c1200/lane.yaml).

| File | Size (bytes) | SHA256 |
|-|-:|-|
| `condlanenet-resnet101-lane.ModelGraph.bin` | 848 | `df2d1a60c53dbb379e0c412234ffa0b4a5c66be4326fdebdd46a51513dc9581a` |
| `condlanenet-resnet101-lane.ModelGraph.bin.txt` | 14,925 | `a930a739ac356ef38cc01f5ac76629285c0266a37ee845126d335c7df55ab931` |
| `condlanenet-resnet101-lane.meta` | 6,104 | `db0b4f2a29685e83659b0bcd1538d7ca708ab535127c0a78035bb6ff8c4e0644` |
| `condlanenet-resnet101-lane.sdag.bin` | 77,312 | `71d3117acc7353859dc8ebc0963d23311d57eb432504463e28140dd3eb38f8fd` |
| `weights.bin` | 50,845,312 | `b09148aaead4478b27abbc264e7dbb2835acc8debd64e6125b9e390a0eb7c629` |

## Reproduce

On the board, from the repository root:

```bash
sh tools/verify.sh --chip c1200 condlanenet-resnet101-lane
sh tools/benchmark.sh condlanenet-resnet101-lane --chip c1200
```
