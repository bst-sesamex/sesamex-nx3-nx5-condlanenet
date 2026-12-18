# CondLaneNet (CULane) · `condlanenet-resnet34-lane-a1000`

Lane detection · NX-3 (A1000) · BSTNNX `8.3.1-de1720ad` · model `condlanenet-resnet34-lane`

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
| Latency (median) | **12.175 ms** (rounds: 12.176, 12.172, 12.175 ms, 50 inferences per round) |
| Equivalent rate | **82.14 FPS** |
| Probe latency | 12.198 ms |
| NPU memory | 46.1 MiB (weights 21.3 MiB, internal 23.6 MiB, I/O 1.2 MiB) |
| Stability | 404 inferences in 5.00 s, 0 failures |
| Model UID | `0x6703c1d3` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

## Inputs and outputs

| Tensor | Shape | Type | Format | Layout |
|-|-|-|-|-|
| input `input` | 1x3x320x800 | UINT8 | RGB888P | WHD |
| outputs | 3 tensors | | | |

## Package

Directory `model/a1000/condlanenet-resnet34-lane-a1000/`, compiled from [`conversion/configs/a1000/condlanenet-resnet34-lane-a1000/lane.yaml`](../../../conversion/configs/a1000/condlanenet-resnet34-lane-a1000/lane.yaml).

| File | Size (bytes) | SHA256 |
|-|-:|-|
| `condlanenet-resnet34-lane.ModelGraph.bin` | 576 | `55921eab31b9bb88a1992abdf295bdba0c842704a21f7fe0808501afcc17ca21` |
| `condlanenet-resnet34-lane.ModelGraph.bin.txt` | 10,072 | `be0bd4504d0cb3145dfb425a49b3f4c9e962b6b00509bf2b88921d7fe13ca5c6` |
| `condlanenet-resnet34-lane.meta` | 6,071 | `6a9db00fa21ba0c4d2d0d5231b2de298e98bbb09154ed6211effbc2cab47c0cd` |
| `condlanenet-resnet34-lane.sdag.bin` | 51,712 | `e2e2468dc3d78ec01e3ad0e8d409ae31a2fd8b1cfa75ae187706165571d2ae7b` |
| `weights.bin` | 22,342,784 | `8473cfd785032c5cdbb449a1ee1b1984719dbdef37d1e8e7ba44f69adce01356` |

## Reproduce

On the board, from the repository root:

```bash
sh tools/verify.sh --chip a1000 condlanenet-resnet34-lane
sh tools/benchmark.sh condlanenet-resnet34-lane --chip a1000
```
