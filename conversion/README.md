English | [简体中文](./README_cn.md)

# CondLaneNet (CULane) Model Conversion

The packages under `model/` are compiled from the configs under `configs/` with BSTNNX 8.3.1 (`bstnnx_run`, compiler `8.3.1-de1720ad`). Training code is not part of this repository.

## Steps

1. **Float ONNX**: Float ONNX models used by the published packages are placed under `assets/` and referenced by `model_path` in each config.
2. **Calibration data**: Calibration datasets are not bundled; prepare the folder referenced by `input_data_set_path` in the target YAML.
3. **Compile**　Run the following commands from the repository root on a host with BSTNNX 8.3.1.

```bash
cd conversion
bstnnx_run --config configs/c1200/condlanenet-resnet101-lane-c1200/lane.yaml
```

4. **Verify the output**　Test the new package in a separate directory. Keep the distributed files and checksums intact. When publishing a new version, update the packages, configs, checksum records and test reports together.

## Compile configs

| Platform | Package | Config | Float model (`model_path`) | Included | Calibration input |
|-|-|-|-|-|-|
| NX-3000-D008-M | `condlanenet-resnet18-lane-a1000` | [configs/a1000/condlanenet-resnet18-lane-a1000/lane.yaml](configs/a1000/condlanenet-resnet18-lane-a1000/lane.yaml) | `./assets/condlanenet-resnet18-lane/condlanenet-resnet18-lane.onnx` | Yes | `./calibration_images/culane` |
| NX-5000-D016-M | `condlanenet-resnet18-lane-c1200` | [configs/c1200/condlanenet-resnet18-lane-c1200/lane.yaml](configs/c1200/condlanenet-resnet18-lane-c1200/lane.yaml) | `./assets/condlanenet-resnet18-lane/condlanenet-resnet18-lane.onnx` | Yes | `./calibration_images/culane` |
| NX-3000-D008-M | `condlanenet-resnet34-lane-a1000` | [configs/a1000/condlanenet-resnet34-lane-a1000/lane.yaml](configs/a1000/condlanenet-resnet34-lane-a1000/lane.yaml) | `./assets/condlanenet-resnet34-lane/condlanenet-resnet34-lane.onnx` | Yes | `./calibration_images/culane` |
| NX-5000-D016-M | `condlanenet-resnet34-lane-c1200` | [configs/c1200/condlanenet-resnet34-lane-c1200/lane.yaml](configs/c1200/condlanenet-resnet34-lane-c1200/lane.yaml) | `./assets/condlanenet-resnet34-lane/condlanenet-resnet34-lane.onnx` | Yes | `./calibration_images/culane` |
| NX-3000-D008-M | `condlanenet-resnet101-lane-a1000` | [configs/a1000/condlanenet-resnet101-lane-a1000/lane.yaml](configs/a1000/condlanenet-resnet101-lane-a1000/lane.yaml) | `./assets/condlanenet-resnet101-lane/condlanenet-resnet101-lane.onnx` | Yes | `./calibration_images/culane` |
| NX-5000-D016-M | `condlanenet-resnet101-lane-c1200` | [configs/c1200/condlanenet-resnet101-lane-c1200/lane.yaml](configs/c1200/condlanenet-resnet101-lane-c1200/lane.yaml) | `./assets/condlanenet-resnet101-lane/condlanenet-resnet101-lane.onnx` | Yes | `./calibration_images/culane` |
