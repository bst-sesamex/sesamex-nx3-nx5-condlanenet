"""CondLaneNet (CULane) lane detection demo with PyBSNN on C1200.

Usage (on board):
  python3 pybsnn_demo.py [--variant condlanenet-resnet18-lane] [--image IMG] [--output OUT.jpg] [--crop L,T,R,B]
Preprocess: crop img[270:590, 0:1640] (CULane 1640x590 frame) -> resize 800x320 (bilinear) -> BGR uint8 CHW.
Mean/std normalisation runs inside the compiled model, so the model input is the raw uint8 image.
For frames of another size/camera pass --crop L,T,R,B (e.g. 0,160,1280,720 for a 1280x720 camera).
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np
from pybsnn import BSNNLite

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.normpath(os.path.join(HERE, "../common")))
import lane_post as lp  # noqa: E402
from pybsnn_paths import get_platform  # noqa: E402

SAMPLE = os.path.normpath(os.path.join(HERE, "..", ".."))  # <repo>/samples/vision/condlanenet-culane


def resolve_model_dir(variant):
    plat = get_platform()
    return os.path.join(SAMPLE, "model", plat, f"{variant}-{plat}")

COLORS = [(0, 255, 0), (0, 128, 255), (255, 128, 0), (255, 0, 255), (0, 255, 255), (255, 255, 0)]


class CondLaneNetDemo:
    def __init__(self, variant, model_dir=None, crop=lp.CROP_BOX, hm_thr=0.5, nms_thr=4.0):
        self.variant = variant
        self.mh, self.mw, self.down = lp.VARIANTS[variant]
        model_dir = model_dir or resolve_model_dir(variant)
        self.model = BSNNLite(model_dir)
        self.mlp = lp.load_mlp(os.path.join(HERE, "..", "data", f"{variant}_range_mlp.bin"), self.mw)
        self.crop, self.hm_thr, self.nms_thr = crop, hm_thr, nms_thr

    def preprocess(self, img):
        l, t, r, b = self.crop
        x = cv2.resize(img[t:b, l:r], lp.NET_WH, interpolation=cv2.INTER_LINEAR)
        return np.ascontiguousarray(x.transpose(2, 0, 1), dtype=np.uint8)  # BGR CHW

    def postprocess(self, outs):
        by_name = len(outs) == 3
        assert by_name, f"expected 3 outputs (hm, params, mask_feat), got {len(outs)}"
        hm = lp.to_hwc(outs[0], 20, 50, 1)[..., 0]
        params = lp.to_hwc(outs[1], 20, 50, 134)
        feat = lp.to_hwc(outs[2], self.mh, self.mw, lp.FEAT_C)
        lanes, _ = lp.run(hm, params, feat, self.mlp, self.down, self.hm_thr, self.nms_thr)
        return [lp.to_image(l, self.crop) for l in lanes]

    def run(self, img):
        x = self.preprocess(img)
        self.model.inference([x])  # warm-up
        t0 = time.perf_counter()
        outs = self.model.inference([x])
        t1 = time.perf_counter()
        lanes = self.postprocess(outs)
        t2 = time.perf_counter()
        print(f"-> bsnn model inference time : {(t1 - t0) * 1000:.3f} ms")
        print(f"-> cpu post-process time     : {(t2 - t1) * 1000:.3f} ms")
        return lanes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="condlanenet-resnet18-lane", choices=sorted(lp.VARIANTS))
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--image", default=None)
    ap.add_argument("--output", default="pybsnn_result.jpg")
    ap.add_argument("--crop", default=None, help="L,T,R,B crop box; default CULane 0,270,1640,590 (0,160,1280,720 for the bundled test image)")
    args = ap.parse_args()
    bundled = args.image is None
    image = args.image or os.path.join(SAMPLE, "test_data", "0352_19.jpg")  # 1280x720 camera frame
    crop = args.crop or ("0,160,1280,720" if bundled else "0,270,1640,590")
    img = cv2.imread(image)
    if img is None:
        print(f"cannot read {image}")
        return 1
    demo = CondLaneNetDemo(args.variant, args.model_dir, tuple(int(v) for v in crop.split(",")))
    lanes = demo.run(img)
    print(f"Detected {len(lanes)} lanes.")
    for i, l in enumerate(lanes):
        cv2.polylines(img, [np.round(l).astype(np.int32).reshape(-1, 1, 2)], False, COLORS[i % len(COLORS)], 5)
    cv2.imwrite(args.output, img)
    print(f"Saved result to {args.output}")
    return 0 if lanes else 1


if __name__ == "__main__":
    sys.exit(main())
