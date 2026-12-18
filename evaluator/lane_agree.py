"""Float-vs-quantized lane agreement on a folder of 800x320 BGR PNG frames (already cropped + resized).

This is NOT the CULane F1 (needs the CULane dataset, see culane_eval.py). It measures how well a compiled/quantized
model reproduces the lanes of the float ONNX on real road frames.

  ref   dump lanes (network pixels, 800x320) of a float ONNX or a bstnnx 300_QuantizationStage dir to a json
  board dump lanes of the compiled package with PyBSNN (run on the C1200 board)
  cmp   agreement F1 between two json files (lane pairs matched by mask IoU > 0.5, width 15 px on 800x320)

usage:
  python3 lane_agree.py ref   <float.onnx|quant_stage_dir> <variant> <img_dir> <out.json>
  python3 lane_agree.py board <model_pkg_dir> <variant> <img_dir> <out.json>
  python3 lane_agree.py cmp   <a.json> <b.json>
"""
import glob
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "runtime", "python"))
import lane_post as lp  # noqa: E402

MEAN = np.array([75.3, 76.6, 77.6], np.float32).reshape(1, 1, 3)
SQ = np.array([0.019775390625, 0.0185546875, 0.018310546875], np.float32).reshape(1, 1, 3)


def mlp_for(variant):
    mh, mw, down = lp.VARIANTS[variant]
    return lp.load_mlp(os.path.join(HERE, "..", "runtime", "data", variant + "_range_mlp.bin"), mw), mh, mw, down


def dump_ref(model, variant, img_dir, out):
    import onnxruntime as ort
    mlp, mh, mw, down = mlp_for(variant)
    so = ort.SessionOptions()
    qnorm = False
    if os.path.isdir(model):  # bstnnx 300_QuantizationStage: quant_model.onnx takes (x - mean) * scale input
        so.register_custom_ops_library(os.path.join(model, [f for f in os.listdir(model) if f.startswith("bstnnx_cpp2py_export")][0]))
        model = os.path.join(model, "quant_model.onnx")
        qnorm = True
    s = ort.InferenceSession(model, so, providers=["CPUExecutionProvider"])
    iname = s.get_inputs()[0].name
    res = {}
    for f in sorted(glob.glob(os.path.join(img_dir, "*.png"))):
        img = cv2.imread(f)
        x = ((img.astype(np.float32) - MEAN) * SQ).transpose(2, 0, 1)[None].astype(np.float32)
        names = [o.name for o in s.get_outputs()]
        o = dict(zip(names, s.run(None, {iname: x})))
        lanes, _ = lp.run(o["hm"][0, 0], o["params"][0].transpose(1, 2, 0), o["mask_feat"][0].transpose(1, 2, 0), mlp, down)
        res[os.path.basename(f)] = [l.tolist() for l in lanes]
    json.dump(res, open(out, "w"))
    print("wrote", out, len(res), "images,", sum(len(v) for v in res.values()), "lanes", "(qnorm)" if qnorm else "")


def dump_board(model_dir, variant, img_dir, out):
    from pybsnn import BSNNLite
    mlp, mh, mw, down = mlp_for(variant)
    m = BSNNLite(model_dir)
    res = {}
    for f in sorted(glob.glob(os.path.join(img_dir, "*.png"))):
        img = cv2.imread(f)
        o = m.inference([np.ascontiguousarray(img.transpose(2, 0, 1), dtype=np.uint8)])
        hm = lp.to_hwc(o[0], 20, 50, 1)[..., 0]
        lanes, _ = lp.run(hm, lp.to_hwc(o[1], 20, 50, 134), lp.to_hwc(o[2], mh, mw, 64), mlp, down)
        res[os.path.basename(f)] = [l.tolist() for l in lanes]
    json.dump(res, open(out, "w"))
    print("wrote", out, len(res), "images,", sum(len(v) for v in res.values()), "lanes")


def render(l):
    m = np.zeros((320, 800), np.uint8)
    cv2.polylines(m, [np.round(np.array(l)).astype(np.int32).reshape(-1, 1, 2)], False, 1, 15)
    return m


def compare(a, b):
    A, B = json.load(open(a)), json.load(open(b))
    tp = fp = fn = 0
    dx = []
    for k in A:
        la, lb = A[k], B.get(k, [])
        ma, mb = [render(l) for l in la], [render(l) for l in lb]
        used = set()
        for i, x in enumerate(ma):
            best, bj = 0.0, -1
            for j, y in enumerate(mb):
                u = np.count_nonzero(x | y)
                v = np.count_nonzero(x & y) / u if u else 0.0
                if v > best and j not in used:
                    best, bj = v, j
            if best > 0.5:
                used.add(bj)
                tp += 1
                pa, pb = np.array(la[i]), np.array(lb[bj])
                ys = np.intersect1d(pa[:, 1], pb[:, 1])
                if len(ys):
                    dx.append(float(np.mean([abs(pa[pa[:, 1] == y][0, 0] - pb[pb[:, 1] == y][0, 0]) for y in ys])))
        fn += len(la) - len(used)
        fp += len(lb) - len(used)
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    f1 = 2 * p * r / max(p + r, 1e-9)
    print("images=%d TP=%d FP=%d FN=%d precision=%.4f recall=%.4f agreement_F1=%.4f mean|dx|=%.3f px (network 800x320)"
          % (len(A), tp, fp, fn, p, r, f1, float(np.mean(dx)) if dx else float("nan")))


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "ref":
        dump_ref(*sys.argv[2:6])
    elif c == "board":
        dump_board(*sys.argv[2:6])
    elif c == "cmp":
        compare(sys.argv[2], sys.argv[3])
    else:
        print(__doc__)
