"""CULane F1 evaluation helper for CondLaneNet (C1200 package).

Sub-commands
  infer-onnx   run a float ONNX (onnxruntime) on a CULane list and write one <name>.lines.txt per image
  infer-pybsnn run the compiled C1200 package with PyBSNN (on board) and write the same files
  metric       compute CULane-style F1 from prediction .lines.txt vs annotation .lines.txt

CULane metric (Python re-implementation of the official SCNN `evaluate` tool): every lane is drawn as a
width-30 polyline on a 1640x590 canvas, lane pairs are matched with the Hungarian algorithm on mask IoU,
a pair is a true positive when IoU > 0.5. F1 is computed over all images of the list (the official
tool also reports per-scenario numbers; use it for published numbers).

Data layout (CULane root): <root>/list/test.txt lines like `/driver_37_30frame/05181432_0203.MP4/00000.jpg`;
annotations `<root>/<same path>.lines.txt`.
"""
import argparse
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "runtime", "python"))
import lane_post as lp  # noqa: E402

W, H, WIDTH, IOU_THR = 1640, 590, 30, 0.5


def read_lines(path):
    lanes = []
    if not os.path.exists(path):
        return lanes
    for line in open(path):
        v = [float(t) for t in line.split()]
        if len(v) >= 4:
            pts = np.array(v[:len(v) // 2 * 2], np.float32).reshape(-1, 2)
            lanes.append(pts)
    return lanes


def render(pts):
    m = np.zeros((H, W), np.uint8)
    cv2.polylines(m, [np.round(pts).astype(np.int32).reshape(-1, 1, 2)], False, 1, WIDTH)
    return m


def match(pred, gt):
    if not pred or not gt:
        return 0
    pm, gm = [render(p) for p in pred], [render(g) for g in gt]
    iou = np.zeros((len(pred), len(gt)))
    for i, a in enumerate(pm):
        for j, b in enumerate(gm):
            u = np.count_nonzero(a | b)
            iou[i, j] = np.count_nonzero(a & b) / u if u else 0.0
    try:
        from scipy.optimize import linear_sum_assignment
        r, c = linear_sum_assignment(-iou)
        return int(sum(iou[i, j] > IOU_THR for i, j in zip(r, c)))
    except ImportError:  # greedy fallback (board may lack scipy); identical for well separated lanes
        tp, used = 0, set()
        for i in np.argsort(-iou.max(1)):
            j = int(np.argmax(iou[i]))
            if iou[i, j] > IOU_THR and j not in used:
                used.add(j)
                tp += 1
        return tp


def metric(pred_dir, root, list_path):
    tp = fp = fn = 0
    n = 0
    for line in open(list_path):
        rel = line.split()[0]
        stem = rel.lstrip("/")
        gt = read_lines(os.path.join(root, os.path.splitext(stem)[0] + ".lines.txt"))
        pred = read_lines(os.path.join(pred_dir, stem.replace("/", "_").rsplit(".", 1)[0] + ".lines.txt"))
        t = match(pred, gt)
        tp, fp, fn, n = tp + t, fp + len(pred) - t, fn + len(gt) - t, n + 1
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    f1 = 2 * p * r / max(p + r, 1e-9)
    print(f"images={n} TP={tp} FP={fp} FN={fn} precision={p:.4f} recall={r:.4f} F1={f1:.4f}")
    return f1


def images_of(root, list_path, limit):
    out = []
    for line in open(list_path):
        rel = line.split()[0].lstrip("/")
        out.append(rel)
        if limit and len(out) >= limit:
            break
    return out


def preprocess(img):
    l, t, r, b = lp.CROP_BOX
    return cv2.resize(img[t:b, l:r], lp.NET_WH, interpolation=cv2.INTER_LINEAR)  # BGR uint8


def infer_onnx(args):
    import onnxruntime as ort
    s = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])
    mh, mw, down = lp.VARIANTS[args.variant]
    mlp = lp.load_mlp(os.path.join(HERE, "..", "runtime", "data", f"{args.variant}_range_mlp.bin"), mw)
    mean = np.array([75.3, 76.6, 77.6], np.float32)
    sq = np.array([0.019775390625, 0.0185546875, 0.018310546875], np.float32)  # compile-time scale (multiples of 2^-12)
    os.makedirs(args.out_dir, exist_ok=True)
    for rel in images_of(args.root, args.list, args.limit):
        img = cv2.imread(os.path.join(args.root, rel))
        x = ((preprocess(img).astype(np.float32) - mean) * sq).transpose(2, 0, 1)[None]
        hm, params, mf = s.run(None, {"input": x.astype(np.float32)})
        lanes, _ = lp.run(hm[0, 0], params[0].transpose(1, 2, 0), mf[0].transpose(1, 2, 0), mlp, down)
        lp.write_culane_txt([lp.to_image(l) for l in lanes], os.path.join(args.out_dir, rel.replace("/", "_").rsplit(".", 1)[0] + ".lines.txt"))


def infer_pybsnn(args):
    sys.path.insert(0, os.path.join(HERE, "..", "runtime", "python"))
    from pybsnn_demo import CondLaneNetDemo
    demo = CondLaneNetDemo(args.variant, args.model)
    os.makedirs(args.out_dir, exist_ok=True)
    for rel in images_of(args.root, args.list, args.limit):
        lanes = demo.postprocess(demo.model.inference([demo.preprocess(cv2.imread(os.path.join(args.root, rel)))]))
        lp.write_culane_txt(lanes, os.path.join(args.out_dir, rel.replace("/", "_").rsplit(".", 1)[0] + ".lines.txt"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["infer-onnx", "infer-pybsnn", "metric"])
    ap.add_argument("--root", required=True, help="CULane root")
    ap.add_argument("--list", required=True, help="e.g. <root>/list/test.txt")
    ap.add_argument("--out-dir", default="./culane_pred")
    ap.add_argument("--model", help="ONNX file (infer-onnx) or model package dir (infer-pybsnn)")
    ap.add_argument("--variant", default="condlanenet-resnet18-lane", choices=sorted(lp.VARIANTS))
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    if a.cmd == "infer-onnx":
        infer_onnx(a)
    elif a.cmd == "infer-pybsnn":
        infer_pybsnn(a)
    else:
        metric(a.out_dir, a.root, a.list)
