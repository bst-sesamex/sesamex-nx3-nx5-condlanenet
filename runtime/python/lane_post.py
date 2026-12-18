"""CondLaneNet (CULane) CPU post-processing in numpy.

Mirrors upstream aliyun/conditional-lane-detection (commit c57b242) CondLaneHead.forward_test
+ CondLanePostProcessor for head_layers=1. The NPU model outputs three tensors:
  hm        [1, 1, 20, 50]    sigmoid heat-map (stride 16)
  params    [1, 134, 20, 50]  per-location dynamic-conv parameters (66 w + 1 b mask head, 66 w + 1 b reg head)
  mask_feat [1, 64, H, W]     shared mask-branch features (40x100 for R18/R34, 80x200 for R101)
This module takes them as HWC float arrays (what PyBSNN returns) and produces lanes in network-input pixels.
"""
import math
import os

import numpy as np

CROP_BOX = (0, 270, 1640, 590)  # CULane crop (left, top, right, bottom) on the 1640x590 frame
NET_WH = (800, 320)
FEAT_C = 64
REG_OFF = 67
BIAS_SHIFT = -2.19  # upstream: bias -= 2.19 in parse_dynamic_params (applies to mask AND reg head)

VARIANTS = {  # variant -> (mask_feat H, W, stride)
    "condlanenet-resnet18-lane": (40, 100, 8),
    "condlanenet-resnet34-lane": (40, 100, 8),
    "condlanenet-resnet101-lane": (80, 200, 4),
}


def load_mlp(path, mask_w):
    """Range MLP (Conv1d(mask_w->64) + ReLU + Conv1d(64->2)); float32 LE: w0[64*mask_w] b0[64] w1[2*64] b1[2]."""
    a = np.fromfile(path, dtype="<f4")
    n0 = 64 * mask_w
    assert a.size == n0 + 64 + 128 + 2, f"bad range-MLP file {path}: {a.size} floats"
    return a[:n0].reshape(64, mask_w), a[n0:n0 + 64], a[n0 + 64:n0 + 192].reshape(2, 64), a[n0 + 192:]


def to_hwc(arr, h, w, c):
    """PyBSNN returns dequantised float32 in the device order (D,W,H) / HWC; normalise to (h, w, c)."""
    a = np.asarray(arr, dtype=np.float32)
    a = np.squeeze(a, 0) if a.ndim == 4 and a.shape[0] == 1 else a
    if a.shape == (h, w, c):
        return a
    if a.shape == (c, w, h):
        return a.transpose(2, 1, 0)
    if a.shape == (c, h, w):
        return a.transpose(1, 2, 0)
    if a.shape == (w, h, c):
        return a.transpose(1, 0, 2)
    if a.size == h * w * c:
        return a.reshape(h, w, c)
    raise ValueError(f"unexpected tensor shape {a.shape}, want {(h, w, c)}")


def _maxpool3(h):
    p = np.pad(h, 1, constant_values=-np.inf)
    out = np.full_like(h, -np.inf)
    for dy in range(3):
        for dx in range(3):
            out = np.maximum(out, p[dy:dy + h.shape[0], dx:dx + h.shape[1]])
    return out


def pick_seeds(hm, thr=0.5):
    """hm: (20, 50). 3x3 max-pool NMS then threshold; row-major order like np.where upstream."""
    h = np.clip(hm, 1e-4, 1 - 1e-4)
    h = h * (_maxpool3(h) == h)
    ys, xs = np.where(h > thr)
    return [(int(x), int(y), float(h[y, x])) for y, x in zip(ys, xs)]


def nms_seeds(seeds, thr=4.0):
    """Upstream nms_seeds_tiny: keeps the LAST member of each group (its choose_highest_score never updates `best`)."""
    groups = []
    for s in seeds:
        for g in groups:
            if any(math.hypot(s[0] - t[0], s[1] - t[1]) <= thr for t in g):
                g.append(s)
                break
        else:
            groups.append([s])
    return [g[-1] for g in groups]


def dyn_conv(params, feat, seeds, off):
    """params (hm_h, hm_w, 134); feat (H, W, 64) float; returns (N, H, W) logits."""
    H, W, _ = feat.shape
    yy, xx = np.meshgrid(np.arange(H, dtype=np.float32), np.arange(W, dtype=np.float32), indexing="ij")
    # upstream locations: raw pixel index divided by W for BOTH coordinate channels
    f = np.concatenate([(xx / W)[..., None], (yy / W)[..., None], feat], axis=2).reshape(H * W, FEAT_C + 2)
    p = np.stack([params[y, x, off:off + FEAT_C + 3] for x, y, _ in seeds])  # (N, 67)
    out = f @ p[:, :FEAT_C + 2].T + (p[:, FEAT_C + 2] + BIAS_SHIFT)[None, :]
    return out.T.reshape(len(seeds), H, W).astype(np.float32)


def range_valid(masks, mlp):
    w0, b0, w1, b1 = mlp
    x = masks.transpose(0, 2, 1)  # (N, W, H): the MLP runs over the W axis as channels
    hid = np.maximum(np.einsum("oc,nch->noh", w0, x) + b0[None, :, None], 0)
    r = np.einsum("oc,nch->noh", w1, hid) + b1[None, :, None]
    return r.argmax(1)  # (N, H), 1 = row belongs to the lane


def run(hm, params, feat, mlp, down, hm_thr=0.5, nms_thr=4.0):
    """hm (20,50); params (20,50,134); feat (H,W,64). Returns list of (M,2) float32 arrays in network pixels."""
    seeds = nms_seeds(pick_seeds(hm, hm_thr), nms_thr)
    if not seeds:
        return [], seeds
    masks = dyn_conv(params, feat, seeds, 0)
    regs = dyn_conv(params, feat, seeds, REG_OFF)
    valid = range_valid(masks, mlp)
    n, H, W = masks.shape
    e = np.exp(masks - masks.max(-1, keepdims=True))
    sm = e / e.sum(-1, keepdims=True)
    col = (sm * np.arange(W, dtype=np.float32)).sum(-1).astype(np.int32)  # truncation as upstream astype(int32)
    lanes = []
    for i in range(n):
        nz = np.nonzero(valid[i])[0]
        if len(nz) == 0:
            continue
        y0, y1 = max(0, nz[0] - 1), min(H - 1, nz[-1] + 1)
        ys = np.arange(y0, y1 + 1)
        xs = col[i][ys]
        pts = np.stack([xs + regs[i][ys, xs], ys], 1).astype(np.float32) * down
        if len(pts) > 1:
            lanes.append(pts)
    return lanes, seeds


def to_image(pts, crop=CROP_BOX, net_wh=NET_WH):
    """Network pixels -> original image pixels (CULane: crop 0,270,1640,590; 800x320 network input)."""
    l, t, r, b = crop
    out = pts.astype(np.float64).copy()
    out[:, 0] = out[:, 0] * (r - l) / net_wh[0] + l
    out[:, 1] = out[:, 1] * (b - t) / net_wh[1] + t
    return out


def write_culane_txt(lanes_img, path):
    """CULane prediction format: one lane per line, `x y x y ...` with 2 decimals."""
    with open(path, "w") as f:
        for l in lanes_img:
            f.write(" ".join(f"{x:.2f} {y:.2f}" for x, y in l) + "\n")
