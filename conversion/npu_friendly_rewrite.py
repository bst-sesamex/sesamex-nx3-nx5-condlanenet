"""Step 2: exact (math-equivalent) NPU-friendly rewrites of the exported ONNX, verified with onnxruntime.

usage: python3 npu_friendly_rewrite.py condlanenet_resnet18.onnx condlanenet-resnet18-lane.onnx
 1. fold each attention layer's scalar `gamma` (Mul) into its value_conv weight and bias
    (out = gamma * (v @ att) + x is linear in v, so this is exact);
 2. make the compile-time input scale a multiple of 2^-12 (bstnnx requirement) without changing the function:
    stem conv weights are multiplied per input channel by s_exact / s_q, where s_exact = 1/std and
    s_q = round(s_exact * 4096) / 4096 (the YAML uses s_q).
The result expects x_in = (BGR_pixel - mean) * s_q with mean = [75.3, 76.6, 77.6] (the compiler does this on the NPU).
"""
import sys

import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper as nh

MEAN = np.array([75.3, 76.6, 77.6], np.float32)
STD = np.array([50.5, 53.8, 54.3], np.float32)
S_EXACT = 1.0 / STD.astype(np.float64)
S_Q = np.round(S_EXACT * 4096) / 4096

src, dst = sys.argv[1], sys.argv[2]
m = onnx.load(src)
g = m.graph
init = {i.name: i for i in g.initializer}
prod = {o: n for n in g.node for o in n.output}
cons = {}
for n in g.node:
    for i in n.input:
        cons.setdefault(i, []).append(n)

# 1. gamma fold
kill = []
for mul in [n for n in g.node if n.op_type == 'Mul']:
    gname = [i for i in mul.input if i in init][0]
    other = [i for i in mul.input if i != gname][0]
    gamma = float(nh.to_array(init[gname]).reshape(-1)[0])
    mm = prod[prod[other].input[0]]
    assert mm.op_type == 'MatMul'
    vconv = prod[prod[mm.input[0]].input[0]]
    assert vconv.op_type == 'Conv' and 'value_conv' in vconv.name, vconv.name
    assert len(cons[vconv.output[0]]) == 1 and len(cons[mm.input[0]]) == 1
    for k in (1, 2):  # weight, bias
        t = init[vconv.input[k]]
        t.CopyFrom(nh.from_array((nh.to_array(t) * np.float32(gamma)).astype(np.float32), t.name))
    out = mul.output[0]
    for n in cons[out]:
        n.input[list(n.input).index(out)] = other
    kill.append(mul)
    print('folded gamma', gname, gamma, 'into', vconv.name)
for n in kill:
    g.node.remove(n)

# 2. stem scale compensation
conv = next(n for n in g.node if n.op_type == 'Conv')
w = nh.to_array(init[conv.input[1]]).astype(np.float64)
assert w.shape[1] == 3
t = init[conv.input[1]]
t.CopyFrom(nh.from_array((w * (S_EXACT / S_Q).reshape(1, 3, 1, 1)).astype(np.float32), t.name))
print('s_exact', S_EXACT, 's_q', S_Q)

used = {i for n in g.node for i in n.input}
for t in [t for t in g.initializer if t.name not in used]:
    g.initializer.remove(t)
onnx.checker.check_model(m)
onnx.save(m, dst)

a = ort.InferenceSession(src, providers=['CPUExecutionProvider'])
b = ort.InferenceSession(dst, providers=['CPUExecutionProvider'])
rng = np.random.RandomState(0)
mx = [0.0, 0.0, 0.0]
for _ in range(3):
    img = rng.randint(0, 256, (1, 3, 320, 800)).astype(np.float32)
    xa = ((img - MEAN.reshape(1, 3, 1, 1)) * S_EXACT.reshape(1, 3, 1, 1)).astype(np.float32)
    xb = ((img - MEAN.reshape(1, 3, 1, 1)) * S_Q.reshape(1, 3, 1, 1)).astype(np.float32)
    ra, rb = a.run(None, {'input': xa}), b.run(None, {'input': xb})
    mx = [max(p, float(np.abs(u - v).max())) for p, u, v in zip(mx, ra, rb)]
print(dst, 'max abs diff vs original float ONNX (hm, params, mask_feat):', mx)
