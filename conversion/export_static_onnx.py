"""Step 1: export the static (NPU) part of CondLaneNet-CULane to ONNX.

usage: python3 export_static_onnx.py {small|medium|large} /path/culane_<name>.pth [out_dir]
  small = ResNet-18, medium = ResNet-34, large = ResNet-101 (official aliyun/conditional-lane-detection weights,
  https://virutalbuy-public.oss-cn-hangzhou.aliyuncs.com/share/CondLaneNet/models/culane/culane_<name>.pth).
Needs torch, torchvision, onnx, onnxsim, onnxruntime. opset 17, input [1,3,320,800], outputs hm / params / mask_feat.
The dynamic conv, range MLP and lane decode stay on the CPU (see runtime/culane).
"""
import collections
import os
import sys

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxsim import simplify

import condlanenet_model as cln

name, ckpt = sys.argv[1], sys.argv[2]
out_dir = sys.argv[3] if len(sys.argv) > 3 else '.'
sd = torch.load(ckpt, map_location='cpu', weights_only=False)['state_dict']
sd = {k: v for k, v in sd.items() if not k.startswith('bbox_head.reg_branch')}  # unused by upstream code
m = cln.CondLaneStatic(name).eval()
m.load_state_dict(sd)
out = os.path.join(out_dir, f'condlanenet_{cln.CFG[name]["bb"]}.onnx')
x = torch.randn(1, 3, 320, 800)
torch.onnx.export(m, x, out, opset_version=17, input_names=['input'], output_names=['hm', 'params', 'mask_feat'], dynamo=False)
mo, ok = simplify(onnx.load(out))
assert ok
onnx.save(mo, out)
onnx.checker.check_model(mo)
print(out, dict(collections.Counter(n.op_type for n in mo.graph.node)))
s = ort.InferenceSession(out, providers=['CPUExecutionProvider'])
mx = [0.0, 0.0, 0.0]
for t in range(3):
    x = torch.randn(1, 3, 320, 800) * (1 + t)
    with torch.no_grad():
        ref = m(x)
    got = s.run(None, {'input': x.numpy()})
    for i in range(3):
        mx[i] = max(mx[i], float(np.abs(got[i] - ref[i].numpy()).max()))
print('ORT vs torch max abs diff (hm, params, mask_feat):', mx)
# range-MLP weights for the CPU post-processing (float32 LE: w0[64*W] b0[64] w1[2*64] b1[2])
np.concatenate([sd['bbox_head.mlp.layers.0.weight'][:, :, 0].numpy().ravel(), sd['bbox_head.mlp.layers.0.bias'].numpy(),
                sd['bbox_head.mlp.layers.1.weight'][:, :, 0].numpy().ravel(), sd['bbox_head.mlp.layers.1.bias'].numpy()]
               ).astype('<f4').tofile(os.path.join(out_dir, f'condlanenet-{cln.CFG[name]["bb"]}-lane_range_mlp.bin'))
