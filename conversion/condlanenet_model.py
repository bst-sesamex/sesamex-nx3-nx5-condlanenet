"""Standalone re-implementation of the CondLaneNet static part (backbone+TransConvFPN+head maps).
Mirrors aliyun/conditional-lane-detection @c57b242 (mmdet/models/necks/trans_fpn.py, dense_heads/condlanenet_head.py)."""
import math, torch, torch.nn as nn, torch.nn.functional as F
import torchvision

class ConvModule(nn.Module):
    def __init__(self, i, o, k, stride=1, padding=0, norm=False, act=False):
        super().__init__()
        self.conv = nn.Conv2d(i, o, k, stride=stride, padding=padding, bias=not norm)
        if norm: self.bn = nn.BatchNorm2d(o)
        self.norm, self.act = norm, act
    def forward(self, x):
        x = self.conv(x)
        if self.norm: x = self.bn(x)
        return F.relu(x) if self.act else x

def pos_embed(dim, shape):
    nf = dim // 2
    mask = torch.zeros(shape, dtype=torch.bool); nm = ~mask
    y = nm.cumsum(1, dtype=torch.float32); x = nm.cumsum(2, dtype=torch.float32)
    dt = torch.arange(nf, dtype=torch.float32); dt = 10000 ** (2 * (dt // 2) / nf)
    px = x[..., None] / dt; py = y[..., None] / dt
    px = torch.stack((px[..., 0::2].sin(), px[..., 1::2].cos()), dim=4).flatten(3)
    py = torch.stack((py[..., 0::2].sin(), py[..., 1::2].cos()), dim=4).flatten(3)
    return torch.cat((py, px), dim=3).permute(0, 3, 1, 2)

class Attn(nn.Module):
    def __init__(self, i, o, ratio, stride):
        super().__init__()
        self.pre_conv = ConvModule(i, o, 3, stride, 1, True, True)
        self.query_conv = nn.Conv2d(o, o // ratio, 1); self.key_conv = nn.Conv2d(o, o // ratio, 1)
        self.value_conv = nn.Conv2d(o, o, 1)
        self.final_conv = ConvModule(o, o, 3, 1, 1, True, True)
        self.gamma = nn.Parameter(torch.zeros(1))
    def forward(self, x, pos):
        x = self.pre_conv(x) + pos
        b, _, h, w = x.shape
        q = self.query_conv(x).view(b, -1, w * h).permute(0, 2, 1)
        k = self.key_conv(x).view(b, -1, w * h)
        att = torch.softmax(torch.bmm(q, k), dim=-1).permute(0, 2, 1)
        v = self.value_conv(x).view(b, -1, w * h)
        out = torch.bmm(v, att).view(b, -1, h, w)
        return self.final_conv(self.gamma * out + x)

class Neck(nn.Module):
    def __init__(self, in_ch, out_ch, trans):
        super().__init__()
        self.trans_head = nn.Module()
        self.trans_head.attn_layers = nn.ModuleList(
            Attn(a, b, r, s) for a, b, s, r in zip(trans['attn_in_dims'], trans['attn_out_dims'], trans['strides'], trans['ratios']))
        for n, d in enumerate(trans['attn_out_dims']):
            self.register_buffer('pos%d' % n, pos_embed(d, trans['pos_shape']), persistent=False)
        self.n_attn = len(trans['attn_out_dims'])
        self.lateral_convs = nn.ModuleList(ConvModule(c, out_ch, 1) for c in in_ch)
        self.fpn_convs = nn.ModuleList(ConvModule(out_ch, out_ch, 3, 1, 1) for _ in in_ch)
    def forward(self, src):
        t = src[-1]
        for n, l in enumerate(self.trans_head.attn_layers): t = l(t, getattr(self, 'pos%d' % n))
        inputs = list(src[:-1]) + [t]
        inputs = inputs[len(inputs) - len(self.lateral_convs):]
        lat = [c(inputs[i]) for i, c in enumerate(self.lateral_convs)]
        for i in range(len(lat) - 1, 0, -1):
            lat[i - 1] = lat[i - 1] + F.interpolate(lat[i], size=lat[i - 1].shape[2:], mode='nearest')
        return [self.fpn_convs[i](lat[i]) for i in range(len(lat))]

class CtHead(nn.Module):
    def __init__(self, cin, hc, n_params):
        super().__init__()
        mk = lambda n: nn.Sequential(nn.Conv2d(cin, hc, 3, padding=1), nn.ReLU(), nn.Conv2d(hc, n, 1))
        self.hm = mk(1); self.params = mk(n_params)

class Head(nn.Module):
    def __init__(self, in_ch, bc, bout, n_params):
        super().__init__()
        self.mask_branch = nn.Sequential(ConvModule(in_ch, bc, 3, 1, 1, True, True), ConvModule(bc, bc, 3, 1, 1, True, True),
                                         ConvModule(bc, bout, 3, 1, 1, True, True))
        self.ctnet_head = CtHead(bc, bc, n_params)
        self.mlp = nn.Module()  # kept for state-dict loading; used on CPU
        self.mlp.layers = nn.ModuleList([nn.Conv1d(0, 64, 1), nn.Conv1d(64, 2, 1)])

CFG = {  # name -> (torchvision ctor, backbone chans(out_indices 0..3), neck in_channels, trans cfg, hm_idx, mask_idx, mask_down, ch)
 'small':  dict(bb='resnet18',  bbch=[64,128,256,512],  neck_in=[128,256,64],   c=64,  trans_in=512,  ad=[512,64],  ao=[64,64],   hm_idx=1, down=8, mlpw=100),
 'medium': dict(bb='resnet34',  bbch=[64,128,256,512],  neck_in=[128,256,64],   c=64,  trans_in=512,  ad=[512,64],  ao=[64,64],   hm_idx=1, down=8, mlpw=100),
 'large':  dict(bb='resnet101', bbch=[256,512,1024,2048], neck_in=[256,512,1024,256], c=64, trans_in=2048, ad=[2048,256], ao=[256,256], hm_idx=2, down=4, mlpw=200),
}

class CondLaneStatic(nn.Module):
    def __init__(self, name, in_hw=(320, 800)):
        super().__init__()
        c = CFG[name]; self.cfg = c
        rn = getattr(torchvision.models, c['bb'])()
        self.backbone = nn.Module()
        for n in ['conv1', 'bn1', 'maxpool', 'layer1', 'layer2', 'layer3', 'layer4']:
            setattr(self.backbone, n, getattr(rn, n))
        pos_shape = (1, in_hw[0] // 32, in_hw[1] // 32)
        self.neck = Neck(c['neck_in'], c['c'], dict(attn_in_dims=c['ad'], attn_out_dims=c['ao'], strides=[1, 1], ratios=[4, 4], pos_shape=pos_shape))
        self.bbox_head = Head(c['c'], c['c'], c['c'], 134)
        self.bbox_head.mlp.layers = nn.ModuleList([nn.Conv1d(c['mlpw'], 64, 1), nn.Conv1d(64, 2, 1)])
        self.reg_branch = None
    def forward(self, x):
        b = self.backbone
        x = b.maxpool(F.relu(b.bn1(b.conv1(x))))
        f = []
        for l in [b.layer1, b.layer2, b.layer3, b.layer4]:
            x = l(x); f.append(x)
        o = self.neck(f)
        h = self.bbox_head
        hm = torch.sigmoid(h.ctnet_head.hm(o[self.cfg['hm_idx']]))
        params = h.ctnet_head.params(o[self.cfg['hm_idx']])
        mb = h.mask_branch(o[0])
        return hm, params, mb
