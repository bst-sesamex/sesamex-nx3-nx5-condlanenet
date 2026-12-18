// Output-tensor readers for the CondLaneNet C1200 model: raw device buffer -> dequantized float.
#ifndef CONDLANE_TENSOR_IO_H
#define CONDLANE_TENSOR_IO_H

#include "bsnn_engine.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace condlane {

inline size_t elem_bytes(bsnn_tensor_dtype t) {
    switch (t) {
        case BSNN_TENSOR_INT8: case BSNN_TENSOR_UINT8: return 1;
        case BSNN_TENSOR_INT16: case BSNN_TENSOR_UINT16: return 2;
        case BSNN_TENSOR_INT32: case BSNN_TENSOR_UINT32: case BSNN_TENSOR_FP32: return 4;
        default: return 0;  // FP16 is not produced by this model
    }
}

inline float load_elem(const uint8_t* p, bsnn_tensor_dtype t) {
    switch (t) {
        case BSNN_TENSOR_INT8: return static_cast<float>(*reinterpret_cast<const int8_t*>(p));
        case BSNN_TENSOR_UINT8: return static_cast<float>(*p);
        case BSNN_TENSOR_INT16: { int16_t v; std::memcpy(&v, p, 2); return static_cast<float>(v); }
        case BSNN_TENSOR_UINT16: { uint16_t v; std::memcpy(&v, p, 2); return static_cast<float>(v); }
        case BSNN_TENSOR_INT32: { int32_t v; std::memcpy(&v, p, 4); return static_cast<float>(v); }
        case BSNN_TENSOR_UINT32: { uint32_t v; std::memcpy(&v, p, 4); return static_cast<float>(v); }
        case BSNN_TENSOR_FP32: { float v; std::memcpy(&v, p, 4); return v; }
        default: return 0.f;
    }
}

// Per-channel dequant scales of a tensor (size C). One scale is broadcast to all channels.
inline std::vector<float> channel_scales(const bsnn_tensor_attr& a, int C) {
    std::vector<float> s(static_cast<size_t>(C), 1.f);
    if (a.quant == nullptr || !a.quant->quantized || a.quant->channel_count <= 0) return s;
    for (int c = 0; c < C; ++c) {
        const int i = a.quant->channel_count == 1 ? 0 : c;
        if (i < a.quant->channel_count) s[static_cast<size_t>(c)] = a.quant->quant_infos[i].scale;
    }
    return s;
}

// Layout facts of a rank-3 output tensor, resolved from the attr.
struct Layout {
    bool ok = false;
    bool dwh = false;       // true: channel-fastest (HWC with padded channel pitch); false: planar (CHW with padded row pitch)
    size_t eb = 0;          // bytes per element
    int pitch = 0;          // channel pitch (dwh) or row pitch (planar), in elements
};

// dims: DWH -> [C, W, H], WHD -> [W, H, C]. The pitch is derived from the tensor byte size (robust to bytes/elements ambiguity).
inline Layout resolve_layout(const bsnn_tensor_attr& a, int H, int W, int C) {
    Layout l;
    l.eb = elem_bytes(a.dtype);
    l.dwh = (a.dorder == BSNN_TENSOR_DWH);
    if (l.eb == 0) { std::printf("tensor %s: unsupported dtype %d\n", a.name ? a.name : "?", static_cast<int>(a.dtype)); return l; }
    const int d0 = static_cast<int>(a.dims[0]), d1 = static_cast<int>(a.dims[1]), d2 = static_cast<int>(a.dims[2]);
    const bool dims_ok = l.dwh ? (d0 == C && d1 == W && d2 == H) : (d0 == W && d1 == H && d2 == C);
    if (!dims_ok) {
        std::printf("tensor %s: dims [%d,%d,%d] do not match expected H=%d W=%d C=%d (dorder=%d)\n", a.name ? a.name : "?", d0, d1, d2, H, W, C, static_cast<int>(a.dorder));
        return l;
    }
    const size_t rows = l.dwh ? static_cast<size_t>(W) * H : static_cast<size_t>(H) * C;
    const size_t cols = l.dwh ? static_cast<size_t>(C) : static_cast<size_t>(W);
    size_t pitch = a.size / (l.eb * rows);
    if (pitch < cols || a.size % (l.eb * rows) != 0) pitch = a.pitches[0] >= cols ? a.pitches[0] : cols;  // fall back to attr pitch
    l.pitch = static_cast<int>(pitch);
    l.ok = true;
    return l;
}

// Dequantize a whole output to a float HWC array [H][W][C].
inline bool decode_hwc(const bsnn_tensor_attr& a, const uint8_t* raw, int H, int W, int C, std::vector<float>& out) {
    const Layout l = resolve_layout(a, H, W, C);
    if (!l.ok || raw == nullptr) return false;
    const std::vector<float> sc = channel_scales(a, C);
    out.assign(static_cast<size_t>(H) * W * C, 0.f);
    for (int h = 0; h < H; ++h)
        for (int w = 0; w < W; ++w)
            for (int c = 0; c < C; ++c) {
                const size_t idx = l.dwh ? (static_cast<size_t>(h) * W + w) * l.pitch + c
                                         : (static_cast<size_t>(c) * H + h) * l.pitch + w;
                out[(static_cast<size_t>(h) * W + w) * C + c] = load_elem(raw + idx * l.eb, a.dtype) * sc[static_cast<size_t>(c)];
            }
    return true;
}

}  // namespace condlane

#endif
