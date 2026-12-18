// CondLaneNet (CULane) CPU post-processing: seeds -> dynamic 1x1 conv -> range MLP -> lane points.
// Mirrors upstream aliyun/conditional-lane-detection CondLaneHead.forward_test + CondLanePostProcessor
// (commit c57b242) for head_layers=1. Standard C++ only (no OpenCV / BSNN dependency).
#ifndef CONDLANE_LANE_POST_H
#define CONDLANE_LANE_POST_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace condlane {

constexpr int kFeatC = 64;        // mask_feat channels
constexpr int kParams = 134;      // params channels: [mask: 66 w + 1 b][reg: 66 w + 1 b]
constexpr int kRegOff = 67;
constexpr float kBiasShift = -2.19f;  // upstream parse_dynamic_params: bias -= 2.19 (mask AND reg head)

struct Pt { float x, y; };
struct Seed { int x, y; float score; };
struct Lane { std::vector<Pt> pts; float score; Seed seed; };

struct Config {
    int hm_h = 20, hm_w = 50;      // heatmap size (stride 16)
    int mask_h = 40, mask_w = 100; // mask_feat size (stride 8 for R18/R34, 4 for R101)
    int down = 8;                  // mask_feat stride in network pixels
    float hm_thr = 0.5f;           // upstream test default
    float nms_thr = 4.0f;          // CULane configs
};

// Range MLP weights: Conv1d(mask_w -> 64, k=1) + ReLU + Conv1d(64 -> 2, k=1). File: float32 LE,
// w0[64*mask_w], b0[64], w1[2*64], b1[2].
struct RangeMlp {
    int in_ch = 0;
    std::vector<float> w0, b0, w1, b1;
    bool load(const std::string& path, int mask_w) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        in_ch = mask_w;
        w0.resize(64 * mask_w); b0.resize(64); w1.resize(2 * 64); b1.resize(2);
        for (auto* v : {&w0, &b0, &w1, &b1}) f.read(reinterpret_cast<char*>(v->data()), v->size() * sizeof(float));
        return static_cast<bool>(f) && f.peek() == std::ifstream::traits_type::eof();
    }
};

// 3x3 max-pool NMS on the (clamped) heatmap, threshold, row-major order (same as np.where upstream).
inline std::vector<Seed> pick_seeds(const float* hm, const Config& c) {
    std::vector<Seed> out;
    auto at = [&](int y, int x) { return std::min(std::max(hm[y * c.hm_w + x], 1e-4f), 1.0f - 1e-4f); };
    for (int y = 0; y < c.hm_h; ++y)
        for (int x = 0; x < c.hm_w; ++x) {
            float v = at(y, x), m = -INFINITY;
            for (int dy = -1; dy <= 1; ++dy)
                for (int dx = -1; dx <= 1; ++dx) {
                    int yy = y + dy, xx = x + dx;
                    if (yy >= 0 && yy < c.hm_h && xx >= 0 && xx < c.hm_w) m = std::max(m, at(yy, xx));
                }
            if (v == m && v > c.hm_thr) out.push_back({x, y, v});
        }
    return out;
}

// Upstream nms_seeds_tiny: first group with any member within nms_thr; keeps the LAST member of each group
// (upstream's choose_highest_score never updates its running best, so it is not the highest score).
inline std::vector<Seed> nms_seeds(const std::vector<Seed>& s, float thr) {
    std::vector<std::vector<int>> groups;
    for (int i = 0; i < static_cast<int>(s.size()); ++i) {
        int found = -1;
        for (size_t g = 0; g < groups.size() && found < 0; ++g)
            for (int j : groups[g])
                if (std::sqrt(float((s[i].x - s[j].x) * (s[i].x - s[j].x) + (s[i].y - s[j].y) * (s[i].y - s[j].y))) <= thr) { found = static_cast<int>(g); break; }
        if (found < 0) groups.push_back({i}); else groups[found].push_back(i);
    }
    std::vector<Seed> out;
    for (auto& g : groups) out.push_back(s[g.back()]);
    return out;
}

template <typename T> inline float to_f(T v) { return static_cast<float>(v); }

// logits[N][H*W] for one head (off = 0 mask, kRegOff reg). feat: HWC (pitch elements per pixel), per-channel scale.
// params: float [hm_h*hm_w][kParams] (already dequantized).
template <typename T>
inline void dyn_conv(const float* params, const T* feat, int pitch, const float* scale, const Config& c,
                     const std::vector<Seed>& seeds, int off, std::vector<float>& out) {
    const int HW = c.mask_h * c.mask_w;
    out.assign(seeds.size() * HW, 0.f);
    for (size_t n = 0; n < seeds.size(); ++n) {
        const float* p = params + (seeds[n].y * c.hm_w + seeds[n].x) * kParams + off;
        float w[kFeatC];
        for (int k = 0; k < kFeatC; ++k) w[k] = p[2 + k] * (scale ? scale[k] : 1.f);  // fold dequant scale into weights
        const float wx = p[0] / c.mask_w, wy = p[1] / c.mask_w, b = p[2 + kFeatC] + kBiasShift;  // upstream divides BOTH coords by W
        float* o = out.data() + n * HW;
        for (int y = 0; y < c.mask_h; ++y) {
            const float base = b + wy * y;
            for (int x = 0; x < c.mask_w; ++x) {
                const T* f = feat + (static_cast<size_t>(y) * c.mask_w + x) * pitch;
                float acc = base + wx * x;
                for (int k = 0; k < kFeatC; ++k) acc += w[k] * to_f(f[k]);
                o[y * c.mask_w + x] = acc;
            }
        }
    }
}

// Range classifier on masks[N][H][W] -> valid[N][H] (argmax over the 2 MLP outputs).
inline void range_valid(const std::vector<float>& masks, size_t n_ins, const Config& c, const RangeMlp& m, std::vector<uint8_t>& valid) {
    valid.assign(n_ins * c.mask_h, 0);
    std::vector<float> hid(64);
    for (size_t n = 0; n < n_ins; ++n)
        for (int h = 0; h < c.mask_h; ++h) {
            const float* row = masks.data() + (n * c.mask_h + h) * c.mask_w;
            for (int o = 0; o < 64; ++o) {
                float a = m.b0[o];
                const float* w = &m.w0[o * c.mask_w];
                for (int x = 0; x < c.mask_w; ++x) a += w[x] * row[x];
                hid[o] = a > 0.f ? a : 0.f;
            }
            float r0 = m.b1[0], r1 = m.b1[1];
            for (int o = 0; o < 64; ++o) { r0 += m.w1[o] * hid[o]; r1 += m.w1[64 + o] * hid[o]; }
            valid[n * c.mask_h + h] = r1 > r0 ? 1 : 0;  // np.argmax on ties -> 0
        }
}

// Full CPU part. hm: float [hm_h*hm_w] probabilities (sigmoid already applied on NPU).
// params: float [hm_h*hm_w*134]; mask_feat: HWC raw (uint8/int8/float) with per-channel scale (nullptr for float).
// Returns lanes in network-input pixels (800x320 crop space).
template <typename T>
inline std::vector<Lane> run(const float* hm, const float* params, const T* mask_feat, int pitch, const float* scale,
                             const Config& c, const RangeMlp& mlp) {
    std::vector<Lane> lanes;
    auto seeds = nms_seeds(pick_seeds(hm, c), c.nms_thr);
    if (seeds.empty()) return lanes;
    std::vector<float> masks, regs;
    dyn_conv(params, mask_feat, pitch, scale, c, seeds, 0, masks);
    dyn_conv(params, mask_feat, pitch, scale, c, seeds, kRegOff, regs);
    std::vector<uint8_t> valid;
    range_valid(masks, seeds.size(), c, mlp, valid);
    const int H = c.mask_h, W = c.mask_w;
    for (size_t n = 0; n < seeds.size(); ++n) {
        int first = -1, last = -1;
        for (int h = 0; h < H; ++h) if (valid[n * H + h]) { if (first < 0) first = h; last = h; }
        if (first < 0) continue;
        const int y0 = std::max(0, first - 1), y1 = std::min(H - 1, last + 1);
        if (y1 - y0 + 1 < 2) continue;
        Lane l; l.seed = seeds[n]; l.score = seeds[n].score;
        for (int h = y0; h <= y1; ++h) {
            const float* row = masks.data() + (n * H + h) * W;
            float mx = row[0];
            for (int x = 1; x < W; ++x) mx = std::max(mx, row[x]);
            float sum = 0.f, ex = 0.f;
            for (int x = 0; x < W; ++x) { float e = std::exp(row[x] - mx); sum += e; ex += e * x; }
            const int col = static_cast<int>(ex / sum);  // truncation, as upstream astype(int32)
            const float reg = regs[(n * H + h) * W + std::min(col, W - 1)];
            l.pts.push_back({(col + reg) * c.down, static_cast<float>(h) * c.down});
        }
        lanes.push_back(std::move(l));
    }
    return lanes;
}

// Network pixel -> original image (crop box l,t,r,b; network size nw x nh).
inline Pt to_image(Pt p, int crop_l, int crop_t, int crop_r, int crop_b, int nw = 800, int nh = 320) {
    return {p.x * (crop_r - crop_l) / nw + crop_l, p.y * (crop_b - crop_t) / nh + crop_t};
}

}  // namespace condlane

#endif
