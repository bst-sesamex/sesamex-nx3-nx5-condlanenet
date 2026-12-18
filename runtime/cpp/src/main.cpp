// CondLaneNet (CULane) lane detection on C1200: NPU model + CPU dynamic-conv / lane decode.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include <opencv2/opencv.hpp>

#include "benchmark_timing.h"
#include "bsnn_model_load.h"
#include "lane_post.h"
#include "tensor_io.h"

using Clock = std::chrono::steady_clock;
static double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }
static double median(std::vector<double> v) { if (v.empty()) return 0; std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

static const int kNetW = 800, kNetH = 320;
static const int kHmH = 20, kHmW = 50;

struct Args {
    std::string image, list, model = "../../model/c1200/condlanenet-resnet18-lane-c1200", out = "./output/lanes.jpg";
    std::string out_dir, mlp, root;
    int crop[4] = {0, 270, 1640, 590};
    int bench = 0;
    float hm_thr = 0.5f;
    const char* engine = nullptr;
};

static std::string variant_of(const std::string& model_dir) {
    for (const char* v : {"condlanenet-resnet101-lane", "condlanenet-resnet34-lane", "condlanenet-resnet18-lane"})
        if (model_dir.find(v) != std::string::npos) return v;
    return "condlanenet-resnet18-lane";
}

static void pack_input(const cv::Mat& img, const Args& a, int pitch, std::vector<uint8_t>& buf) {
    cv::Rect roi(a.crop[0], a.crop[1], a.crop[2] - a.crop[0], a.crop[3] - a.crop[1]);
    roi &= cv::Rect(0, 0, img.cols, img.rows);
    cv::Mat net;
    cv::resize(img(roi), net, cv::Size(kNetW, kNetH), 0, 0, cv::INTER_LINEAR);  // BGR uint8, normalisation is inside the model
    for (int c = 0; c < 3; ++c)
        for (int y = 0; y < kNetH; ++y) {
            uint8_t* dst = &buf[(static_cast<size_t>(c) * kNetH + y) * pitch];
            const uint8_t* src = net.ptr<uint8_t>(y);
            for (int x = 0; x < kNetW; ++x) dst[x] = src[3 * x + c];
        }
}

static const bsnn_tensor_attr* find_out(const BSNN_MODEL& m, const char* name, int fallback_idx, int* idx_out) {
    const auto& attrs = m.GetOutputAttrs();
    for (size_t i = 0; i < attrs.size(); ++i)
        if (attrs[i].tensor_name && std::strcmp(attrs[i].tensor_name, name) == 0) { *idx_out = static_cast<int>(i); return &attrs[i]; }
    *idx_out = fallback_idx;
    return fallback_idx < static_cast<int>(attrs.size()) ? &attrs[static_cast<size_t>(fallback_idx)] : nullptr;
}

int main(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        auto next = [&]() -> const char* { return i + 1 < argc ? argv[++i] : ""; };
        if (bst_bsnn::parse_engine_cli(argc, argv, i, &a.engine)) continue;
        if (k == "-i") a.image = next();
        else if (k == "-m") a.model = next();
        else if (k == "-o") a.out = next();
        else if (k == "--list") a.list = next();
        else if (k == "--out-dir") a.out_dir = next();
        else if (k == "--mlp") a.mlp = next();
        else if (k == "--root") a.root = next();
        else if (k == "--bench") a.bench = std::atoi(next());
        else if (k == "--hm-thr") a.hm_thr = static_cast<float>(std::atof(next()));
        else if (k == "--crop") std::sscanf(next(), "%d,%d,%d,%d", &a.crop[0], &a.crop[1], &a.crop[2], &a.crop[3]);
        else if (k[0] != '-' && a.image.empty()) a.image = k;
        else if (k[0] != '-' && a.model.empty()) a.model = k;
    }
    BSNN_MODEL model(a.model, 1, bst_bsnn::resolve_target_engine(a.engine));
    if (!model.model_init_succ_) { std::cerr << "Error: model init failed\n"; return -1; }

    int i_hm, i_pr, i_mf;
    const bsnn_tensor_attr* ah = find_out(model, "hm", 0, &i_hm);
    const bsnn_tensor_attr* ap = find_out(model, "params", 1, &i_pr);
    const bsnn_tensor_attr* am = find_out(model, "mask_feat", 2, &i_mf);
    if (!ah || !ap || !am) { std::cerr << "Error: expected 3 outputs (hm, params, mask_feat)\n"; return -1; }
    condlane::Config cfg;
    cfg.hm_h = kHmH; cfg.hm_w = kHmW; cfg.hm_thr = a.hm_thr;
    // mask_feat size from the model: DWH dims [C,W,H], WHD dims [W,H,C]
    const bool mf_dwh = am->dorder == BSNN_TENSOR_DWH;
    cfg.mask_w = static_cast<int>(am->dims[mf_dwh ? 1 : 0]);
    cfg.mask_h = static_cast<int>(am->dims[mf_dwh ? 2 : 1]);
    cfg.down = kNetH / cfg.mask_h;
    const std::string variant = variant_of(a.model);
    std::string mlp_path = a.mlp.empty() ? "../data/" + variant + "_range_mlp.bin" : a.mlp;
    condlane::RangeMlp mlp;
    if (!mlp.load(mlp_path, cfg.mask_w)) { std::cerr << "Error: cannot load range MLP " << mlp_path << " (mask_w=" << cfg.mask_w << ")\n"; return -1; }
    std::printf("[Info] variant=%s mask_feat=%dx%d stride=%d hm_thr=%.2f\n", variant.c_str(), cfg.mask_w, cfg.mask_h, cfg.down, cfg.hm_thr);

    const auto& in_attr = model.GetInputAttrs()[0];
    const int pitch = std::max(static_cast<int>(in_attr.pitches[0]), kNetW);
    std::vector<uint8_t> input_buf(std::max<size_t>(in_attr.size, static_cast<size_t>(3) * kNetH * pitch), 0);

    std::vector<std::string> images;
    if (!a.list.empty()) {
        std::ifstream f(a.list);
        for (std::string line; std::getline(f, line);) if (!line.empty()) images.push_back(line);
    } else if (!a.image.empty()) images.push_back(a.image);
    if (images.empty()) { std::cerr << "Error: no input image (-i) or list (--list)\n"; return -1; }

    std::vector<double> t_pre, t_inf, t_post;
    std::vector<float> hm_f, pr_f, mf_f;
    for (const auto& path : images) {
        cv::Mat img = cv::imread(path);
        if (img.empty()) { std::cerr << "cannot read " << path << "\n"; continue; }
        const int reps = a.bench > 0 ? a.bench : 1;
        std::vector<condlane::Lane> lanes;
        for (int r = 0; r < reps; ++r) {
            auto t0 = Clock::now();
            pack_input(img, a, pitch, input_buf);
            t_pre.push_back(ms_since(t0));
            if (!model.Run(input_buf.data(), input_buf.size())) { std::cerr << "Error: inference failed\n"; return -1; }
            t_inf.push_back(static_cast<double>(model.LastInferUs()) / 1000.0);
            auto t1 = Clock::now();
            if (!condlane::decode_hwc(*ah, model.OutputVa(static_cast<size_t>(i_hm)), kHmH, kHmW, 1, hm_f) ||
                !condlane::decode_hwc(*ap, model.OutputVa(static_cast<size_t>(i_pr)), kHmH, kHmW, condlane::kParams, pr_f)) {
                std::cerr << "Error: output decode failed\n"; return -1;
            }
            const uint8_t* mraw = model.OutputVa(static_cast<size_t>(i_mf));
            const condlane::Layout ml = condlane::resolve_layout(*am, cfg.mask_h, cfg.mask_w, condlane::kFeatC);
            if (!ml.ok) return -1;
            if (ml.dwh && am->dtype == BSNN_TENSOR_UINT8) {  // fast path: keep uint8, fold the per-channel scale into the weights
                const std::vector<float> sc = condlane::channel_scales(*am, condlane::kFeatC);
                lanes = condlane::run<uint8_t>(hm_f.data(), pr_f.data(), mraw, ml.pitch, sc.data(), cfg, mlp);
            } else {
                if (!condlane::decode_hwc(*am, mraw, cfg.mask_h, cfg.mask_w, condlane::kFeatC, mf_f)) return -1;
                lanes = condlane::run<float>(hm_f.data(), pr_f.data(), mf_f.data(), condlane::kFeatC, nullptr, cfg, mlp);
            }
            t_post.push_back(ms_since(t1));
        }
        std::printf("%s: %zu lanes\n", path.c_str(), lanes.size());

        std::vector<std::vector<condlane::Pt>> img_lanes;
        for (auto& l : lanes) {
            std::vector<condlane::Pt> v;
            for (auto& p : l.pts) v.push_back(condlane::to_image(p, a.crop[0], a.crop[1], a.crop[2], a.crop[3]));
            img_lanes.push_back(std::move(v));
        }
        if (!a.out_dir.empty()) {  // CULane prediction text: `x y x y ...` per lane
            // name = path relative to --root, '/' -> '_', extension dropped (same naming as evaluator/culane_eval.py)
            std::string base = path;
            if (!a.root.empty() && base.compare(0, a.root.size(), a.root) == 0) base = base.substr(a.root.size());
            while (!base.empty() && base[0] == '/') base.erase(0, 1);
            base = base.substr(0, base.find_last_of('.'));
            std::replace(base.begin(), base.end(), '/', '_');
            std::ofstream f(a.out_dir + "/" + base + ".lines.txt");
            for (auto& l : img_lanes) {
                for (size_t k = 0; k < l.size(); ++k) { char b[64]; std::snprintf(b, sizeof b, "%.2f %.2f%s", l[k].x, l[k].y, k + 1 < l.size() ? " " : "\n"); f << b; }
            }
        } else {
            static const cv::Scalar colors[] = {{0, 255, 0}, {0, 128, 255}, {255, 128, 0}, {255, 0, 255}, {0, 255, 255}, {255, 255, 0}};
            for (size_t n = 0; n < img_lanes.size(); ++n) {
                std::vector<cv::Point> pts;
                for (auto& p : img_lanes[n]) pts.emplace_back(cvRound(p.x), cvRound(p.y));
                cv::polylines(img, pts, false, colors[n % 6], 5);
            }
            cv::imwrite(a.out, img);
        }
    }
    bst_benchmark::print_engine_inference_stats(model.engine_label(), static_cast<int64_t>(median(t_inf) * 1000.0));
    std::printf("-> median preprocess %.3f ms | npu run+wait %.3f ms | cpu post (decode+dyn-conv+lanes) %.3f ms | end-to-end %.3f ms\n",
                median(t_pre), median(t_inf), median(t_post), median(t_pre) + median(t_inf) + median(t_post));
    std::printf("SUCCESS\n");
    return 0;
}
