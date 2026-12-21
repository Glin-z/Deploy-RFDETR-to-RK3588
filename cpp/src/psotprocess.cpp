// ------------------------------------------------------------------------
// RF-DETR C++ Deployment
// Copyright (c) 2025 Roboflow. All Rights Reserved.
// Licensed under the Apache License, Version 2.0 [see LICENSE for details]
// ------------------------------------------------------------------------

#include "postprocess.h"

#include <algorithm>
#include <cmath>

namespace {

// COCO-91 category id -> name，与 src/rfdetr/assets/coco_classes.py 一致。
// 索引 0 与空洞 id 为空槽（训练时没有样本），因此为 nullptr。
const char* kClassNames[91] = {
    /*  0 */ nullptr,
    /*  1 */ "person",
    /*  2 */ "bicycle",
    /*  3 */ "car",
    /*  4 */ "motorcycle",
    /*  5 */ "airplane",
    /*  6 */ "bus",
    /*  7 */ "train",
    /*  8 */ "truck",
    /*  9 */ "boat",
    /* 10 */ "traffic light",
    /* 11 */ "fire hydrant",
    /* 12 */ nullptr,
    /* 13 */ "stop sign",
    /* 14 */ "parking meter",
    /* 15 */ "bench",
    /* 16 */ "bird",
    /* 17 */ "cat",
    /* 18 */ "dog",
    /* 19 */ "horse",
    /* 20 */ "sheep",
    /* 21 */ "cow",
    /* 22 */ "elephant",
    /* 23 */ "bear",
    /* 24 */ "zebra",
    /* 25 */ "giraffe",
    /* 26 */ nullptr,
    /* 27 */ "backpack",
    /* 28 */ "umbrella",
    /* 29 */ nullptr,
    /* 30 */ nullptr,
    /* 31 */ "handbag",
    /* 32 */ "tie",
    /* 33 */ "suitcase",
    /* 34 */ "frisbee",
    /* 35 */ "skis",
    /* 36 */ "snowboard",
    /* 37 */ "sports ball",
    /* 38 */ "kite",
    /* 39 */ "baseball bat",
    /* 40 */ "baseball glove",
    /* 41 */ "skateboard",
    /* 42 */ "surfboard",
    /* 43 */ "tennis racket",
    /* 44 */ "bottle",
    /* 45 */ nullptr,
    /* 46 */ "wine glass",
    /* 47 */ "cup",
    /* 48 */ "fork",
    /* 49 */ "knife",
    /* 50 */ "spoon",
    /* 51 */ "bowl",
    /* 52 */ "banana",
    /* 53 */ "apple",
    /* 54 */ "sandwich",
    /* 55 */ "orange",
    /* 56 */ "broccoli",
    /* 57 */ "carrot",
    /* 58 */ "hot dog",
    /* 59 */ "pizza",
    /* 60 */ "donut",
    /* 61 */ "cake",
    /* 62 */ "chair",
    /* 63 */ "couch",
    /* 64 */ "potted plant",
    /* 65 */ "bed",
    /* 66 */ nullptr,
    /* 67 */ "dining table",
    /* 68 */ nullptr,
    /* 69 */ nullptr,
    /* 70 */ "toilet",
    /* 71 */ nullptr,
    /* 72 */ "tv",
    /* 73 */ "laptop",
    /* 74 */ "mouse",
    /* 75 */ "remote",
    /* 76 */ "keyboard",
    /* 77 */ "cell phone",
    /* 78 */ "microwave",
    /* 79 */ "oven",
    /* 80 */ "toaster",
    /* 81 */ "sink",
    /* 82 */ "refrigerator",
    /* 83 */ nullptr,
    /* 84 */ "book",
    /* 85 */ "clock",
    /* 86 */ "vase",
    /* 87 */ "scissors",
    /* 88 */ "teddy bear",
    /* 89 */ "hair drier",
    /* 90 */ "toothbrush",
};

inline float sigmoid(float x) {
    // 数值稳定写法：避免 exp 溢出
    if (x >= 0.0f) {
        return 1.0f / (1.0f + std::exp(-x));
    }
    const float e = std::exp(x);
    return e / (1.0f + e);
}

struct Candidate {
    float score;
    int query;
    int class_id;
};

}  // namespace

const char* rfdetr_class_name(int class_id) {
    if (class_id < 0 || class_id >= 91) {
        return nullptr;
    }
    return kClassNames[class_id];
}

Postprocessor::Postprocessor(float conf_thresh, int max_det)
    : conf_threshold(conf_thresh), max_detections(max_det) {}

std::vector<Detection> Postprocessor::process(
    const float* logits,
    const float* boxes,
    int num_queries,
    int num_classes,
    int orig_w,
    int orig_h) {
    std::vector<Detection> detections;
    if (logits == nullptr || boxes == nullptr || num_queries <= 0 || num_classes <= 1) {
        return detections;
    }

    // 1) query x class 拉平后 sigmoid 过阈值（索引 0 是空槽，不是背景概率）。
    std::vector<Candidate> candidates;
    candidates.reserve(static_cast<size_t>(num_queries) * 4);
    for (int q = 0; q < num_queries; ++q) {
        const float* row = logits + static_cast<size_t>(q) * num_classes;
        for (int c = 1; c < num_classes; ++c) {
            const float score = sigmoid(row[c]);
            if (score < conf_threshold) {
                continue;
            }
            candidates.push_back(Candidate{score, q, c});
        }
    }

    // 2) 全局取 top-k（官方 RF-DETR 后处理不做 NMS）。
    const size_t keep = std::min(candidates.size(), static_cast<size_t>(max_detections));
    std::partial_sort(
        candidates.begin(),
        candidates.begin() + static_cast<std::ptrdiff_t>(keep),
        candidates.end(),
        [](const Candidate& a, const Candidate& b) { return a.score > b.score; });

    detections.reserve(keep);
    for (size_t i = 0; i < keep; ++i) {
        const Candidate& cand = candidates[i];
        const float* box = boxes + static_cast<size_t>(cand.query) * 4;
        // boxes 是归一化 cxcywh（相对整张原图，因为预处理是拉伸 resize）。
        const float cx = box[0] * static_cast<float>(orig_w);
        const float cy = box[1] * static_cast<float>(orig_h);
        const float w = box[2] * static_cast<float>(orig_w);
        const float h = box[3] * static_cast<float>(orig_h);

        Detection det;
        det.x1 = std::max(0.0f, cx - 0.5f * w);
        det.y1 = std::max(0.0f, cy - 0.5f * h);
        det.x2 = std::min(static_cast<float>(orig_w - 1), cx + 0.5f * w);
        det.y2 = std::min(static_cast<float>(orig_h - 1), cy + 0.5f * h);
        det.confidence = cand.score;
        det.class_id = cand.class_id;
        if (det.x2 > det.x1 && det.y2 > det.y1) {
            detections.push_back(det);
        }
    }

    return detections;
}
