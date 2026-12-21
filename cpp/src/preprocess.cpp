// ------------------------------------------------------------------------
// RF-DETR C++ Deployment
// Copyright (c) 2025 Roboflow. All Rights Reserved.
// Licensed under the Apache License, Version 2.0 [see LICENSE for details]
// ------------------------------------------------------------------------

#include "preprocess.h"

Preprocessor::Preprocessor(int input_w,
                           int input_h,
                           bool normalize_input,
                           bool nhwc_layout)
    : input_width(input_w),
      input_height(input_h),
      normalize_input(normalize_input),
      nhwc_layout(nhwc_layout) {}

void Preprocessor::process(const cv::Mat& image, std::vector<float>& output) {
    if (image.empty()) {
        return;
    }

    // RF-DETR 导出时是直接拉伸到方形输入（stretch），不做 letterbox。
    // 官方预处理：torchvision to_tensor -> resize((H, W)) -> normalize。
    cv::Mat resized;
    cv::resize(image, resized, cv::Size(input_width, input_height), 0, 0, cv::INTER_LINEAR);

    cv::Mat rgb;
    cv::cvtColor(resized, rgb, cv::COLOR_BGR2RGB);

    // 默认喂原始 0~255 像素：encoder 转换时 mean/std 已被编译进 rknn 模型内部。
    // 只有模型转换时没带 mean/std 才在 CPU 侧归一化（normalize_input=true）。
    //
    // 布局必须与 encoder 输入 attr 一致：带 3 通道 mean/std 转换出的模型输入是
    // NHWC（[1, H, W, 3]），按 NHWC 排数据；其余情况按 NCHW（[1, 3, H, W]）。
    output.resize(static_cast<size_t>(3) * input_height * input_width);
    const int plane = input_height * input_width;
    for (int h = 0; h < input_height; ++h) {
        const cv::Vec3b* row = rgb.ptr<cv::Vec3b>(h);
        for (int w = 0; w < input_width; ++w) {
            const size_t idx = static_cast<size_t>(h) * input_width + w;
            for (int c = 0; c < 3; ++c) {
                const float value = normalize_input
                    ? (static_cast<float>(row[w][c]) - mean[c]) / std[c]
                    : static_cast<float>(row[w][c]);
                output[nhwc_layout ? idx * 3 + static_cast<size_t>(c)
                                   : static_cast<size_t>(c) * plane + idx] = value;
            }
        }
    }
}
