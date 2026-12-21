// ------------------------------------------------------------------------
// RF-DETR C++ Deployment
// Copyright (c) 2025 Roboflow. All Rights Reserved.
// Licensed under the Apache License, Version 2.0 [see LICENSE for details]
// ------------------------------------------------------------------------

#pragma once
#include <opencv2/opencv.hpp>
#include <vector>

class Preprocessor {
public:
    Preprocessor(int input_w,
                 int input_h,
                 bool normalize_input = false,
                 bool nhwc_layout = false);

    /**
     * @brief 预处理单张图片：拉伸 resize -> BGR2RGB -> （可选归一化） -> NCHW/NHWC
     * @param image 输入 BGR 图像
     * @param output 输出 RGB float32 张量；NCHW 为 [1, 3, H, W]，NHWC 为 [1, H, W, 3]
     */
    void process(const cv::Mat& image, std::vector<float>& output);

private:
    int input_width;
    int input_height;
    bool normalize_input;
    bool nhwc_layout;

    // ImageNet normalization（0~255 尺度；仅 normalize_input=true 时使用）
    const float mean[3] = {123.675f, 116.28f, 103.53f};
    const float std[3] = {58.395f, 57.12f, 57.375f};
};
