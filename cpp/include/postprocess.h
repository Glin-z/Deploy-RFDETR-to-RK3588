// ------------------------------------------------------------------------
// RF-DETR C++ Deployment
// Copyright (c) 2025 Roboflow. All Rights Reserved.
// Licensed under the Apache License, Version 2.0 [see LICENSE for details]
// ------------------------------------------------------------------------

#pragma once
#include <vector>
#include <string>

struct Detection {
    float x1, y1, x2, y2;  // 边界框坐标（原图像素，xyxy）
    float confidence;      // 置信度（已过 sigmoid）
    int class_id;          // 类别 ID（COCO-91 的 category id）
};

class Postprocessor {
public:
    Postprocessor(float conf_thresh = 0.3f, int max_detections = 300);

    /**
     * @brief 处理 decoder 输出
     * @param logits [num_queries, num_classes] 分类 logits（未过 sigmoid）
     * @param boxes [num_queries, 4] 归一化边界框 (cx, cy, w, h)
     * @param num_queries decoder 输出的 query 数量 (通常 300)
     * @param num_classes 类别数（COCO-91 为 91）
     * @param orig_w 原始图像宽度
     * @param orig_h 原始图像高度
     * @return 检测结果列表（按置信度降序）
     */
    std::vector<Detection> process(
        const float* logits,
        const float* boxes,
        int num_queries,
        int num_classes,
        int orig_w,
        int orig_h
    );

private:
    float conf_threshold;
    int max_detections;
};
