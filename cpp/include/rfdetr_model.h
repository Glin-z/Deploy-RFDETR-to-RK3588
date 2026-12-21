// ------------------------------------------------------------------------
// RF-DETR C++ Deployment
// Copyright (c) 2025 Roboflow. All Rights Reserved.
// Licensed under the Apache License, Version 2.0 [see LICENSE for details]
// ------------------------------------------------------------------------

#pragma once
#include <string>
#include <vector>
#include "rknn_api.h"
#include "preprocess.h"
#include "postprocess.h"

/**
 * @brief 推理时间统计
 */
struct InferenceTime {
    double preprocess_ms;   // 预处理耗时
    double encoder_ms;      // Encoder (NPU) 耗时
    double decoder_ms;      // Decoder (FP16，GridSample 在 GPU) 耗时
    double postprocess_ms;  // 后处理耗时
    double total_ms;        // 总耗时

    double fps() const { return total_ms > 0.0 ? 1000.0 / total_ms : 0.0; }
};

/**
 * @brief RF-DETR 模型封装
 *
 * 管理 encoder (NPU INT8) 和 decoder (FP16) 两个 RKNN 模型。
 *
 * 注意：切分后的 encoder 输出 / decoder 输入通常是**多个**张量
 *      （RF-DETR Small 是 2 个），这里按 RKNN 的索引顺序原样透传。
 *      decoder 的输出顺序不做假设，按元素个数区分 boxes / logits，
 *      以免 ONNX -> RKNN 转换后输出顺序被调整。
 */
class RFDETRModel {
public:
    /**
     * @param encoder_path encoder_int8.rknn 路径
     * @param decoder_path decoder_fp16.rknn 路径
     * @param num_classes 类别数；-1 表示从 decoder logits 输出自动推断（推荐）
     * @param collect_perf 是否采集 RKNN 逐层性能（诊断用；会降低帧率）
     */
    RFDETRModel(const std::string& encoder_path,
                const std::string& decoder_path,
                int num_classes = -1,
                bool collect_perf = false);

    ~RFDETRModel();

    /**
     * @brief 推理单张图片
     * @param image 输入图像 (BGR)
     * @param detections 输出检测结果
     * @param timing 输出时间统计 (可选)
     * @return 是否成功
     */
    bool infer(const cv::Mat& image,
               std::vector<Detection>& detections,
               InferenceTime* timing = nullptr);

    // 获取模型信息（打印输入输出维度、类别数等）
    void print_model_info();

    // 模型是否初始化成功（加载/接口校验均通过）；失败时 infer() 会返回 false
    bool is_valid() const { return valid; }

private:
    // RKNN 上下文
    rknn_context encoder_ctx;
    rknn_context decoder_ctx;

    // 预处理/后处理
    Preprocessor* preprocessor;
    Postprocessor* postprocessor;

    // 模型参数
    int num_classes;      // -1 表示自动推断
    int num_queries;      // decoder 的 query 数（RF-DETR 固定 300）
    int input_width;
    int input_height;
    int encoder_input_channels;  // encoder 输入通道数（RF-DETR 为 3）
    bool encoder_input_nhwc;     // encoder 输入 attr 的布局：true=NHWC，false=NCHW
    bool valid;
    bool collect_perf;           // 是否采集 RKNN 逐层性能（RKNN_FLAG_COLLECT_PERF_MASK）
    bool encoder_perf_printed;   // encoder 逐层性能是否已打印（只打首次，避免刷屏）
    bool decoder_perf_printed;   // decoder 逐层性能是否已打印

    // 接口缓存
    std::vector<int64_t> encoder_output_elems;
    std::vector<int64_t> decoder_input_elems;

    // 中间 buffer
    std::vector<float> encoder_input;
    std::vector<std::vector<float>> encoder_outputs;  // 按 encoder 输出索引排列
    std::vector<float> decoder_logits;
    std::vector<float> decoder_boxes;

    // 初始化 RKNN 模型
    bool load_model(const std::string& model_path,
                    rknn_context& ctx,
                    const std::string& name);

    // 查询并缓存两个模型的接口信息，同时推断类别数
    bool query_interface();

    // 运行 encoder
    bool run_encoder(const std::vector<float>& input, double& time_ms);

    // 运行 decoder（结果拷贝到成员 buffer 后立即释放，避免逐帧泄漏）
    bool run_decoder(double& time_ms);

    // 打印 RKNN 逐层性能（Target 列可区分 NPU / CPU / GPU）与 run 总时长。
    // 仅在 collect_perf 为 true 时有效，且须在 rknn_outputs_get 之后、release 之前调用。
    void print_perf(const std::string& name, rknn_context ctx);
};
