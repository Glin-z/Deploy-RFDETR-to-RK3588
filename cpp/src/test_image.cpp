// ------------------------------------------------------------------------
// RF-DETR C++ Deployment
// Copyright (c) 2025 Roboflow. All Rights Reserved.
// Licensed under the Apache License, Version 2.0 [see LICENSE for details]
// ------------------------------------------------------------------------

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>
#include <opencv2/opencv.hpp>
#include "rfdetr_model.h"

namespace {

std::string label_for(const Detection& det) {
    const char* name = rfdetr_class_name(det.class_id);
    std::string label = name ? std::string(name) : ("class_" + std::to_string(det.class_id));
    char score[16];
    snprintf(score, sizeof(score), " %.2f", det.confidence);
    return label + score;
}

void draw_detections(cv::Mat& image, const std::vector<Detection>& dets) {
    for (const auto& det : dets) {
        cv::rectangle(image,
                      cv::Point(static_cast<int>(det.x1), static_cast<int>(det.y1)),
                      cv::Point(static_cast<int>(det.x2), static_cast<int>(det.y2)),
                      cv::Scalar(0, 255, 0), 2);
        cv::putText(image, label_for(det),
                    cv::Point(static_cast<int>(det.x1),
                              std::max(12, static_cast<int>(det.y1) - 5)),
                    cv::FONT_HERSHEY_SIMPLEX, 0.5,
                    cv::Scalar(0, 255, 0), 2);
    }
}

void print_usage(const char* prog) {
    std::cout << "Usage: " << prog
              << " <encoder.rknn> <decoder.rknn> <image.jpg> [--warmup N] [--repeat N] [--perf]\n"
              << "  --warmup N  预热帧数（不计入统计，默认 0；--repeat>1 或 --perf 时自动至少 1）\n"
              << "  --repeat N  统计帧数（默认 1；输出每阶段与总耗时的均值/中位数/最小/最大及 FPS）\n"
              << "  --perf      打印 RKNN 逐层性能（Target 列可区分 NPU/CPU/GPU）；会拖慢推理，\n"
              << "              只做诊断，测 FPS 时不要加\n"
              << "  环境变量 RFDETR_NPU_CORE_MASK=auto|0|0_1|0_1_2 可覆盖 NPU 核掩码\n"
              << "  （默认 encoder=0_1_2，decoder=auto）\n";
}

double average_of(const std::vector<double>& values) {
    if (values.empty()) {
        return 0.0;
    }
    double sum = 0.0;
    for (double v : values) {
        sum += v;
    }
    return sum / static_cast<double>(values.size());
}

double median_of(std::vector<double> values) {
    if (values.empty()) {
        return 0.0;
    }
    std::sort(values.begin(), values.end());
    const size_t n = values.size();
    if (n % 2 == 1) {
        return values[n / 2];
    }
    return 0.5 * (values[n / 2 - 1] + values[n / 2]);
}

std::vector<double> collect(const std::vector<InferenceTime>& samples,
                            double InferenceTime::*field) {
    std::vector<double> values;
    values.reserve(samples.size());
    for (const auto& sample : samples) {
        values.push_back(sample.*field);
    }
    return values;
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<std::string> positional;
    int warmup = 0;
    int repeat = 1;
    bool collect_perf = false;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--warmup" || arg == "--repeat") {
            if (i + 1 >= argc) {
                std::cerr << "[错误] " << arg << " 需要一个整数参数" << std::endl;
                print_usage(argv[0]);
                return -1;
            }
            const int value = std::atoi(argv[++i]);
            if (arg == "--warmup") {
                warmup = value;
            } else {
                repeat = value;
            }
        } else if (arg == "--perf") {
            collect_perf = true;
        } else if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        } else if (!arg.empty() && arg[0] == '-') {
            std::cerr << "[错误] 未知参数: " << arg << std::endl;
            print_usage(argv[0]);
            return -1;
        } else {
            positional.push_back(arg);
        }
    }

    if (positional.size() != 3) {
        print_usage(argv[0]);
        return -1;
    }
    if (warmup < 0) {
        warmup = 0;
    }
    if (repeat < 1) {
        repeat = 1;
    }
    // 多帧统计或开启 --perf 时，至少预热 1 帧，避免首帧冷启动/性能采集开销污染统计。
    bool auto_warmup = false;
    if (warmup == 0 && (repeat > 1 || collect_perf)) {
        warmup = 1;
        auto_warmup = true;
    }

    const std::string encoder_path = positional[0];
    const std::string decoder_path = positional[1];
    const std::string image_path = positional[2];

    cv::Mat image = cv::imread(image_path);
    if (image.empty()) {
        std::cerr << "[错误] 无法读取图片: " << image_path << std::endl;
        return -1;
    }
    std::cout << "Image size: " << image.cols << "x" << image.rows << std::endl;

    // num_classes 传 -1：从 decoder 的 logits 输出自动推断（COCO-91 应为 91）。
    RFDETRModel model(encoder_path, decoder_path, -1, collect_perf);

    std::vector<Detection> detections;
    InferenceTime cold_timing{};
    bool have_cold = false;

    // 预热帧：首帧包含 NPU/GPU 调频爬坡（DVFS）、OpenCL/内核初始化等一次性开销。
    for (int i = 0; i < warmup; ++i) {
        InferenceTime timing{};
        if (!model.infer(image, detections, &timing)) {
            std::cerr << "[错误] 推理失败" << std::endl;
            // 运行库在算子不支持等错误之后内部状态可能不完整，栈上 model 的析构
            // （rknn_destroy）会二次 segfault，把真正的报错信息淹没。这里直接退出，
            // 保证用户能看到上面的第一条错误。
            std::exit(EXIT_FAILURE);
        }
        if (!have_cold) {
            cold_timing = timing;
            have_cold = true;
        }
    }

    // 统计帧
    std::vector<InferenceTime> samples;
    samples.reserve(static_cast<size_t>(repeat));
    for (int i = 0; i < repeat; ++i) {
        InferenceTime timing{};
        if (!model.infer(image, detections, &timing)) {
            std::cerr << "[错误] 推理失败" << std::endl;
            std::exit(EXIT_FAILURE);
        }
        samples.push_back(timing);
    }

    std::cout << "\n========== Detections (" << detections.size() << ") ==========" << std::endl;
    for (size_t i = 0; i < detections.size(); ++i) {
        const Detection& det = detections[i];
        const char* name = rfdetr_class_name(det.class_id);
        std::cout << "[" << i << "] " << (name ? name : "class_") << " id=" << det.class_id
                  << " conf=" << det.confidence
                  << " box=[" << det.x1 << ", " << det.y1 << ", "
                  << det.x2 << ", " << det.y2 << "]" << std::endl;
    }

    std::cout << "\n========== Timing ==========" << std::endl;
    if (repeat == 1 && !have_cold) {
        // 单帧模式：保持原有输出格式
        const InferenceTime& t = samples.front();
        std::cout << "  Preprocess:  " << t.preprocess_ms << " ms" << std::endl;
        std::cout << "  Encoder:     " << t.encoder_ms << " ms (NPU INT8)" << std::endl;
        std::cout << "  Decoder:     " << t.decoder_ms << " ms (FP16, GridSample=GPU)" << std::endl;
        std::cout << "  Postprocess: " << t.postprocess_ms << " ms" << std::endl;
        std::cout << "  Total:       " << t.total_ms << " ms ("
                  << t.fps() << " FPS)" << std::endl;
        std::cout << "  [提示] 单帧计时包含冷启动开销（NPU/GPU 调频爬坡、首次初始化）。"
                     "测稳态性能请加: --warmup 10 --repeat 50" << std::endl;
    } else {
        std::cout << "  warmup=" << warmup << " (" << (auto_warmup ? "自动" : "指定")
                  << "), repeat=" << repeat << std::endl;
        if (have_cold) {
            std::cout << "  Cold first frame: " << cold_timing.total_ms << " ms"
                      << " (preprocess " << cold_timing.preprocess_ms
                      << ", encoder " << cold_timing.encoder_ms
                      << ", decoder " << cold_timing.decoder_ms
                      << ", postprocess " << cold_timing.postprocess_ms << ")" << std::endl;
        }
        const std::vector<double> pre = collect(samples, &InferenceTime::preprocess_ms);
        const std::vector<double> enc = collect(samples, &InferenceTime::encoder_ms);
        const std::vector<double> dec = collect(samples, &InferenceTime::decoder_ms);
        const std::vector<double> post = collect(samples, &InferenceTime::postprocess_ms);
        const std::vector<double> tot = collect(samples, &InferenceTime::total_ms);
        const auto minmax = std::minmax_element(tot.begin(), tot.end());
        const double avg_total = average_of(tot);
        const double med_total = median_of(tot);

        std::cout << "  Preprocess:  avg " << average_of(pre) << " ms | median "
                  << median_of(pre) << " ms" << std::endl;
        std::cout << "  Encoder:     avg " << average_of(enc) << " ms | median "
                  << median_of(enc) << " ms (NPU INT8)" << std::endl;
        std::cout << "  Decoder:     avg " << average_of(dec) << " ms | median "
                  << median_of(dec) << " ms (FP16, GridSample=GPU)" << std::endl;
        std::cout << "  Postprocess: avg " << average_of(post) << " ms | median "
                  << median_of(post) << " ms" << std::endl;
        std::cout << "  Total:       avg " << avg_total << " ms | median " << med_total
                  << " ms | min " << *minmax.first << " ms | max " << *minmax.second
                  << " ms" << std::endl;
        std::cout << "  FPS:         " << (avg_total > 0.0 ? 1000.0 / avg_total : 0.0)
                  << " (avg), " << (med_total > 0.0 ? 1000.0 / med_total : 0.0)
                  << " (median) -- 不含模型加载/首帧初始化" << std::endl;
        if (collect_perf) {
            std::cout << "  [注意] 开启 --perf 后 RKNN 会采集逐层数据，计时偏大；"
                         "测 FPS 请去掉 --perf" << std::endl;
        }
    }

    draw_detections(image, detections);
    if (cv::imwrite("result.jpg", image)) {
        std::cout << "\n结果已保存到: result.jpg" << std::endl;
    } else {
        std::cerr << "[警告] 保存 result.jpg 失败" << std::endl;
    }

    return 0;
}
