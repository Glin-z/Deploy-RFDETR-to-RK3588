// ------------------------------------------------------------------------
// RF-DETR C++ Deployment
// Copyright (c) 2025 Roboflow. All Rights Reserved.
// Licensed under the Apache License, Version 2.0 [see LICENSE for details]
// ------------------------------------------------------------------------

#include "rfdetr_model.h"

#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <vector>

#include "timer.h"

namespace {

const char* fmt_name(rknn_tensor_format fmt) {
    switch (fmt) {
        case RKNN_TENSOR_NCHW: return "NCHW";
        case RKNN_TENSOR_NHWC: return "NHWC";
        case RKNN_TENSOR_NC1HWC2: return "NC1HWC2";
        case RKNN_TENSOR_UNDEFINED: return "UNDEFINED";
        default: return "OTHER";
    }
}

const char* type_name(rknn_tensor_type type) {
    switch (type) {
        case RKNN_TENSOR_FLOAT32: return "FLOAT32";
        case RKNN_TENSOR_FLOAT16: return "FLOAT16";
        case RKNN_TENSOR_INT8: return "INT8";
        case RKNN_TENSOR_UINT8: return "UINT8";
        case RKNN_TENSOR_INT32: return "INT32";
        default: return "OTHER";
    }
}

int64_t tensor_elements(const rknn_tensor_attr& attr) {
    int64_t n = 1;
    for (uint32_t i = 0; i < attr.n_dims; ++i) {
        n *= static_cast<int64_t>(attr.dims[i]);
    }
    return n;
}

// 从 attr.dims 中取出 H/W。4 维输入必须结合 attr.fmt 判断：
//   NCHW -> [N, C, H, W]；NHWC -> [N, H, W, C]（带 mean/std 转换的 encoder 输入通常是 NHWC）。
// 5 维 NC1HWC2 -> [N, C1, H, W, C2]。
void extract_hw(const rknn_tensor_attr& attr, int& height, int& width) {
    height = 0;
    width = 0;
    if (attr.n_dims == 4) {
        if (attr.fmt == RKNN_TENSOR_NHWC) {
            height = static_cast<int>(attr.dims[1]);
            width = static_cast<int>(attr.dims[2]);
        } else {
            height = static_cast<int>(attr.dims[2]);
            width = static_cast<int>(attr.dims[3]);
        }
    } else if (attr.n_dims == 5) {
        height = static_cast<int>(attr.dims[2]);
        width = static_cast<int>(attr.dims[3]);
    }
}

// 从 attr.dims 中取出通道数（同样依赖 fmt 区分 NCHW/NHWC）。
void extract_channels(const rknn_tensor_attr& attr, int& channels) {
    channels = 0;
    if (attr.n_dims == 4) {
        channels = static_cast<int>(attr.fmt == RKNN_TENSOR_NHWC ? attr.dims[3]
                                                                 : attr.dims[1]);
    } else if (attr.n_dims == 5) {
        channels = static_cast<int>(attr.dims[1] * attr.dims[4]);
    }
}

void print_one_attr(const char* kind, uint32_t idx, const rknn_tensor_attr& attr) {
    std::cout << kind << "[" << idx << "]: \"" << attr.name << "\" dims=[";
    for (uint32_t i = 0; i < attr.n_dims; ++i) {
        std::cout << attr.dims[i] << (i + 1 < attr.n_dims ? ", " : "");
    }
    std::cout << "] fmt=" << fmt_name(attr.fmt)
              << " type=" << type_name(attr.type)
              << " size=" << attr.size << " bytes" << std::endl;
}

}  // namespace

RFDETRModel::RFDETRModel(const std::string& encoder_path,
                         const std::string& decoder_path,
                         int num_classes,
                         bool collect_perf)
    : encoder_ctx(0),
      decoder_ctx(0),
      preprocessor(nullptr),
      postprocessor(nullptr),
      num_classes(num_classes),
      num_queries(300),
      input_width(512),
      input_height(512),
      encoder_input_channels(3),
      encoder_input_nhwc(false),
      valid(false),
      collect_perf(collect_perf),
      encoder_perf_printed(false),
      decoder_perf_printed(false) {
    if (!load_model(encoder_path, encoder_ctx, "Encoder")) {
        return;
    }
    if (!load_model(decoder_path, decoder_ctx, "Decoder")) {
        return;
    }
    if (!query_interface()) {
        return;
    }

    preprocessor = new Preprocessor(input_width, input_height, false, encoder_input_nhwc);
    postprocessor = new Postprocessor(0.3f, 300);
    valid = true;

    if (collect_perf) {
        std::cout << "[提示] 已开启逐层性能采集（RKNN_FLAG_COLLECT_PERF_MASK）：会降低帧率，"
                     "只用于诊断，测 FPS 时请去掉 --perf" << std::endl;
    }
    print_model_info();
}

RFDETRModel::~RFDETRModel() {
    delete preprocessor;
    delete postprocessor;
    if (encoder_ctx != 0) {
        rknn_destroy(encoder_ctx);
        encoder_ctx = 0;
    }
    if (decoder_ctx != 0) {
        rknn_destroy(decoder_ctx);
        decoder_ctx = 0;
    }
}

bool RFDETRModel::load_model(const std::string& model_path,
                             rknn_context& ctx,
                             const std::string& name) {
    std::ifstream file(model_path, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        std::cerr << "[错误] 无法打开模型文件: " << model_path << std::endl;
        return false;
    }

    const std::streamsize size = file.tellg();
    file.seekg(0, std::ios::beg);
    if (size <= 0) {
        std::cerr << "[错误] 模型文件为空: " << model_path << std::endl;
        return false;
    }

    std::vector<uint8_t> model_data(static_cast<size_t>(size));
    if (!file.read(reinterpret_cast<char*>(model_data.data()), size)) {
        std::cerr << "[错误] 读取模型失败: " << model_path << std::endl;
        return false;
    }

    // --perf 诊断：带 RKNN_FLAG_COLLECT_PERF_MASK 初始化，之后可用 RKNN_QUERY_PERF_DETAIL
    // 查询逐层耗时。若 runtime/模型不支持该 flag，退回普通初始化，不影响正常推理。
    uint32_t init_flags = collect_perf ? RKNN_FLAG_COLLECT_PERF_MASK : 0u;
    int ret = rknn_init(&ctx, model_data.data(),
                        static_cast<uint32_t>(model_data.size()), init_flags, nullptr);
    if (ret != RKNN_SUCC && init_flags != 0u) {
        std::cerr << "[警告] " << name << " 带 RKNN_FLAG_COLLECT_PERF_MASK 初始化失败 ret=" << ret
                  << "，改用普通初始化（本次 --perf 不可用）" << std::endl;
        init_flags = 0u;
        ret = rknn_init(&ctx, model_data.data(),
                        static_cast<uint32_t>(model_data.size()), 0u, nullptr);
    }
    if (ret != RKNN_SUCC) {
        std::cerr << "[错误] rknn_init failed for " << model_path
                  << " ret=" << ret << std::endl;
        ctx = 0;
        return false;
    }

    std::cout << "[OK] " << name << " loaded: " << model_path << std::endl;

    // NPU 多核：RK3588 有 3 个 NPU 核，默认 RKNN_NPU_CORE_AUTO。encoder 计算量大，
    // 显式用满 3 核通常更快；decoder 较小且部分算子在 GPU，默认保持 auto。
    // 可用环境变量 RFDETR_NPU_CORE_MASK=auto|0|0_1|0_1_2 覆盖（便于 A/B 对比）。
    std::string core_mask = (name == "Encoder") ? "0_1_2" : "auto";
    const char* env_core_mask = std::getenv("RFDETR_NPU_CORE_MASK");
    if (env_core_mask != nullptr && env_core_mask[0] != '\0') {
        core_mask = env_core_mask;
    }
    if (core_mask != "auto") {
        rknn_core_mask mask = RKNN_NPU_CORE_0_1_2;
        bool known = true;
        if (core_mask == "0") {
            mask = RKNN_NPU_CORE_0;
        } else if (core_mask == "1") {
            mask = RKNN_NPU_CORE_1;
        } else if (core_mask == "2") {
            mask = RKNN_NPU_CORE_2;
        } else if (core_mask == "0_1") {
            mask = RKNN_NPU_CORE_0_1;
        } else if (core_mask == "0_1_2") {
            mask = RKNN_NPU_CORE_0_1_2;
        } else {
            known = false;
        }
        if (!known) {
            std::cerr << "[警告] 未知 RFDETR_NPU_CORE_MASK=" << core_mask
                      << "，保持默认核心（auto）" << std::endl;
        } else {
            const int mret = rknn_set_core_mask(ctx, mask);
            if (mret == RKNN_SUCC) {
                std::cout << "[OK] " << name << " NPU core mask: " << core_mask << std::endl;
            } else {
                std::cerr << "[警告] " << name << " rknn_set_core_mask(" << core_mask
                          << ") 失败 ret=" << mret << "，保持默认核心" << std::endl;
            }
        }
    }
    return true;
}

bool RFDETRModel::query_interface() {
    rknn_input_output_num enc_io{};
    if (rknn_query(encoder_ctx, RKNN_QUERY_IN_OUT_NUM, &enc_io, sizeof(enc_io)) != RKNN_SUCC) {
        std::cerr << "[错误] 查询 encoder 输入输出数量失败" << std::endl;
        return false;
    }
    rknn_input_output_num dec_io{};
    if (rknn_query(decoder_ctx, RKNN_QUERY_IN_OUT_NUM, &dec_io, sizeof(dec_io)) != RKNN_SUCC) {
        std::cerr << "[错误] 查询 decoder 输入输出数量失败" << std::endl;
        return false;
    }

    // encoder 输入尺寸（用于预处理）
    for (uint32_t i = 0; i < enc_io.n_input; ++i) {
        rknn_tensor_attr attr{};
        attr.index = i;
        if (rknn_query(encoder_ctx, RKNN_QUERY_INPUT_ATTR, &attr, sizeof(attr)) != RKNN_SUCC) {
            continue;
        }
        int h = 0;
        int w = 0;
        extract_hw(attr, h, w);
        if (h > 0 && w > 0) {
            input_height = h;
            input_width = w;
            encoder_input_nhwc = (attr.fmt == RKNN_TENSOR_NHWC);
            int c = 0;
            extract_channels(attr, c);
            if (c > 0) {
                encoder_input_channels = c;
            }
        }
    }

    if (encoder_input_channels != 3) {
        std::cerr << "[错误] encoder 输入通道数为 " << encoder_input_channels
                  << "，本工程只支持 3 通道 RGB 输入" << std::endl;
        return false;
    }

    // encoder 输出元素个数，按索引排列
    encoder_output_elems.clear();
    for (uint32_t i = 0; i < enc_io.n_output; ++i) {
        rknn_tensor_attr attr{};
        attr.index = i;
        if (rknn_query(encoder_ctx, RKNN_QUERY_OUTPUT_ATTR, &attr, sizeof(attr)) != RKNN_SUCC) {
            std::cerr << "[错误] 查询 encoder 输出属性失败 (index=" << i << ")" << std::endl;
            return false;
        }
        encoder_output_elems.push_back(tensor_elements(attr));
    }

    // decoder 输入元素个数
    decoder_input_elems.clear();
    for (uint32_t i = 0; i < dec_io.n_input; ++i) {
        rknn_tensor_attr attr{};
        attr.index = i;
        if (rknn_query(decoder_ctx, RKNN_QUERY_INPUT_ATTR, &attr, sizeof(attr)) != RKNN_SUCC) {
            std::cerr << "[错误] 查询 decoder 输入属性失败 (index=" << i << ")" << std::endl;
            return false;
        }
        decoder_input_elems.push_back(tensor_elements(attr));
    }

    if (encoder_output_elems.size() != decoder_input_elems.size()) {
        std::cerr << "[错误] encoder 输出数 (" << encoder_output_elems.size()
                  << ") 与 decoder 输入数 (" << decoder_input_elems.size()
                  << ") 不匹配，请确认两个 rknn 由同一对 encoder.onnx/decoder.onnx 转换" << std::endl;
        return false;
    }
    for (size_t i = 0; i < encoder_output_elems.size(); ++i) {
        if (encoder_output_elems[i] != decoder_input_elems[i]) {
            std::cerr << "[错误] encoder 输出[" << i << "] 元素数 ("
                      << encoder_output_elems[i] << ") 与 decoder 输入[" << i
                      << "] 元素数 (" << decoder_input_elems[i] << ") 不一致" << std::endl;
            return false;
        }
    }

    // decoder 输出：一个 boxes [300,4]，一个 logits [300, num_classes]。
    // 不依赖输出顺序，按元素个数识别并推断类别数。
    int detected_classes = -1;
    std::vector<int64_t> out_elems;
    for (uint32_t i = 0; i < dec_io.n_output; ++i) {
        rknn_tensor_attr attr{};
        attr.index = i;
        if (rknn_query(decoder_ctx, RKNN_QUERY_OUTPUT_ATTR, &attr, sizeof(attr)) != RKNN_SUCC) {
            std::cerr << "[错误] 查询 decoder 输出属性失败 (index=" << i << ")" << std::endl;
            return false;
        }
        const int64_t elems = tensor_elements(attr);
        out_elems.push_back(elems);
        if (elems == static_cast<int64_t>(num_queries) * 4) {
            continue;  // boxes
        }
        if (num_queries > 0 && elems % num_queries == 0) {
            const int64_t classes = elems / num_queries;
            if (classes >= 2) {
                detected_classes = static_cast<int>(classes);
            }
        }
    }

    if (dec_io.n_output != 2) {
        std::cerr << "[错误] decoder 应有 2 个输出 (boxes/logits)，实际 "
                  << dec_io.n_output << " 个" << std::endl;
        return false;
    }
    if (detected_classes < 2) {
        std::cerr << "[错误] 无法从 decoder 输出推断类别数" << std::endl;
        return false;
    }
    if (num_classes <= 0) {
        num_classes = detected_classes;
    } else if (num_classes != detected_classes) {
        std::cerr << "[警告] 指定的类别数 " << num_classes << " 与模型输出推断的 "
                  << detected_classes << " 不一致，按模型输出处理" << std::endl;
        num_classes = detected_classes;
    }

    return true;
}

void RFDETRModel::print_model_info() {
    std::cout << "\n========== Model Interface ==========" << std::endl;

    rknn_sdk_version version{};
    if (rknn_query(encoder_ctx, RKNN_QUERY_SDK_VERSION, &version, sizeof(version)) == RKNN_SUCC) {
        std::cout << "RKNN SDK version: " << version.api_version
                  << " (" << version.drv_version << ")" << std::endl;
    }

    rknn_input_output_num enc_io{};
    rknn_input_output_num dec_io{};
    if (rknn_query(encoder_ctx, RKNN_QUERY_IN_OUT_NUM, &enc_io, sizeof(enc_io)) == RKNN_SUCC) {
        std::cout << "Encoder: " << enc_io.n_input << " inputs, "
                  << enc_io.n_output << " outputs" << std::endl;
        for (uint32_t i = 0; i < enc_io.n_input; ++i) {
            rknn_tensor_attr attr{};
            attr.index = i;
            if (rknn_query(encoder_ctx, RKNN_QUERY_INPUT_ATTR, &attr, sizeof(attr)) == RKNN_SUCC) {
                print_one_attr("  input", i, attr);
            }
        }
        for (uint32_t i = 0; i < enc_io.n_output; ++i) {
            rknn_tensor_attr attr{};
            attr.index = i;
            if (rknn_query(encoder_ctx, RKNN_QUERY_OUTPUT_ATTR, &attr, sizeof(attr)) == RKNN_SUCC) {
                print_one_attr("  output", i, attr);
            }
        }
    }

    if (rknn_query(decoder_ctx, RKNN_QUERY_IN_OUT_NUM, &dec_io, sizeof(dec_io)) == RKNN_SUCC) {
        std::cout << "Decoder: " << dec_io.n_input << " inputs, "
                  << dec_io.n_output << " outputs" << std::endl;
        for (uint32_t i = 0; i < dec_io.n_input; ++i) {
            rknn_tensor_attr attr{};
            attr.index = i;
            if (rknn_query(decoder_ctx, RKNN_QUERY_INPUT_ATTR, &attr, sizeof(attr)) == RKNN_SUCC) {
                print_one_attr("  input", i, attr);
            }
        }
        for (uint32_t i = 0; i < dec_io.n_output; ++i) {
            rknn_tensor_attr attr{};
            attr.index = i;
            if (rknn_query(decoder_ctx, RKNN_QUERY_OUTPUT_ATTR, &attr, sizeof(attr)) == RKNN_SUCC) {
                print_one_attr("  output", i, attr);
            }
        }
    }

    std::cout << "Input resolution: " << input_width << "x" << input_height
              << " (" << (encoder_input_nhwc ? "NHWC" : "NCHW") << ")"
              << ", queries: " << num_queries
              << ", classes: " << num_classes << std::endl;
    std::cout << "=====================================\n" << std::endl;
}

bool RFDETRModel::infer(const cv::Mat& image,
                        std::vector<Detection>& detections,
                        InferenceTime* timing) {
    if (!valid || encoder_ctx == 0 || decoder_ctx == 0 ||
        preprocessor == nullptr || postprocessor == nullptr) {
        std::cerr << "[错误] 模型未成功初始化" << std::endl;
        return false;
    }

    Timer total_timer;
    Timer stage_timer;

    // 1) 预处理
    preprocessor->process(image, encoder_input);
    const double preprocess_ms = stage_timer.elapsed_ms();

    // 2) encoder (NPU)
    double encoder_ms = 0.0;
    if (!run_encoder(encoder_input, encoder_ms)) {
        return false;
    }

    // 3) decoder (FP16, GridSample 在 GPU)
    double decoder_ms = 0.0;
    if (!run_decoder(decoder_ms)) {
        return false;
    }

    // 4) 后处理
    stage_timer.reset();
    detections = postprocessor->process(
        decoder_logits.data(),
        decoder_boxes.data(),
        num_queries,
        num_classes,
        image.cols,
        image.rows);
    const double postprocess_ms = stage_timer.elapsed_ms();

    if (timing != nullptr) {
        timing->preprocess_ms = preprocess_ms;
        timing->encoder_ms = encoder_ms;
        timing->decoder_ms = decoder_ms;
        timing->postprocess_ms = postprocess_ms;
        timing->total_ms = total_timer.elapsed_ms();
    }
    return true;
}

void RFDETRModel::print_perf(const std::string& name, rknn_context ctx) {
    rknn_perf_detail detail{};
    detail.perf_data = nullptr;
    detail.data_len = 0;
    const int ret = rknn_query(ctx, RKNN_QUERY_PERF_DETAIL, &detail, sizeof(detail));
    if (ret == RKNN_SUCC && detail.perf_data != nullptr && detail.data_len > 0) {
        std::cout << "\n---------- " << name
                  << " 逐层性能（Target 列：NPU / CPU / GPU）----------" << std::endl;
        std::cout.write(detail.perf_data, static_cast<std::streamsize>(detail.data_len));
        if (detail.perf_data[detail.data_len - 1] != '\n') {
            std::cout << std::endl;
        }
        std::cout << "-------------------------------------------------------------" << std::endl;
    } else {
        std::cerr << "[警告] " << name << " RKNN_QUERY_PERF_DETAIL 失败 ret=" << ret
                  << "（可用 RKNN_LOG_LEVEL=4 在运行时看逐层日志）" << std::endl;
    }
    rknn_perf_run run{};
    if (rknn_query(ctx, RKNN_QUERY_PERF_RUN, &run, sizeof(run)) == RKNN_SUCC) {
        std::cout << "[" << name << "] RKNN_QUERY_PERF_RUN: " << run.run_duration
                  << " us" << std::endl;
    }
    std::cout << std::endl;
}

bool RFDETRModel::run_encoder(const std::vector<float>& input, double& time_ms) {
    if (encoder_output_elems.empty()) {
        std::cerr << "[错误] encoder 接口未初始化" << std::endl;
        return false;
    }

    const size_t expected_elems = static_cast<size_t>(encoder_input_channels) *
                                  static_cast<size_t>(input_width) *
                                  static_cast<size_t>(input_height);
    if (input.size() != expected_elems) {
        std::cerr << "[错误] encoder 输入元素数 (" << input.size() << ") 与模型期望 ("
                  << expected_elems << " = " << encoder_input_channels << "x"
                  << input_height << "x" << input_width << ") 不一致" << std::endl;
        return false;
    }

    rknn_input rknn_in{};
    rknn_in.index = 0;
    rknn_in.type = RKNN_TENSOR_FLOAT32;
    rknn_in.size = static_cast<uint32_t>(input.size() * sizeof(float));
    // 数据布局由 Preprocessor 按同一布局排好；必须与模型输入 attr 的 fmt 一致。
    rknn_in.fmt = encoder_input_nhwc ? RKNN_TENSOR_NHWC : RKNN_TENSOR_NCHW;
    rknn_in.buf = const_cast<float*>(input.data());

    if (rknn_inputs_set(encoder_ctx, 1, &rknn_in) != RKNN_SUCC) {
        std::cerr << "[错误] encoder rknn_inputs_set 失败" << std::endl;
        return false;
    }

    Timer timer;
    if (rknn_run(encoder_ctx, nullptr) != RKNN_SUCC) {
        std::cerr << "[错误] encoder rknn_run 失败" << std::endl;
        return false;
    }
    time_ms = timer.elapsed_ms();

    const uint32_t n_out = static_cast<uint32_t>(encoder_output_elems.size());
    std::vector<rknn_output> outputs(n_out);
    for (auto& o : outputs) {
        o = {};
        o.want_float = 1;
    }

    if (rknn_outputs_get(encoder_ctx, n_out, outputs.data(), nullptr) != RKNN_SUCC) {
        std::cerr << "[错误] encoder rknn_outputs_get 失败" << std::endl;
        return false;
    }

    encoder_outputs.resize(n_out);
    bool ok = true;
    for (uint32_t i = 0; i < n_out; ++i) {
        const size_t elems = outputs[i].size / sizeof(float);
        if (outputs[i].buf == nullptr || elems !=
                static_cast<size_t>(encoder_output_elems[i])) {
            std::cerr << "[错误] encoder 输出[" << i << "] 数据异常: buf="
                      << outputs[i].buf << " elems=" << elems
                      << " expected=" << encoder_output_elems[i] << std::endl;
            ok = false;
            continue;
        }
        encoder_outputs[i].resize(elems);
        std::memcpy(encoder_outputs[i].data(), outputs[i].buf, outputs[i].size);
    }

    if (collect_perf && !encoder_perf_printed) {
        print_perf("Encoder", encoder_ctx);
        encoder_perf_printed = true;
    }
    rknn_outputs_release(encoder_ctx, n_out, outputs.data());
    return ok;
}

bool RFDETRModel::run_decoder(double& time_ms) {
    rknn_input_output_num io_num{};
    if (rknn_query(decoder_ctx, RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num)) != RKNN_SUCC) {
        std::cerr << "[错误] 查询 decoder 接口失败" << std::endl;
        return false;
    }
    if (io_num.n_input != encoder_outputs.size()) {
        std::cerr << "[错误] encoder 输出数 (" << encoder_outputs.size()
                  << ") 与 decoder 输入数 (" << io_num.n_input << ") 不匹配" << std::endl;
        return false;
    }
    if (io_num.n_output != 2) {
        std::cerr << "[错误] decoder 应有 2 个输出，实际 " << io_num.n_output << " 个" << std::endl;
        return false;
    }

    std::vector<rknn_input> inputs(io_num.n_input);
    for (uint32_t i = 0; i < io_num.n_input; ++i) {
        // decoder 输入是 3 维张量（reference points / encoder memory）。对非 4 维张量
        // 不能声明 NCHW（NCHW/NHWC 只对 4 维图像式张量有意义），必须用 UNDEFINED
        // 表示“按逻辑维度原样传入 float32 数据”。
        inputs[i] = {};
        inputs[i].index = i;
        inputs[i].type = RKNN_TENSOR_FLOAT32;
        inputs[i].size = static_cast<uint32_t>(encoder_outputs[i].size() * sizeof(float));
        inputs[i].fmt = RKNN_TENSOR_UNDEFINED;
        inputs[i].buf = encoder_outputs[i].data();
    }

    if (rknn_inputs_set(decoder_ctx, io_num.n_input, inputs.data()) != RKNN_SUCC) {
        std::cerr << "[错误] decoder rknn_inputs_set 失败" << std::endl;
        return false;
    }

    Timer timer;
    if (rknn_run(decoder_ctx, nullptr) != RKNN_SUCC) {
        std::cerr << "[错误] decoder rknn_run 失败" << std::endl;
        return false;
    }
    time_ms = timer.elapsed_ms();

    std::vector<rknn_output> outputs(io_num.n_output);
    for (auto& o : outputs) {
        o = {};
        o.want_float = 1;
    }

    if (rknn_outputs_get(decoder_ctx, io_num.n_output, outputs.data(), nullptr) != RKNN_SUCC) {
        std::cerr << "[错误] decoder rknn_outputs_get 失败" << std::endl;
        return false;
    }

    // 按元素个数识别 boxes [Q,4] / logits [Q,C]，不依赖输出顺序。
    const int64_t boxes_elems = static_cast<int64_t>(num_queries) * 4;
    bool got_boxes = false;
    bool got_logits = false;
    bool ok = true;
    for (uint32_t i = 0; i < io_num.n_output; ++i) {
        const int64_t elems = static_cast<int64_t>(outputs[i].size / sizeof(float));
        if (outputs[i].buf == nullptr || elems <= 0) {
            std::cerr << "[错误] decoder 输出[" << i << "] 数据为空" << std::endl;
            ok = false;
            continue;
        }
        if (elems == boxes_elems) {
            decoder_boxes.resize(static_cast<size_t>(elems));
            std::memcpy(decoder_boxes.data(), outputs[i].buf, outputs[i].size);
            got_boxes = true;
        } else if (elems % num_queries == 0) {
            const int64_t classes = elems / num_queries;
            if (classes != num_classes) {
                std::cerr << "[错误] decoder 输出[" << i << "] 类别数 " << classes
                          << " 与接口推断的 " << num_classes << " 不一致" << std::endl;
                ok = false;
                continue;
            }
            decoder_logits.resize(static_cast<size_t>(elems));
            std::memcpy(decoder_logits.data(), outputs[i].buf, outputs[i].size);
            got_logits = true;
        } else {
            std::cerr << "[警告] decoder 输出[" << i << "] 元素数 " << elems
                      << " 无法识别，忽略" << std::endl;
        }
    }

    if (collect_perf && !decoder_perf_printed) {
        print_perf("Decoder", decoder_ctx);
        decoder_perf_printed = true;
    }
    rknn_outputs_release(decoder_ctx, io_num.n_output, outputs.data());

    if (!got_boxes || !got_logits) {
        std::cerr << "[错误] decoder 输出识别失败: boxes=" << got_boxes
                  << " logits=" << got_logits << std::endl;
        return false;
    }
    return ok;
}
