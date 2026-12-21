// ------------------------------------------------------------------------
// RF-DETR C++ Deployment
// Copyright (c) 2025 Roboflow. All Rights Reserved.
// Licensed under the Apache License, Version 2.0 [see LICENSE for details]
// ------------------------------------------------------------------------

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#ifdef __linux__
#include <glob.h>
#endif
#include <opencv2/opencv.hpp>
#include <opencv2/videoio.hpp>
#ifndef RFDETR_NO_GUI
#include <opencv2/highgui.hpp>
#endif
#include "rfdetr_model.h"
#include "timer.h"

// 全局变量用于线程间通信
std::atomic<bool> running(true);
std::mutex frame_mutex;
cv::Mat current_frame;
cv::Mat display_frame;

namespace {

struct CameraOptions {
    int camera_id = 0;
    std::string backend = "auto";  // auto | v4l2 | gstreamer | any
    int width = 1280;
    int height = 720;
    bool headless = false;
};

void print_usage(const char* prog) {
    std::cout << "Usage: " << prog
              << " <encoder.rknn> <decoder.rknn> [camera_id] [options]\n"
              << "  camera_id          摄像头索引（默认 0，对应 /dev/video0）\n"
              << "  --backend NAME     采集后端: auto(默认: V4L2→GStreamer→默认) | v4l2 | gstreamer | any\n"
              << "  --width N          期望采集宽（默认 1280；实际以相机支持为准）\n"
              << "  --height N         期望采集高（默认 720）\n"
              << "  --headless         不开窗口，每 30 帧保存 camera_frame_XXXX.jpg\n"
              << "                     （无 DISPLAY/WAYLAND_DISPLAY 时自动启用）\n";
}

const char* backend_name(int api) {
    switch (api) {
        case cv::CAP_V4L2:
            return "V4L2";
        case cv::CAP_GSTREAMER:
            return "GStreamer";
        case cv::CAP_ANY:
            return "默认(CAP_ANY)";
        default:
            return "未知";
    }
}

// 列出 /dev/video* 节点，便于判断该用哪个 camera_id
std::vector<std::string> list_video_nodes() {
    std::vector<std::string> nodes;
#ifdef __linux__
    glob_t g{};
    if (glob("/dev/video*", 0, nullptr, &g) == 0) {
        for (size_t i = 0; i < g.gl_pathc; ++i) {
            nodes.emplace_back(g.gl_pathv[i]);
        }
    }
    globfree(&g);
#endif
    return nodes;
}

// 打开后真正读到一帧才算成功：GStreamer 管线失败时 isOpened() 仍可能返回 true
bool wait_first_frame(cv::VideoCapture& cap, cv::Mat& frame, int attempts = 40) {
    for (int i = 0; i < attempts; ++i) {
        try {
            if (cap.read(frame) && !frame.empty()) {
                return true;
            }
        } catch (const cv::Exception&) {
            return false;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(25));
    }
    return false;
}

// 按后端顺序尝试打开摄像头并验证能出帧；失败时不留下半开状态
bool open_camera(const CameraOptions& opts, cv::VideoCapture& out_cap, cv::Mat& first_frame) {
    std::vector<int> backends;
    if (opts.backend == "v4l2") {
        backends = {cv::CAP_V4L2};
    } else if (opts.backend == "gstreamer") {
        backends = {cv::CAP_GSTREAMER};
    } else if (opts.backend == "any") {
        backends = {cv::CAP_ANY};
    } else {
        // auto：先 V4L2（USB/UVC 最稳，不依赖 GStreamer 管线），再 GStreamer，最后默认
        backends = {cv::CAP_V4L2, cv::CAP_GSTREAMER, cv::CAP_ANY};
    }

    for (int api : backends) {
        cv::VideoCapture candidate;
        bool opened = false;
        try {
            opened = candidate.open(opts.camera_id, api);
        } catch (const cv::Exception& e) {
            std::cerr << "[警告] 用 " << backend_name(api) << " 打开摄像头 " << opts.camera_id
                      << " 异常: " << e.what() << std::endl;
            opened = false;
        }
        if (!opened || !candidate.isOpened()) {
            std::cout << "[尝试] 后端 " << backend_name(api) << " 打开摄像头 "
                      << opts.camera_id << " ... 失败" << std::endl;
            continue;
        }

        // 设置期望采集参数（相机不支持时驱动会选最接近值，以实际帧尺寸为准）
        candidate.set(cv::CAP_PROP_FRAME_WIDTH, opts.width);
        candidate.set(cv::CAP_PROP_FRAME_HEIGHT, opts.height);
        candidate.set(cv::CAP_PROP_FPS, 30);

        cv::Mat frame;
        if (wait_first_frame(candidate, frame)) {
            out_cap = candidate;
            first_frame = frame;
            std::cout << "[OK] 摄像头 " << opts.camera_id << " 打开成功（后端: "
                      << backend_name(api) << "，实际采集: " << frame.cols << "x" << frame.rows
                      << "）" << std::endl;
            return true;
        }
        std::cerr << "[警告] 后端 " << backend_name(api) << " 能打开设备但读不到帧"
                     "（常见于 GStreamer 管线启动失败或像素格式不匹配），尝试下一个后端"
                  << std::endl;
        candidate.release();
    }
    return false;
}

void print_camera_diagnostics(const CameraOptions& opts) {
    const char* tried = "V4L2 → GStreamer → 默认";
    if (opts.backend == "v4l2") {
        tried = "V4L2";
    } else if (opts.backend == "gstreamer") {
        tried = "GStreamer";
    } else if (opts.backend == "any") {
        tried = "默认(CAP_ANY)";
    }
    std::cerr << "\n[错误] 无法从摄像头 " << opts.camera_id << " 读到任何帧（已尝试后端: "
              << tried << "）" << std::endl;

    const auto nodes = list_video_nodes();
    if (!nodes.empty()) {
        std::cerr << "  当前 /dev 下的视频设备节点:";
        for (const auto& node : nodes) {
            std::cerr << " " << node;
        }
        std::cerr << std::endl;
    } else {
        std::cerr << "  未发现 /dev/video* 节点（摄像头未接好、未上电或驱动未加载）" << std::endl;
    }

    std::cerr << "  排查建议:\n"
              << "    1) 确认设备与支持格式: v4l2-ctl --list-devices ; v4l2-ctl -d /dev/video"
              << opts.camera_id << " --list-formats-ext\n"
              << "    2) USB 摄像头优先强制 V4L2 后端: 加参数 --backend v4l2\n"
              << "    3) 换一个设备索引: 把最后的 camera_id 换成 0/1/2/... 并对照上面的 /dev/video* 节点\n"
              << "    4) 系统级验证: gst-launch-1.0 v4l2src device=/dev/video" << opts.camera_id
              << " ! videoconvert ! autovideosink\n"
              << "    5) MIPI 摄像头需先配置 ISP（media-ctl / rkaiq_3A_server），不是接上就能 v4l2src；\n"
              << "       USB 摄像头（UVC）一般可直接用 V4L2 后端\n"
              << "    6) 确认设备没被其他进程占用（相机预览、gst-launch、另一个 test_camera）\n"
              << "    7) 若日志里先出现 GStreamer 'Internal data stream error' / 'unable to start pipeline'，\n"
              << "       那是 GStreamer 管线失败，程序会自动回退 V4L2；强制 --backend v4l2 可跳过该尝试\n";
}

void draw_detections(cv::Mat& image, const std::vector<Detection>& dets) {
    for (const auto& det : dets) {
        cv::rectangle(image,
                      cv::Point(static_cast<int>(det.x1), static_cast<int>(det.y1)),
                      cv::Point(static_cast<int>(det.x2), static_cast<int>(det.y2)),
                      cv::Scalar(0, 255, 0), 2);

        const char* name = rfdetr_class_name(det.class_id);
        std::string label = (name ? std::string(name) : ("class_" + std::to_string(det.class_id))) +
                            ": " + std::to_string(det.confidence).substr(0, 4);

        cv::putText(image, label,
                    cv::Point(static_cast<int>(det.x1), std::max(12, static_cast<int>(det.y1) - 5)),
                    cv::FONT_HERSHEY_SIMPLEX, 0.5,
                    cv::Scalar(0, 255, 0), 2);
    }
}

}  // namespace

/**
 * @brief 相机采集线程
 *
 * 持续读取相机帧,不等待推理；读帧持续失败时提示并退出，避免界面假死。
 */
void capture_thread(cv::VideoCapture& cap, int camera_id) {
    cv::Mat frame;
    int consecutive_failures = 0;
    while (running) {
        bool ok = false;
        try {
            ok = cap.read(frame) && !frame.empty();
        } catch (const cv::Exception&) {
            ok = false;
        }
        if (ok) {
            consecutive_failures = 0;
            std::lock_guard<std::mutex> lock(frame_mutex);
            current_frame = frame.clone();
            continue;
        }

        ++consecutive_failures;
        if (consecutive_failures == 30) {
            std::cerr << "[警告] 摄像头 " << camera_id
                      << " 连续 30 次读取失败（帧中断）；请检查连接/格式/是否被占用"
                      << std::endl;
        }
        if (consecutive_failures >= 150) {
            std::cerr << "[错误] 摄像头 " << camera_id
                      << " 持续约 5 秒无帧输出，退出" << std::endl;
            running = false;
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
    }
    cap.release();
}

/**
 * @brief 推理线程
 *
 * 从 current_frame 读取,推理后更新 display_frame
 */
void inference_thread(const std::string& encoder_path,
                      const std::string& decoder_path) {
    // 初始化模型
    RFDETRModel model(encoder_path, decoder_path);
    if (!model.is_valid()) {
        std::cerr << "[错误] 模型初始化失败，退出" << std::endl;
        running = false;
        return;
    }

    // 统计
    int frame_count = 0;
    int consecutive_failures = 0;
    double total_time = 0.0;
    double total_encoder = 0.0;
    double total_decoder = 0.0;

    Timer stat_timer;

    while (running) {
        cv::Mat frame;

        // 获取最新帧
        {
            std::lock_guard<std::mutex> lock(frame_mutex);
            if (current_frame.empty()) {
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
                continue;
            }
            frame = current_frame.clone();
        }

        // 推理
        std::vector<Detection> detections;
        InferenceTime timing;

        if (!model.infer(frame, detections, &timing)) {
            ++consecutive_failures;
            std::cerr << "[错误] 推理失败（连续 " << consecutive_failures << " 次）" << std::endl;
            if (consecutive_failures >= 5) {
                std::cerr << "[错误] 推理连续失败，退出" << std::endl;
                running = false;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            continue;
        }
        consecutive_failures = 0;

        frame_count++;
        total_time += timing.total_ms;
        total_encoder += timing.encoder_ms;
        total_decoder += timing.decoder_ms;

        // 绘制结果
        draw_detections(frame, detections);

        // 显示统计信息
        double avg_fps = 1000.0 / (total_time / frame_count);
        std::string fps_text = "FPS: " + std::to_string(avg_fps).substr(0, 5);
        std::string det_text = "Detections: " + std::to_string(detections.size());

        cv::putText(frame, fps_text,
                    cv::Point(10, 30),
                    cv::FONT_HERSHEY_SIMPLEX, 1.0,
                    cv::Scalar(0, 255, 0), 2);

        cv::putText(frame, det_text,
                    cv::Point(10, 70),
                    cv::FONT_HERSHEY_SIMPLEX, 1.0,
                    cv::Scalar(0, 255, 0), 2);

        // 更新显示帧
        {
            std::lock_guard<std::mutex> lock(frame_mutex);
            display_frame = frame;
        }

        // 每 30 帧打印一次统计
        if (frame_count % 30 == 0) {
            double elapsed = stat_timer.elapsed_ms() / 1000.0;
            std::cout << "\n--- Frame " << frame_count << " ---" << std::endl;
            std::cout << "  Elapsed:     " << elapsed << " s" << std::endl;
            std::cout << "  Avg FPS:     " << avg_fps << std::endl;
            std::cout << "  Avg encoder: " << (total_encoder / frame_count) << " ms" << std::endl;
            std::cout << "  Avg decoder: " << (total_decoder / frame_count) << " ms" << std::endl;
            std::cout << "  Detections:  " << detections.size() << std::endl;
        }
    }
}

int main(int argc, char** argv) {
    std::vector<std::string> positional;
    CameraOptions opts;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--backend") {
            if (i + 1 >= argc) {
                std::cerr << "[错误] --backend 需要一个参数 (auto|v4l2|gstreamer|any)" << std::endl;
                print_usage(argv[0]);
                return -1;
            }
            opts.backend = argv[++i];
            if (opts.backend != "auto" && opts.backend != "v4l2" &&
                opts.backend != "gstreamer" && opts.backend != "any") {
                std::cerr << "[错误] 未知后端: " << opts.backend << std::endl;
                print_usage(argv[0]);
                return -1;
            }
        } else if (arg == "--headless") {
            opts.headless = true;
        } else if (arg == "--width" || arg == "--height") {
            if (i + 1 >= argc) {
                std::cerr << "[错误] " << arg << " 需要一个正整数" << std::endl;
                print_usage(argv[0]);
                return -1;
            }
            const int value = std::atoi(argv[++i]);
            if (value <= 0) {
                std::cerr << "[错误] " << arg << " 需要正整数，实际: " << argv[i] << std::endl;
                print_usage(argv[0]);
                return -1;
            }
            if (arg == "--width") {
                opts.width = value;
            } else {
                opts.height = value;
            }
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

    if (positional.size() < 2 || positional.size() > 3) {
        print_usage(argv[0]);
        return -1;
    }

    const std::string encoder_path = positional[0];
    const std::string decoder_path = positional[1];
    if (positional.size() == 3) {
        opts.camera_id = std::atoi(positional[2].c_str());
    }
    if (opts.camera_id < 0) {
        std::cerr << "[错误] camera_id 不能为负数" << std::endl;
        print_usage(argv[0]);
        return -1;
    }

    std::cout << "Starting real-time detection on camera " << opts.camera_id << std::endl;

    // 先验证摄像头真的能出帧，再启动推理线程；失败直接给出诊断并退出（不加载模型、不假死）
    cv::VideoCapture cap;
    cv::Mat first_frame;
    if (!open_camera(opts, cap, first_frame)) {
        print_camera_diagnostics(opts);
        return 1;
    }
    {
        std::lock_guard<std::mutex> lock(frame_mutex);
        current_frame = first_frame.clone();
    }

    // 判断是否使用 GUI：无 DISPLAY/WAYLAND_DISPLAY 时自动无界面（SSH/串口下 imshow 会失败）
    const char* display = std::getenv("DISPLAY");
    const char* wayland = std::getenv("WAYLAND_DISPLAY");
    const bool has_display = (display != nullptr && display[0] != '\0') ||
                             (wayland != nullptr && wayland[0] != '\0');
    bool use_gui = !opts.headless && has_display;
#ifdef RFDETR_NO_GUI
    use_gui = false;
#endif
    if (use_gui) {
        std::cout << "Press 'q' to quit" << std::endl;
    } else {
        if (!opts.headless && !has_display) {
            std::cout << "[提示] 未检测到 DISPLAY/WAYLAND_DISPLAY，自动切换为无界面模式"
                         "（每 30 帧保存一张 camera_frame_XXXX.jpg）"
                      << std::endl;
        }
        std::cout << "Headless mode: 每 30 帧保存一张标注图 (camera_frame_XXXX.jpg)" << std::endl;
    }

    // 启动采集线程与推理线程
    std::thread cap_thread(capture_thread, std::ref(cap), opts.camera_id);
    std::thread infer_thread(inference_thread, encoder_path, decoder_path);

#ifndef RFDETR_NO_GUI
    bool gui_ok = use_gui;
    if (gui_ok) {
        try {
            cv::namedWindow("RF-DETR Real-time Detection", cv::WINDOW_NORMAL);
        } catch (const cv::Exception& e) {
            std::cerr << "[警告] 创建窗口失败（" << e.what()
                      << "），切换为无界面模式" << std::endl;
            gui_ok = false;
        }
    }
#endif

    int saved_count = 0;
    while (running) {
        cv::Mat frame;

        {
            std::lock_guard<std::mutex> lock(frame_mutex);
            if (!display_frame.empty()) {
                frame = display_frame.clone();
            }
        }

#ifndef RFDETR_NO_GUI
        if (gui_ok) {
            try {
                if (!frame.empty()) {
                    cv::imshow("RF-DETR Real-time Detection", frame);
                }
                char key = cv::waitKey(1);
                if (key == 'q' || key == 27) {  // 'q' 或 ESC
                    running = false;
                    break;
                }
            } catch (const cv::Exception& e) {
                std::cerr << "[警告] 显示窗口失败（" << e.what()
                          << "），切换为无界面模式（每 30 帧保存一张 camera_frame_XXXX.jpg）"
                          << std::endl;
                gui_ok = false;
                cv::destroyAllWindows();
            }
            continue;
        }
#endif
        if (!frame.empty() && ++saved_count % 30 == 0) {
            char name[64];
            snprintf(name, sizeof(name), "camera_frame_%04d.jpg", saved_count / 30);
            if (cv::imwrite(name, frame)) {
                std::cout << "保存标注帧: " << name << std::endl;
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }

    running = false;

    // 等待线程结束
    cap_thread.join();
    infer_thread.join();

#ifndef RFDETR_NO_GUI
    if (gui_ok) {
        cv::destroyAllWindows();
    }
#endif

    std::cout << "\nShutdown complete" << std::endl;
    return 0;
}
