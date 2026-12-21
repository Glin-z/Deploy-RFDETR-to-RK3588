// ------------------------------------------------------------------------
// RF-DETR C++ Deployment
// Copyright (c) 2025 Roboflow. All Rights Reserved.
// Licensed under the Apache License, Version 2.0 [see LICENSE for details]
// ------------------------------------------------------------------------

#include <iostream>
#include <opencv2/opencv.hpp>
#include <opencv2/videoio.hpp>
#include "rfdetr_model.h"
#include "timer.h"

void draw_detections(cv::Mat& image, const std::vector<Detection>& dets) {
    for (const auto& det : dets) {
        cv::rectangle(image,
                      cv::Point(det.x1, det.y1),
                      cv::Point(det.x2, det.y2),
                      cv::Scalar(0, 255, 0), 2);
        
        const char* name = rfdetr_class_name(det.class_id);
        std::string label = (name ? std::string(name) : ("class_" + std::to_string(det.class_id))) +
                           ": " + std::to_string(det.confidence).substr(0, 4);
        
        cv::putText(image, label,
                    cv::Point(det.x1, det.y1 - 5),
                    cv::FONT_HERSHEY_SIMPLEX, 0.5,
                    cv::Scalar(0, 255, 0), 2);
    }
}

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cout << "Usage: " << argv[0]
                  << " <encoder.rknn> <decoder.rknn> <video.mp4>" << std::endl;
        return -1;
    }
    
    std::string encoder_path = argv[1];
    std::string decoder_path = argv[2];
    std::string video_path = argv[3];
    
    // 打开视频
    cv::VideoCapture cap(video_path);
    if (!cap.isOpened()) {
        std::cerr << "Failed to open video: " << video_path << std::endl;
        return -1;
    }
    
    int frame_width = cap.get(cv::CAP_PROP_FRAME_WIDTH);
    int frame_height = cap.get(cv::CAP_PROP_FRAME_HEIGHT);
    double fps = cap.get(cv::CAP_PROP_FPS);
    int total_frames = cap.get(cv::CAP_PROP_FRAME_COUNT);
    
    std::cout << "Video: " << frame_width << "x" << frame_height
              << " @ " << fps << " FPS, " << total_frames << " frames" << std::endl;
    
    // 初始化模型
    RFDETRModel model(encoder_path, decoder_path);
    
    // 视频写入器
    cv::VideoWriter writer("output.mp4",
                           cv::VideoWriter::fourcc('m', 'p', '4', 'v'),
                           fps,
                           cv::Size(frame_width, frame_height));
    
    if (!writer.isOpened()) {
        std::cerr << "Failed to create output video" << std::endl;
        return -1;
    }
    
    // 统计信息
    int frame_count = 0;
    double total_time = 0.0;
    double total_encoder = 0.0;
    double total_decoder = 0.0;
    
    cv::Mat frame;
    Timer global_timer;
    
    while (cap.read(frame)) {
        frame_count++;
        
        // 推理
        std::vector<Detection> detections;
        InferenceTime timing;
        
        if (!model.infer(frame, detections, &timing)) {
            std::cerr << "Frame " << frame_count << " inference failed" << std::endl;
            continue;
        }
        
        total_time += timing.total_ms;
        total_encoder += timing.encoder_ms;
        total_decoder += timing.decoder_ms;
        
        // 绘制
        draw_detections(frame, detections);
        
        // 显示 FPS
        std::string fps_text = "FPS: " + std::to_string(timing.fps()).substr(0, 5);
        cv::putText(frame, fps_text,
                    cv::Point(10, 30),
                    cv::FONT_HERSHEY_SIMPLEX, 1.0,
                    cv::Scalar(0, 255, 0), 2);
        
        writer.write(frame);
        
        // 进度
        if (frame_count % 30 == 0) {
            std::cout << "Processed " << frame_count << "/" << total_frames
                      << " frames, avg FPS: " << (1000.0 / (total_time / frame_count))
                      << std::endl;
        }
    }
    
    cap.release();
    writer.release();
    
    // 总结
    double elapsed = global_timer.elapsed_ms() / 1000.0;
    std::cout << "\n========================================" << std::endl;
    std::cout << "Video Processing Summary:" << std::endl;
    std::cout << "----------------------------------------" << std::endl;
    std::cout << "  Total frames:    " << frame_count << std::endl;
    std::cout << "  Total time:      " << elapsed << " s" << std::endl;
    std::cout << "  Average FPS:     " << (1000.0 / (total_time / frame_count)) << std::endl;
    std::cout << "  Avg encoder:     " << (total_encoder / frame_count) << " ms" << std::endl;
    std::cout << "  Avg decoder:     " << (total_decoder / frame_count) << " ms" << std::endl;
    std::cout << "========================================" << std::endl;
    std::cout << "\nOutput saved to: output.mp4" << std::endl;
    
    return 0;
}
