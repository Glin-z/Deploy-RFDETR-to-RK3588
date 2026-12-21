// ------------------------------------------------------------------------
// RF-DETR C++ Deployment
// Copyright (c) 2025 Roboflow. All Rights Reserved.
// Licensed under the Apache License, Version 2.0 [see LICENSE for details]
// ------------------------------------------------------------------------

#pragma once
#include <chrono>
#include <string>

/**
 * @brief 高精度计时器
 */
class Timer {
public:
    Timer() { reset(); }
    
    void reset() {
        start_time = std::chrono::high_resolution_clock::now();
    }
    
    // 返回经过的毫秒数
    double elapsed_ms() const {
        auto end = std::chrono::high_resolution_clock::now();
        return std::chrono::duration<double, std::milli>(end - start_time).count();
    }
    
private:
    std::chrono::high_resolution_clock::time_point start_time;
};
