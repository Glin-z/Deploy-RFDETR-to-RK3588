# ------------------------------------------------------------------------
# RF-DETR C++ Deployment
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
#
# 板端（RK3588 / Orange Pi 5 Pro）本机编译配置。
# 不依赖 third_party 目录，全部使用系统安装的 OpenCV / RKNN 运行时。
#
# 用法：
#   ./build.sh                     # 常规构建
#   CLEAN=1 ./build.sh             # 清理后重新构建
#   ./build.sh -DRFDETR_ENABLE_GUI=OFF   # 关闭 HighGUI 窗口
# ------------------------------------------------------------------------

cmake_minimum_required(VERSION 3.10)
project(rfdetr_deploy CXX)

# ============================================================================
# 编译选项
# ============================================================================
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall")

# ============================================================================
# OpenCV（系统安装）
# ============================================================================
# 核心模块必须有；highgui 单独尝试，缺失时自动关闭 GUI 而不报错。
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs videoio)

option(RFDETR_ENABLE_GUI "启用 OpenCV HighGUI 实时显示窗口" ON)

if(RFDETR_ENABLE_GUI)
    find_library(OPENCV_HIGHGUI_LIB
        NAMES opencv_highgui
        PATHS /usr/lib
              /usr/lib/aarch64-linux-gnu
              /usr/local/lib)
    if(OPENCV_HIGHGUI_LIB)
        list(APPEND OpenCV_LIBS "${OPENCV_HIGHGUI_LIB}")
        message(STATUS "OpenCV HighGUI : ${OPENCV_HIGHGUI_LIB}")
    else()
        set(RFDETR_ENABLE_GUI OFF)
        message(WARNING "未找到 opencv_highgui，已自动关闭 GUI 窗口")
    endif()
endif()

message(STATUS "OpenCV 版本    : ${OpenCV_VERSION}")
message(STATUS "OpenCV 头文件  : ${OpenCV_INCLUDE_DIRS}")
message(STATUS "OpenCV 库      : ${OpenCV_LIBS}")

# ============================================================================
# RKNN 运行时（系统安装）
# ============================================================================
find_path(RKNN_INCLUDE_DIR
    NAMES rknn_api.h
    PATHS "${CMAKE_CURRENT_SOURCE_DIR}/include"
          "${CMAKE_CURRENT_SOURCE_DIR}/include/rknn"
          /usr/include
          /usr/local/include
          /usr/local/include/rknn
          /opt/rknn/include
          /opt/rknn/rknn-toolkit2/rknpu2/runtime/Linux/librknn_api/include)

find_library(RKNN_LIBRARY
    NAMES rknnrt
    PATHS /usr/lib
          /usr/lib/aarch64-linux-gnu
          /usr/local/lib
          /opt/rknn/lib
          /opt/rknn/lib64)

if(NOT RKNN_INCLUDE_DIR OR NOT RKNN_LIBRARY)
    message(FATAL_ERROR
        "\n未找到 RKNN 运行时，缺少的文件：\n"
        "  头文件: ${RKNN_INCLUDE_DIR}  (期望 /usr/include/rknn_api.h)\n"
        "  库    : ${RKNN_LIBRARY}      (期望 /usr/lib/aarch64-linux-gnu/librknnrt.so)\n"
        "\n安装方法（板端）:\n"
        "  sudo apt install -y librknnrt-dev\n"
        "  或从 rknn-toolkit2/runtime 拷贝 librknnrt.so 到 /usr/lib/aarch64-linux-gnu/\n"
        "\n也可以手动指定:\n"
        "  cmake -DRKNN_INCLUDE_DIR=/path/include -DRKNN_LIBRARY=/path/librknnrt.so ..\n")
endif()

message(STATUS "RKNN 头文件    : ${RKNN_INCLUDE_DIR}")
message(STATUS "RKNN 库        : ${RKNN_LIBRARY}")

# 运行时不需要 LD_LIBRARY_PATH 也能找到 librknnrt.so
get_filename_component(RKNN_LIB_DIR "${RKNN_LIBRARY}" DIRECTORY)
set(CMAKE_BUILD_RPATH "${RKNN_LIB_DIR}")
set(CMAKE_INSTALL_RPATH "${RKNN_LIB_DIR}")

# ============================================================================
# OpenCL（仅为满足 OpenCV videoio -> ffmpeg libavutil 的链接依赖）
# ============================================================================
# test_video / test_camera 用 cv::VideoCapture，会链接 opencv_videoio，进而拉入
# ffmpeg 的 libavutil.so；ARM Ubuntu 上的 libavutil 带版本化的 OpenCL 引用
# （cl*@OPENCL_1.0 / clCreateImage@OPENCL_1.2）。板端默认没有 OpenCL 开发包
# （RKNN 的 GridSample GPU 用的是 Mali blob shim，不是 ocl-icd），于是链接时报
#   undefined reference to `clReleaseMemObject@OPENCL_1.0'
# test_image 不引用 videoio 符号，--as-needed 会丢掉 opencv_videoio，所以不受影响。
#
# 处理方式：系统若装了 libOpenCL.so 就链接它；同时始终加 --allow-shlib-undefined，
# 允许共享库里的未解析符号（默认惰性绑定，视频/摄像头不调用 OpenCL 就不会触发）。
find_library(OPENCL_LIBRARY
    NAMES OpenCL
    PATHS /usr/lib
          /usr/lib/aarch64-linux-gnu
          /usr/local/lib)

set(RFDETR_EXTRA_LINK_LIBS "-Wl,--allow-shlib-undefined")
if(OPENCL_LIBRARY)
    list(APPEND RFDETR_EXTRA_LINK_LIBS "${OPENCL_LIBRARY}")
    message(STATUS "OpenCL 链接    : ${OPENCL_LIBRARY}")
else()
    message(STATUS "OpenCL 链接    : 未找到 libOpenCL.so，使用 -Wl,--allow-shlib-undefined")
endif()

# ============================================================================
# 可执行目标
# ============================================================================
set(COMMON_SOURCES
    src/preprocess.cpp
    src/postprocess.cpp
    src/rfdetr_model.cpp
)

# test_image : 单张图片测试
# test_video : 视频文件测试
# test_camera: USB 摄像头实时检测（三线程）
foreach(_exe test_image test_video test_camera)
    add_executable(${_exe}
        ${COMMON_SOURCES}
        src/${_exe}.cpp
    )
    target_include_directories(${_exe} PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${RKNN_INCLUDE_DIR}
        ${OpenCV_INCLUDE_DIRS}
    )
    # 无 GUI 时由源码中的 #ifdef RFDETR_NO_GUI 分支接管
    if(NOT RFDETR_ENABLE_GUI)
        target_compile_definitions(${_exe} PRIVATE RFDETR_NO_GUI)
    endif()
    target_link_libraries(${_exe} PRIVATE
        ${OpenCV_LIBS}
        ${RKNN_LIBRARY}
        ${RFDETR_EXTRA_LINK_LIBS}
        pthread
    )
endforeach()

message(STATUS "HighGUI 显示   : ${RFDETR_ENABLE_GUI}")
message(STATUS "构建目标       : test_image / test_video / test_camera")
