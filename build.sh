#!/usr/bin/env bash
# ------------------------------------------------------------------------
# RF-DETR C++ Deployment
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
#
# 一键构建脚本。
#
# 用法：
#   ./build.sh                          # 自动探测编译器
#   CXX=/opt/gcc/bin/aarch64-g++ ./build.sh    # 指定编译器
#   ./build.sh -DCMAKE_CXX_COMPILER=/opt/gcc/bin/aarch64-g++   # 透传 CMake 参数
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"

# 清理旧缓存（编译器变更后必须清理，否则 CMake 会复用错误的缓存）
if [[ "${CLEAN:-0}" == "1" ]]; then
    echo ">>> 清理构建目录 ${BUILD_DIR}"
    rm -rf "${BUILD_DIR}"
fi

mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"

# 环境变量 CXX 会被 CMake 自动读取，这里显式提示
if [[ -n "${CXX:-}" ]]; then
    echo ">>> 使用编译器: ${CXX}"
fi

cmake .. \
    -DCMAKE_BUILD_TYPE=Release \
    "$@"

make -j"$(nproc)"

echo
echo "============================================================"
echo "构建完成，可执行文件位于: ${BUILD_DIR}"
echo "  ${BUILD_DIR}/test_image   <encoder.rknn> <decoder.rknn> <image.jpg>"
echo "  ${BUILD_DIR}/test_video   <encoder.rknn> <decoder.rknn> <video.mp4>"
echo "  ${BUILD_DIR}/test_camera  <encoder.rknn> <decoder.rknn> [camera_id]"
echo "============================================================"
