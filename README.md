# RF-DETR C++ 部署工程（RK3588 / Orange Pi 5 Pro）

基于 RKNN Runtime 的 RF-DETR Small 检测部署示例，采用 **encoder / decoder 切分** 的混合精度方案：

| 模型 | 精度 | 执行单元 |
| --- | --- | --- |
| `encoder_int8.rknn` | INT8 | NPU |
| `decoder_fp16.rknn` | FP16 | NPU，其中 **GridSample 在 GPU**（OpenCL） |

本工程不依赖任何第三方子目录，直接使用系统安装的 OpenCV 4 和 RKNN Runtime。

## 目录结构

```
deploy/cpp/
├── CMakeLists.txt
├── build.sh                 # 一键编译（cmake + make）
├── include/
│   ├── preprocess.h
│   ├── postprocess.h
│   └── rfdetr_model.h
└── src/
    ├── preprocess.cpp       # 拉伸 resize 512×512 + BGR→RGB（默认喂原始 0~255 像素）
    ├── postprocess.cpp      # sigmoid + top-300 + 归一化框还原 + COCO 类别名
    ├── rfdetr_model.cpp     # 模型加载/接口查询/encoder→decoder 绑定/推理
    ├── test_image.cpp       # 单图测试（推荐入口）
    ├── test_video.cpp       # 视频文件测试
    └── test_camera.cpp      # USB 摄像头实时检测
```

## 依赖

- OpenCV 4
- RKNN Runtime：`librknnrt.so` + `rknn_api.h`，**版本 >= 2.5.0**，且与转换工具链版本一致
- OpenCL

## 编译

```bash
cd deploy/cpp
./build.sh

# 无显示环境下关闭 HighGUI
./build.sh -DRFDETR_ENABLE_GUI=OFF

# 清理重编
CLEAN=1 ./build.sh
```

## 运行

```bash
# 单图
./build/test_image <encoder.rknn> <decoder.rknn> <image.jpg>
# 例：
./build/test_image ../models/encoder_int8.rknn ../models/decoder_fp16.rknn ../test_data/uav.jpg

# 视频
./build/test_video <encoder.rknn> <decoder.rknn> <video.mp4>

# 摄像头（参数：encoder decoder [camera_id]，默认 0 -> /dev/video0）
./build/test_camera ../models/encoder_int8.rknn ../models/decoder_fp16.rknn 0

## 快速排错

| 现象 | 处理 |
| --- | --- |
| `Unsupport CPU op: GridSample` + 段错误 | decoder 转换时没把 GridSample 分到 GPU → 用 `convert/decoder2rknn.py` 重新转换（默认即把 GridSample 放 GPU），并替换板上的 `decoder_fp16.rknn` |
| `Unsupport GPU op: GridSample`（加载 decoder 时重复 3 次） | 板端 OpenCL 不是导出 `clImportMemoryARM` 的 Mali blob，或加载了旧 `librknnrt.so` → 建 `~/opencl_shim/libOpenCL.so` 并 `export LD_LIBRARY_PATH=~/opencl_shim:$LD_LIBRARY_PATH`；`ldd ./build/test_image \| grep rknn` 确认是系统 2.5.0；`clinfo -l` 能看到 Mali-G610 |
