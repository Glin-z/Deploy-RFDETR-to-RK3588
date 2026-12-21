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
| `param input size(18432) < model input size(3145728)`，且 `Input resolution: 3x512` | 旧版 C++ 把 NHWC 输入 `[1,512,512,3]` 当 NCHW 读（宽被取成 3）→ 重新编译当前工程并替换板上的 `build/test_image`；正确输出为 `Input resolution: 512x512 (NHWC)` |
| 推理失败后 `Segmentation fault` | 旧版 `test_image` 在析构 `rknn_destroy` 时二次崩溃 → 新版遇错直接退出；先按上面两行修根因 |
| 编译时 `libavutil.so.56: undefined reference to 'clReleaseMemObject@OPENCL_1.0'`（`test_video`/`test_camera`） | 这是 OpenCV `videoio`→ffmpeg 的 OpenCL 依赖，与 RKNN 无关。新版 CMake 已用 `-Wl,--allow-shlib-undefined` 处理：重新执行 `./build.sh` 即可；或 `sudo apt install -y ocl-icd-opencl-dev` 提供 `libOpenCL.so`。只跑单图也可以 `make -C build test_image` |
| 启动时两行 `xxx: ~/opencl_shim/libOpenCL.so.1: no version information available (required by .../libavutil.so.56)` | 这是 ld.so **警告不是错误**：OpenCV/ffmpeg 的 `libavutil` 期望带 GNU 版本符号的 `libOpenCL.so.1`，而 `LD_LIBRARY_PATH` 里的 Mali shim 没有版本信息；视频软解路径不调用 OpenCL，惰性绑定下无影响。**不要为此去掉 shim**（会让 GridSample GPU 不可用），可忽略 |
| `test_camera` 报 GStreamer `Cannot query video position` / `Embedded video playback halted; module v4l2src0 reported: Internal data stream error` / `unable to start pipeline`，随后只停在 `Camera opened: 0` 不出画面 | GStreamer 管线启动失败（像素格式/设备节点/设备被占用），而旧版代码 `cap.isOpened()` 仍返回 true、`cap.read()` 一直失败且没有提示，采集线程空转、主循环干等。新版已改为“先读到首帧才报 `[OK]`”，自动 V4L2→GStreamer 回退并在失败时打印诊断退出：重新 `./build.sh` 后先试 `--backend v4l2`；仍失败就按诊断提示执行 `v4l2-ctl --list-devices`、`v4l2-ctl -d /dev/video0 --list-formats-ext`，确认设备是 USB（UVC，可直接 V4L2）还是 MIPI（需先配 ISP：`media-ctl`/`rkaiq_3A_server`），并换 `camera_id` 或确认没有被其他进程占用 |
| `test_camera` 在 SSH/串口下 `namedWindow`/`imshow` 报错或 `cannot open display` | 新版在无 `DISPLAY`/`WAYLAND_DISPLAY` 时自动切无界面模式；也可显式加 `--headless`，或重新编译时加 `-DRFDETR_ENABLE_GUI=OFF` |
| `Decoder init failed` | 检查 runtime 版本、OpenCL、模型文件是否来自同一次切分 |
| 框/类别错 | 确认预处理为拉伸 512×512、后处理已含 sigmoid、输出顺序由元素数识别、**归一化只做一次**（RKNN 模型内部已含，C++ 喂原始 0~255） |
| 找不到 `librknnrt.so` | `sudo ldconfig` 或设置 `LD_LIBRARY_PATH` |
| 单帧很慢 / FPS 低 | 先 `--warmup 10 --repeat 50` 看稳态；再用 `--perf` 查逐层 `Target` 列是否有 CPU fallback；锁 NPU/GPU/DMC 频率、`taskset -c 4-7`；`--perf` 本身会拖慢 |

