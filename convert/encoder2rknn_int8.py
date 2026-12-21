# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""将 RF-DETR encoder ONNX 模型转换为 INT8 量化的 RKNN 模型（NPU 加速）。

使用 coco128 数据集作为校准数据，在 Ubuntu 系统上运行。

示例:
    python convert/encoder2rknn_int8.py --onnx encoder.onnx --dataset-dir ./coco128/images
    python convert/encoder2rknn_int8.py --onnx encoder.onnx --dataset-dir ./coco128/images --platform rk3588

如果板端 `RKNN_LOG_LEVEL=4`（或 `rknn.eval_perf()`）发现某些算子（如 Transpose / Reshape
等讨厌的布局转换）被自动调度到 CPU、拖慢推理，可用 `--op-target-map "Transpose=npu"` 或
`"Transpose=npu,Reshape=npu"` 强制拉回 NPU 后重新转换。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# 运维/加速用途：把 RKNN 自动调度到 CPU 的算子强制拉回 NPU。默认空（全部 auto 调度）。
# 只有当逐层性能表（RKNN_QUERY_PERF_DETAIL / RKNN_LOG_LEVEL=4）显示某算子 Target 为 CPU
# 且耗时明显时，才按表添加，例如 "Transpose=npu" 或 "Transpose=npu,Reshape=npu"。
DEFAULT_OP_TARGET_MAP: dict[str, str] = {}


def parse_op_target_map(text: str | None) -> dict[str, str]:
    """解析 ``"Op=target,Op2=target2"`` 形式的算子放置覆盖表。

    Args:
        text: 命令行传入的映射串；空/None 表示不覆盖（全部由 RKNN 自动调度）。

    Returns:
        算子名到目标设备（npu/cpu/gpu）的字典。

    Raises:
        ValueError: 格式不正确或目标设备不是 npu/cpu/gpu 时抛出。
    """
    if not text:
        return {}
    result: dict[str, str] = {}
    for item in text.split(","):
        part = item.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"无效的 op-target 项: {part!r}，应为 'Op=target'")
        op_name, target = (s.strip() for s in part.split("=", 1))
        target = target.lower()
        if not op_name or target not in {"npu", "cpu", "gpu"}:
            raise ValueError(f"无效的 op-target 项: {part!r}，目标只支持 npu/cpu/gpu")
        result[op_name] = target
    return result


def build_parser() -> argparse.ArgumentParser:
    """构建命令行参数解析器。"""
    parser = argparse.ArgumentParser(description="Encoder ONNX -> RKNN INT8")
    parser.add_argument("--onnx", type=Path, required=True, help="Encoder ONNX 模型路径")
    parser.add_argument("--output", type=Path, help="输出 RKNN 路径，默认 encoder_int8.rknn")
    parser.add_argument("--dataset-dir", type=Path, required=True, help="校准数据集目录 (如 coco128/images)")
    parser.add_argument("--platform", default="rk3588", help="目标平台 (rk3588/rk3576/rk3568)")
    parser.add_argument("--input-size", nargs=2, type=int, default=[512, 512], help="输入尺寸 H W")
    parser.add_argument(
        "--op-target-map",
        default="",
        help="可选的算子放置覆盖表，如 'Transpose=npu' 或 'Transpose=npu,Reshape=npu'；"
        "默认空（全部 auto 调度）。仅当逐层性能表显示某算子在 CPU 上拖慢推理时使用",
    )
    return parser


def create_dataset_txt(dataset_dir: Path, output_txt: Path, max_images: int = 128) -> int:
    """创建 dataset.txt 文件，列出所有校准图片路径。

    Args:
        dataset_dir: 数据集目录。
        output_txt: 输出的 dataset.txt 路径。
        max_images: 最多使用图片数量。

    Returns:
        图片数量。
    """
    image_exts = {".jpg", ".jpeg", ".png", ".bmp"}
    image_files = [f for f in dataset_dir.rglob("*") if f.suffix.lower() in image_exts]

    if not image_files:
        raise ValueError(f"未在 {dataset_dir} 中找到图片")

    # 限制数量并排序
    image_files = sorted(image_files)[:max_images]

    # 写入 dataset.txt
    output_txt.parent.mkdir(parents=True, exist_ok=True)
    with output_txt.open("w", encoding="utf-8") as f:
        for img_path in image_files:
            f.write(f"{img_path.resolve()}\n")

    return len(image_files)


def convert_to_rknn_int8(
    onnx_path: Path,
    output_path: Path,
    platform: str,
    dataset_txt: Path,
    op_target: dict[str, str] | None = None,
) -> None:
    """执行 ONNX 到 RKNN INT8 的转换。

    Args:
        onnx_path: 输入 ONNX 模型路径。
        output_path: 输出 RKNN 模型路径。
        platform: 目标平台。
        dataset_txt: dataset.txt 文件路径。
        op_target: 可选的算子放置覆盖表（Op 名 -> npu/cpu/gpu）；None/空表示不覆盖。
    """
    from rknn.api import RKNN

    # 创建 RKNN 对象
    rknn = RKNN(verbose=True)

    # ImageNet 归一化参数（转换到 0-255 范围）
    mean_values = [[123.675, 116.28, 103.53]]
    std_values = [[58.395, 57.12, 57.375]]

    print("[1/4] 配置 RKNN")
    config_kwargs: dict[str, object] = {
        "target_platform": platform,
        "quantized_algorithm": "normal",  # INT8 量化算法
        "quantized_method": "channel",
        "optimization_level": 3,  # 降低优化级别（尝试避免 fold_constant bug）
        "mean_values": mean_values,
        "std_values": std_values,
    }
    if op_target:
        config_kwargs["op_target"] = dict(op_target)
    ret = rknn.config(**config_kwargs)
    if ret != 0:
        raise RuntimeError(f"rknn.config() 失败，返回 {ret}")

    print(f"[2/4] 加载 ONNX: {onnx_path.name}")
    ret = rknn.load_onnx(model=str(onnx_path))
    if ret != 0:
        raise RuntimeError(f"rknn.load_onnx() 失败，返回 {ret}")

    print("[3/4] 构建 INT8 模型")
    # dataset 参数传入 dataset.txt 文件的路径字符串
    ret = rknn.build(do_quantization=True, dataset=str(dataset_txt))
    if ret != 0:
        raise RuntimeError(f"rknn.build() 失败，返回 {ret}")

    print(f"[4/4] 导出 RKNN: {output_path}")
    ret = rknn.export_rknn(str(output_path))
    if ret != 0:
        raise RuntimeError(f"rknn.export_rknn() 失败，返回 {ret}")

    rknn.release()


def main(argv: list[str] | None = None) -> int:
    """主函数。"""
    args = build_parser().parse_args(argv)

    # 检查输入
    onnx_path = args.onnx.expanduser().resolve()
    if not onnx_path.is_file():
        print(f"[错误] ONNX 文件不存在: {onnx_path}", file=sys.stderr)
        return 1

    dataset_dir = args.dataset_dir.expanduser().resolve()
    if not dataset_dir.is_dir():
        print(f"[错误] 数据集目录不存在: {dataset_dir}", file=sys.stderr)
        return 1

    # 确定输出路径
    output_path = args.output if args.output else onnx_path.parent / "encoder_int8.rknn"
    output_path = output_path.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # dataset.txt 路径
    dataset_txt = output_path.parent / "dataset.txt"

    print("=" * 60)
    print("Encoder ONNX -> RKNN INT8 转换")
    print("=" * 60)
    print(f"输入: {onnx_path}")
    print(f"输出: {output_path}")
    print(f"平台: {args.platform}")
    print("量化: INT8")
    print(f"校准数据: {dataset_dir}")
    print(f"输入尺寸: {args.input_size[0]}x{args.input_size[1]}")
    print("归一化: ImageNet mean/std(0~255 尺度) 会编译进 RKNN 模型内部；")
    print("        板端 C++ 直接喂原始 0~255 RGB 像素，不要重复归一化。")
    op_target = parse_op_target_map(args.op_target_map)
    if op_target:
        print("算子放置覆盖: " + ", ".join(f"{k}={v}" for k, v in op_target.items()))
    else:
        print("算子放置覆盖: 无（全部 auto 调度；可用 --op-target-map 强制拉回 NPU）")
    print("放置验证: 板端 `RKNN_LOG_LEVEL=4` 或 `test_image --perf` 查看每层 Target 列；")
    print("          若 Transpose/Reshape 等大量落在 CPU，再用 --op-target-map 重转。")
    print("-" * 60)

    try:
        # 检查依赖
        try:
            from rknn.api import RKNN  # noqa: F401
        except ImportError:
            print("[错误] 未安装 rknn-toolkit2", file=sys.stderr)
            print("       请在 Ubuntu 上安装: pip install rknn-toolkit2", file=sys.stderr)
            return 1

        # 创建 dataset.txt
        print("[准备] 生成 dataset.txt")
        num_images = create_dataset_txt(dataset_dir, dataset_txt, max_images=128)
        print(f"[校准] 使用 {num_images} 张图片")
        print(f"[校准] dataset.txt: {dataset_txt}")

        # 转换
        convert_to_rknn_int8(
            onnx_path,
            output_path,
            args.platform,
            dataset_txt,
            op_target,
        )

        # 完成
        size_mb = output_path.stat().st_size / (1024 * 1024)
        print("-" * 60)
        print(f"[完成] {output_path.name} ({size_mb:.2f} MB)")
        print("[提示] INT8 模型可在 NPU 上高速运行")
        return 0

    except Exception as exc:
        print(f"[错误] {exc}", file=sys.stderr)
        import traceback

        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
