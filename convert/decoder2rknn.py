# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""将 RF-DETR decoder ONNX 模型转换为 FP16 RKNN 模型。

decoder 的可变形注意力会导出成 ``GridSample``，而 RKNN 2.5.0 的 librknnrt
里 **没有 GridSample 的 CPU 实现**：转换能过，但上板推理时报
``Unsupport CPU op: GridSample in this librknnrt.so`` 并随后段错误。
RKNN 2.5.0 只在 **GPU** 上实现了该算子，因此 build 时必须通过
``rknn.config(op_target=...)`` 把它显式分配到 GPU，默认的 ``auto`` 会把它
放到 CPU。

还有第二个坑：把 encoder/decoder 拆开单独转 decoder 时，``squeeze_nd_*`` 优化规则
会在 2.5.0 上抛 ``AttributeError: 'IRGraph' object has no attribute
'node_use_target_const'``（该家族按算子类型分别注册，需要逐个禁用），
``fuse_matmul_softmax_matmul_to_sdpa`` 等融合规则也有已知 bug。这些规则名写错
不会报错（被静默忽略），所以这里把已知会出问题的规则一次性全部禁用。

第三个坑（2026 补）：旧版 ``split_onnx.py`` 切出的 decoder 带着 6 维采样张量，
``op_target`` 把 ``GridSample`` 划到 GPU 时 RKNN 2.5.0 会在子图切分/tiling 阶段
堆损坏，报 ``free(): invalid next size (fast)`` 并 Abort。现在 ``split_onnx.py``
会自动把 6 维采样链路改写为 <=4 维（逐位一致，见 ``rewrite_decoder_6d.py``），
因此默认只需 ``GridSample=gpu``。如果手上是旧 decoder，请先运行
``python convert/rewrite_decoder_6d.py --input decoder.onnx`` 再转换。

示例:
    python convert/decoder2rknn.py --onnx decoder.onnx --platform rk3588
    python convert/decoder2rknn.py --onnx decoder.onnx --op-target-map "GridSample=gpu"
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

#: 2.5.0 上有已知 bug、必须/建议禁用的优化规则（详见模块 docstring）。
#: 工具链会把不存在的规则名静默忽略，因此这里可以放心地把整个家族都列上。
DEFAULT_DISABLE_RULES = [
    # squeeze_nd_* 家族：AttributeError: 'IRGraph' object has no attribute 'node_use_target_const'
    "squeeze_nd_elementwise_op",
    "fuse_squeeze_nd_elementwise_op",
    "squeeze_nd_mul",
    "squeeze_nd_add",
    "squeeze_nd_sub",
    "squeeze_nd_div",
    "squeeze_nd_bn",
    # SDPA 融合规则：ValueError: inputs or 'outputs' must be set!
    "fuse_matmul_softmax_matmul_to_sdpa",
    "fuse_exmatmul_add_mul_exsoftmax13_exmatmul_to_sdpa",
]

#: 默认的算子放置表：只把 GridSample 放到 GPU，其余算子留在 NPU。
#: decoder 已被 split_onnx.py 改写为 <=4 维，不再需要把 Mul 固定到 CPU。
DEFAULT_OP_TARGET_MAP = "GridSample=gpu"

_OP_TARGET_VALUES = {"cpu", "gpu", "npu"}


def build_parser() -> argparse.ArgumentParser:
    """构建命令行参数解析器。"""
    parser = argparse.ArgumentParser(description="Decoder ONNX -> RKNN FP16")
    parser.add_argument("--onnx", type=Path, required=True, help="Decoder ONNX 模型路径")
    parser.add_argument("--output", type=Path, help="输出 RKNN 路径，默认 decoder_fp16.rknn")
    parser.add_argument("--platform", default="rk3588", help="目标平台 (rk3588/rk3576/rk3568)")
    parser.add_argument(
        "--op-target-map",
        default=DEFAULT_OP_TARGET_MAP,
        metavar="KEY=TARGET[,KEY=TARGET...]",
        help=f"算子/输出张量 -> 执行单元，默认 {DEFAULT_OP_TARGET_MAP!r}；可用值 cpu/gpu/npu；"
        "旧版 6 维 decoder 可加 ',Mul=cpu' 规避 Mul 相关缺陷，"
        "但 6 维张量本身需要先改写才能转换成功",
    )
    parser.add_argument(
        "--opt-level",
        type=int,
        choices=(0, 1, 2, 3),
        default=2,
        help="rknn.config optimization_level，默认 2；GPU 放置失败时可降到 0",
    )
    return parser


def parse_op_target_map(text: str) -> dict[str, str]:
    """把 ``"GridSample=gpu,Mul=cpu"`` 解析成 ``{"GridSample": "gpu", "Mul": "cpu"}``。

    Args:
        text: 逗号分隔的 ``KEY=TARGET`` 列表。

    Returns:
        算子名/输出张量名到执行单元的映射。

    Raises:
        ValueError: 条目格式错误或目标执行单元非法。

    Examples:
        >>> parse_op_target_map("GridSample=gpu,Mul=cpu")
        {'GridSample': 'gpu', 'Mul': 'cpu'}
    """
    mapping: dict[str, str] = {}
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"op_target 条目格式错误（应为 KEY=TARGET）: {item!r}")
        key, value = (part.strip() for part in item.split("=", 1))
        if not key:
            raise ValueError(f"op_target 条目缺少算子/张量名: {item!r}")
        if value not in _OP_TARGET_VALUES:
            raise ValueError(f"op_target 执行单元必须是 {sorted(_OP_TARGET_VALUES)} 之一，得到: {value!r}")
        mapping[key] = value
    return mapping


def convert_to_rknn_fp16(
    onnx_path: Path,
    output_path: Path,
    platform: str,
    op_target: dict[str, str],
    optimization_level: int,
) -> None:
    """执行 ONNX 到 RKNN FP16 的转换。

    Args:
        onnx_path: 输入 ONNX 模型路径。
        output_path: 输出 RKNN 模型路径。
        platform: 目标平台。
        op_target: 算子放置表（``GridSample`` 放 GPU，其余算子留在 NPU）。
        optimization_level: ``rknn.config(optimization_level=...)`` 的值。
    """
    from rknn.api import RKNN

    rknn = RKNN(verbose=True)

    print("[1/4] 配置 RKNN")
    print(f"  disable_rules: {len(DEFAULT_DISABLE_RULES)} 条（2.5.0 已知 bug 规避）")
    print(f"  op_target: {op_target}")
    print("  提示: GPU 执行单元依赖板端 OpenCL（clImportMemoryARM），见部署文档排错章节")
    config_kwargs = {
        "target_platform": platform,
        "optimization_level": optimization_level,
        "disable_rules": list(DEFAULT_DISABLE_RULES),
        "op_target": dict(op_target),
    }
    try:
        ret = rknn.config(**config_kwargs)
    except TypeError as exc:
        # 老版本 rknn-toolkit2 不认识 op_target 参数。
        raise RuntimeError(
            "当前 rknn-toolkit2 不支持 op_target（需要 >= 2.5.0），请升级 toolkit 后重试"
        ) from exc
    if ret != 0:
        raise RuntimeError(f"rknn.config() 失败，返回 {ret}")

    print(f"[2/4] 加载 ONNX: {onnx_path.name}")
    ret = rknn.load_onnx(model=str(onnx_path))
    if ret != 0:
        raise RuntimeError(f"rknn.load_onnx() 失败，返回 {ret}")

    print("[3/4] 构建 FP16 模型（不量化）")
    ret = rknn.build(do_quantization=False)
    if ret != 0:
        raise RuntimeError(f"rknn.build() 失败，返回 {ret}")

    print(f"[4/4] 导出 RKNN: {output_path}")
    ret = rknn.export_rknn(str(output_path))
    if ret != 0:
        raise RuntimeError(f"rknn.export_rknn() 失败，返回 {ret}")

    rknn.release()


def main(argv: list[str] | None = None) -> int:
    """主函数。"""
    parser = build_parser()
    args = parser.parse_args(argv)

    onnx_path = args.onnx.expanduser().resolve()
    if not onnx_path.is_file():
        print(f"[错误] ONNX 文件不存在: {onnx_path}", file=sys.stderr)
        return 1

    output_path = args.output if args.output else onnx_path.parent / "decoder_fp16.rknn"
    output_path = output_path.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        op_target = parse_op_target_map(args.op_target_map)
    except ValueError as exc:
        print(f"[错误] --op-target-map 解析失败: {exc}", file=sys.stderr)
        return 1

    print("=" * 60)
    print("Decoder ONNX -> RKNN FP16 转换")
    print("=" * 60)
    print(f"输入: {onnx_path}")
    print(f"输出: {output_path}")
    print(f"平台: {args.platform}")
    print("量化: 否 (FP16)")
    print("路线: GPU GridSample (op_target)")
    print("-" * 60)

    try:
        try:
            import rknn  # noqa: F401
        except ImportError:
            print("[错误] 未安装 rknn-toolkit2", file=sys.stderr)
            print("       请在 Ubuntu 上安装: pip install rknn-toolkit2", file=sys.stderr)
            return 1

        convert_to_rknn_fp16(onnx_path, output_path, args.platform, op_target, args.opt_level)

        size_mb = output_path.stat().st_size / (1024 * 1024)
        print("-" * 60)
        print(f"[完成] {output_path.name} ({size_mb:.2f} MB)")
        return 0

    except Exception as exc:
        print(f"[错误] {exc}", file=sys.stderr)
        import traceback

        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
