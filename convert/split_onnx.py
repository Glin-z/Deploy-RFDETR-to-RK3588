# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""将 RF-DETR 的完整 ONNX 模型切割为 encoder 和 decoder 两部分。

该脚本将 RF-DETR 模型切分为两个独立的 ONNX 模型:

- encoder.onnx: 包含从输入到 decoder 之前的所有层（Backbone + Encoder）
- decoder.onnx: 包含 decoder 部分

切分点按"第一个名字中含 ``/decoder/`` 的节点"确定：该节点之前的节点属于
encoder，之后的节点属于 decoder。两侧之间的边界张量（由 encoder 侧产生、被
decoder 侧消费的张量）自动计算，既作为 encoder 的输出，也作为 decoder 的输入。
边界张量通常不止一个（例如 RF-DETR Small 有 2 个：参考框和 encoder memory），
如果只取其中一个，decoder 会缺少输入。

子图使用 ``onnx.utils.extract_model`` 抽取，它会：

- 只保留子图真正需要的节点；
- 把节点按拓扑序重新排列（ONNX 规范要求节点按拓扑序存储）；
- 把 decoder 需要的常量节点一并复制进来，不需要把常量张量当成运行时输入；
- 保留原模型的 ``ir_version`` 与 opset，避免生成 RKNN 工具链不认识的新版本模型。

切分后的模型可以分别部署在不同的硬件上:

- encoder 可进行 INT8 量化并在 NPU 上运行
- decoder 保持 FP 精度在 GPU 上运行

切分完成后，decoder 中的 6 维可变形注意力采样链路会被自动改写为 <=4 维
（等价、逐位一致），因为 RKNN 2.5.0 不支持 6 维张量：带着 6 维张量去转换
会在 ``op_target`` 把 GridSample 划到 GPU 时触发 ``free(): invalid next size``
并 abort。详见 ``convert/rewrite_decoder_6d.py``。如只想得到原始切分结果，
可加 ``--no-fix-6d``（不推荐，RKNN 会失败）。

示例:
    python convert/split_onnx.py --input model.onnx --output-dir ./split_models
    python convert/split_onnx.py --input rf-detr-small.onnx --encoder-output encoder.onnx --decoder-output decoder.onnx
"""

from __future__ import annotations

import argparse
import sys
import uuid
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent

if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))


def build_parser() -> argparse.ArgumentParser:
    """构造命令行参数解析器。

    Returns:
        已注册全部参数的解析器。
    """
    parser = argparse.ArgumentParser(
        description="将 RF-DETR ONNX 模型切割为 encoder 和 decoder 两部分",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="输入的完整 ONNX 模型路径",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="输出目录（将生成 encoder.onnx 和 decoder.onnx）",
    )
    parser.add_argument(
        "--encoder-output",
        type=Path,
        help="encoder 模型输出路径（如果指定，优先于 --output-dir）",
    )
    parser.add_argument(
        "--decoder-output",
        type=Path,
        help="decoder 模型输出路径（如果指定，优先于 --output-dir）",
    )
    parser.add_argument(
        "--split-node",
        type=str,
        help="手动指定 decoder 起始节点名称（默认自动检测第一个含 '/decoder/' 的节点）",
    )
    parser.add_argument(
        "--no-fix-6d",
        action="store_true",
        help="不把 decoder 中的 6D 采样链路改写为 <=4D（RKNN 转换会崩溃，仅调试用）",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="验证切分后的模型输出是否与原模型一致",
    )
    parser.add_argument(
        "--verify-image",
        type=Path,
        help="用于验证的测试图片路径",
    )
    parser.add_argument(
        "--target-opset",
        type=int,
        default=17,
        help="目标 ONNX opset 版本（rknn-toolkit2 需要 <= 19，推荐 17）",
    )
    return parser


def convert_opset_version(model: Any, target_opset: int) -> Any:
    """转换 ONNX 模型的 opset 版本。

    Args:
        model: 原始 ONNX 模型。
        target_opset: 目标 opset 版本。

    Returns:
        转换后的模型（无需转换时原样返回）。
    """
    from onnx import version_converter

    current_opset = None
    for opset_import in model.opset_import:
        if opset_import.domain == "" or opset_import.domain == "ai.onnx":
            current_opset = opset_import.version
            break

    if current_opset is None:
        print("[警告] 无法确定当前 opset 版本")
        return model

    if current_opset <= target_opset:
        print(f"[信息] 当前 opset {current_opset} <= 目标 opset {target_opset}，无需转换")
        return model

    print(f"[转换] opset {current_opset} -> {target_opset}")
    try:
        return version_converter.convert_version(model, target_opset)
    except Exception as exc:
        print(f"[警告] opset 转换失败: {exc}")
        print("[警告] 将使用原始模型继续")
        return model


def find_split_index(model: Any, split_node_name: str | None = None) -> int:
    """找到 decoder 部分的起始节点下标（即 encoder 与 decoder 的切分边界）。

    Args:
        model: 完整的 ONNX 模型。
        split_node_name: 手动指定的 decoder 起始节点名称（可选）。

    Returns:
        decoder 起始节点在 ``graph.node`` 中的下标；该下标之前的节点属于 encoder。

    Raises:
        ValueError: 无法定位切分节点。
    """
    graph = model.graph

    if split_node_name:
        for idx, node in enumerate(graph.node):
            if node.name == split_node_name:
                print(f"[信息] 手动指定 decoder 起始节点: {node.name} (index={idx})")
                return idx
        raise ValueError(f"未找到指定切分节点: {split_node_name}")

    for idx, node in enumerate(graph.node):
        name = node.name.lower()
        if "/decoder/" in name or name.startswith("decoder"):
            print(f"[信息] 找到第一个 decoder 节点: {node.name} (index={idx})")
            return idx

    print("[警告] 未找到明确的 '/decoder/' 节点，尝试关键字搜索...")
    for idx, node in enumerate(graph.node):
        name = node.name.lower()
        if any(keyword in name for keyword in ("decoder", "query_embed", "tgt")):
            print(f"[信息] 找到候选切分节点: {node.name} (index={idx})")
            return idx

    raise ValueError(
        "无法自动找到 decoder 起始节点。"
        "请使用 --split-node 手动指定节点名，"
        "或使用 inspect_onnx.py 检查模型结构。"
    )


def compute_boundary(graph: Any, split_index: int) -> list[str]:
    """计算 encoder 与 decoder 之间的边界张量。

    边界张量 = 由 encoder 侧节点产生、被 decoder 侧节点消费的张量。它们既是
    encoder 的输出，也是 decoder 的输入。

    Args:
        graph: ONNX 计算图。
        split_index: decoder 起始节点下标。

    Returns:
        边界张量名称列表（按 decoder 节点中的消费顺序）。
    """
    producer: dict[str, int] = {}
    for idx, node in enumerate(graph.node):
        for output in node.output:
            if output:
                producer[output] = idx

    boundary: list[str] = []
    for node in graph.node[split_index:]:
        for tensor in node.input:
            if not tensor or tensor in boundary:
                continue
            producer_index = producer.get(tensor)
            if producer_index is not None and producer_index < split_index:
                boundary.append(tensor)
    return boundary


def extract_split_models(
    input_path: Path,
    encoder_path: Path,
    decoder_path: Path,
    target_opset: int = 17,
    split_node_name: str | None = None,
) -> tuple[Any, Any]:
    """把完整 ONNX 模型切分为 encoder 和 decoder 两个独立模型。

    Args:
        input_path: 完整 ONNX 模型路径。
        encoder_path: encoder 模型输出路径。
        decoder_path: decoder 模型输出路径。
        target_opset: 目标 opset 版本。
        split_node_name: 手动指定的 decoder 起始节点名称（可选）。

    Returns:
        (encoder_model, decoder_model) 元组（已从保存的文件重新加载）。

    Raises:
        ValueError: 找不到切分点或边界张量。
    """
    import onnx
    from onnx.utils import extract_model

    model = onnx.load(str(input_path))
    model = convert_opset_version(model, target_opset)

    split_index = find_split_index(model, split_node_name)
    boundary = compute_boundary(model.graph, split_index)
    if not boundary:
        raise ValueError("未找到 encoder 与 decoder 的边界张量，切分点可能不正确")

    print(f"[信息] 切分点: 第 {split_index} 个节点之前属于 encoder，之后属于 decoder")
    print(f"[信息] 边界张量 ({len(boundary)} 个):")
    for tensor in boundary:
        print(f"    - {tensor}")

    graph = model.graph
    graph_input_names = [value_info.name for value_info in graph.input]
    graph_output_names = [value_info.name for value_info in graph.output]

    # extract_model 只接受文件路径，先把（可能转换过 opset 的）模型落到临时文件。
    # 临时文件放在输出目录下：某些环境（容器/沙箱）不允许写系统临时目录。
    tmp_path = encoder_path.parent / f".{encoder_path.stem}_{uuid.uuid4().hex}.onnx"
    try:
        onnx.save(model, str(tmp_path))
        extract_model(
            str(tmp_path),
            str(encoder_path),
            input_names=graph_input_names,
            output_names=boundary,
        )
        extract_model(
            str(tmp_path),
            str(decoder_path),
            input_names=boundary,
            output_names=graph_output_names,
        )
    finally:
        tmp_path.unlink(missing_ok=True)

    return onnx.load(str(encoder_path)), onnx.load(str(decoder_path))


def verify_split(
    original_model_path: Path,
    encoder_model_path: Path,
    decoder_model_path: Path,
    test_image_path: Path | None = None,
) -> bool:
    """验证切分后的模型输出是否与原模型一致。

    Args:
        original_model_path: 原始模型路径。
        encoder_model_path: encoder 模型路径。
        decoder_model_path: decoder 模型路径。
        test_image_path: 测试图片路径（可选）。

    Returns:
        验证是否通过。
    """
    import onnxruntime as ort

    print("[验证] 开始验证切分后的模型...")

    if test_image_path and test_image_path.is_file():
        try:
            from PIL import Image

            img = Image.open(test_image_path).convert("RGB")
            img = img.resize((512, 512))
            test_input = np.array(img).astype(np.float32)
            test_input = test_input.transpose(2, 0, 1)[np.newaxis] / 255.0
        except Exception as exc:
            print(f"[警告] 无法加载测试图片 ({exc})，使用随机输入")
            test_input = np.random.randn(1, 3, 512, 512).astype(np.float32)
    else:
        test_input = np.random.randn(1, 3, 512, 512).astype(np.float32)

    original_session = ort.InferenceSession(
        str(original_model_path),
        providers=["CPUExecutionProvider"],
    )
    original_input_name = original_session.get_inputs()[0].name
    original_outputs = original_session.run(None, {original_input_name: test_input})

    encoder_session = ort.InferenceSession(
        str(encoder_model_path),
        providers=["CPUExecutionProvider"],
    )

    encoder_input_name = encoder_session.get_inputs()[0].name
    encoder_outputs = encoder_session.run(None, {encoder_input_name: test_input})

    decoder_session = ort.InferenceSession(
        str(decoder_model_path),
        providers=["CPUExecutionProvider"],
    )

    decoder_inputs = {
        inp.name: encoder_outputs[i]
        for i, inp in enumerate(decoder_session.get_inputs())
    }
    decoder_outputs = decoder_session.run(None, decoder_inputs)

    all_close = True
    for i, (orig_out, dec_out) in enumerate(zip(original_outputs, decoder_outputs)):
        orig_out = np.asarray(orig_out)
        dec_out = np.asarray(dec_out)

        if orig_out.shape != dec_out.shape:
            print(f"[错误] 输出 {i} 形状不匹配: {orig_out.shape} vs {dec_out.shape}")
            all_close = False
            continue

        max_diff = np.max(np.abs(orig_out - dec_out))
        mean_diff = np.mean(np.abs(orig_out - dec_out))
        is_close = np.allclose(orig_out, dec_out, rtol=1e-3, atol=1e-5)

        status = "✓" if is_close else "✗"
        print(f"  {status} 输出 {i}: max_diff={max_diff:.6f}, mean_diff={mean_diff:.6f}")

        if not is_close:
            all_close = False

    return all_close


def main(argv: list[str] | None = None) -> int:
    """脚本入口。

    Args:
        argv: 命令行参数列表。

    Returns:
        退出码：0 成功，1 失败。
    """
    args = build_parser().parse_args(argv)

    input_path = args.input.expanduser().resolve()
    if not input_path.is_file():
        print(f"[错误] 输入模型不存在: {input_path}", file=sys.stderr)
        return 1

    if args.encoder_output and args.decoder_output:
        encoder_path = args.encoder_output.expanduser().resolve()
        decoder_path = args.decoder_output.expanduser().resolve()
    elif args.output_dir:
        output_dir = args.output_dir.expanduser().resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        encoder_path = output_dir / "encoder.onnx"
        decoder_path = output_dir / "decoder.onnx"
    else:
        encoder_path = input_path.parent / f"{input_path.stem}_encoder.onnx"
        decoder_path = input_path.parent / f"{input_path.stem}_decoder.onnx"

    print("=" * 72)
    print("RF-DETR ONNX 模型切分工具")
    print("=" * 72)
    print(f"  输入模型   : {input_path}")
    print(f"  Encoder 输出: {encoder_path}")
    print(f"  Decoder 输出: {decoder_path}")
    print("-" * 72)

    print("[1/5] 加载并切分 ONNX 模型...")
    try:
        encoder_path.parent.mkdir(parents=True, exist_ok=True)
        decoder_path.parent.mkdir(parents=True, exist_ok=True)
        encoder_model, decoder_model = extract_split_models(
            input_path,
            encoder_path,
            decoder_path,
            args.target_opset,
            args.split_node,
        )
    except Exception as exc:
        print(f"[错误] 模型切分失败: {exc}", file=sys.stderr)
        return 1

    print("[2/5] 优化 decoder：把 6D 采样链路改写为 <=4D（RKNN 兼容）...")
    if args.no_fix_6d:
        print("  [跳过] --no-fix-6d：保留 6D 张量，RKNN 转换会以 free(): invalid next size 崩溃", file=sys.stderr)
    else:
        from onnx import load as onnx_load
        from onnx import save as onnx_save
        from rewrite_decoder_6d import rewrite_decoder_6d

        decoder_model = onnx_load(str(decoder_path))
        try:
            decoder_model, rewrite_report = rewrite_decoder_6d(decoder_model)
        except ValueError as exc:
            print(f"[错误] decoder 6D 改写失败: {exc}", file=sys.stderr)
            print("       可加 --no-fix-6d 跳过改写，但 RKNN 转换与板端推理都会失败", file=sys.stderr)
            return 1
        if rewrite_report.grid_sample_count == 0:
            print("  [信息] decoder 中没有 GridSample，无需改写")
        else:
            for layer in rewrite_report.layers:
                print(
                    f"  {layer.grid_sample}: heads={layer.heads} levels={layer.levels} "
                    f"points={layer.points} 改写 {layer.removed_nodes} -> {layer.added_nodes} 个节点"
                )
            print(
                f"  最大 rank: {rewrite_report.rank_before} -> {rewrite_report.rank_after} "
                f"(删除 {rewrite_report.removed_nodes} 个节点，新增 {rewrite_report.added_nodes} 个)"
            )
            if rewrite_report.rank_after > 4:
                print(
                    "[警告] 改写后仍存在 >4 维张量，RKNN 转换可能失败；"
                    "请检查 decoder 导出结构",
                    file=sys.stderr,
                )
            onnx_save(decoder_model, str(decoder_path))
            print("  [OK] 已改写并写回 decoder.onnx")

    print("[3/5] 子图信息")
    for label, model in (("encoder", encoder_model), ("decoder", decoder_model)):
        graph = model.graph
        print(
            f"  {label}: nodes={len(graph.node)}, "
            f"inputs={len(graph.input)}, outputs={len(graph.output)}, "
            f"initializers={len(graph.initializer)}, ir_version={model.ir_version}"
        )
    for label, model, key in (
        ("encoder", encoder_model, "output"),
        ("decoder", decoder_model, "input"),
    ):
        for value_info in getattr(model.graph, key):
            shape = [
                dim.dim_value if dim.dim_value else dim.dim_param
                for dim in value_info.type.tensor_type.shape.dim
            ]
            print(f"  {label} {key}: {value_info.name} {shape}")

    print("[4/5] 保存完成")
    encoder_size_mb = encoder_path.stat().st_size / (1024 * 1024)
    decoder_size_mb = decoder_path.stat().st_size / (1024 * 1024)
    print("-" * 72)
    print(f"[完成] Encoder: {encoder_path} ({encoder_size_mb:.2f} MB)")
    print(f"[完成] Decoder: {decoder_path} ({decoder_size_mb:.2f} MB)")
    print(f"[信息] ONNX opset 版本: {args.target_opset} (rknn-toolkit2 兼容)")

    if args.verify:
        print("[5/5] 验证切分后的模型...")
        print("-" * 72)
        try:
            verify_result = verify_split(
                input_path,
                encoder_path,
                decoder_path,
                args.verify_image,
            )
        except Exception as exc:
            print(f"[错误] 验证失败: {exc}", file=sys.stderr)
            return 1
        if verify_result:
            print("[验证] ✓ 切分后的模型输出与原模型一致")
        else:
            print("[验证] ✗ 切分后的模型输出与原模型不一致", file=sys.stderr)
            return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
