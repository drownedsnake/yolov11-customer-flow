"""Build a single-class, standard YOLO detection head from a pinned YOLO26n export."""

import argparse
import hashlib
import os
import tempfile
from pathlib import Path
from urllib.request import urlopen

import numpy as np

DEFAULT_MODEL = Path(__file__).resolve().parent / "models" / "flow26n-person.onnx"
REVISION = "6c1b114f925ab6787853a2f02638de41386330ae"
URL = f"https://huggingface.co/qtpose/yolo26n-detect-onnx/resolve/{REVISION}/yolo26n_detect.onnx"
SOURCE_SHA256 = "d44b4132e0da13402742ca1abbe56a275af79eac704889b1b96bc62dd8046000"


def specialize(source):
    """Keep COCO class 0 at all three strides. Preserve the entire regression branch."""
    if hashlib.sha256(source).hexdigest() != SOURCE_SHA256:
        raise ValueError("源模型校验失败，请使用指定版本的 yolo26n_detect.onnx。")
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    model = onnx.load_model_from_string(source)
    graph = model.graph
    tensors = {t.name: t for t in graph.initializer}
    nodes = {n.output[0]: n for n in graph.node}
    prefix = "/model/model.23/"
    for scale in range(3):
        for kind in ("weight", "bias"):
            tensor = tensors[f"model.model.23.cv3.{scale}.2.{kind}"]
            tensor.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(tensor)[:1], tensor.name))
        shape = nodes[f"{prefix}Constant_{scale+3}_output_0"].attribute[0].t
        shape.CopyFrom(numpy_helper.from_array(np.array([1, 1, -1], dtype=np.int64)))

    # The fixed upstream NMS would discard low scores needed for tracking.
    # Emit [cx,cy,w,h,person] before NMS like a standard one-class YOLO ONNX.
    score = prefix + "Sigmoid_output_0"
    del graph.node[list(graph.node).index(nodes[score]) + 1:]
    lo, hi = prefix + "Sub_output_0", prefix + "Add_1_output_0"
    stride = prefix + "Constant_14_output_0"
    graph.initializer.append(numpy_helper.from_array(np.float32(0.5), "half"))
    graph.node.extend([
        helper.make_node("Add", [lo, hi], ["sum_xy"]),
        helper.make_node("Mul", ["sum_xy", "half"], ["center"]),
        helper.make_node("Sub", [hi, lo], ["size"]),
        helper.make_node("Concat", ["center", "size"], ["grid_box"], axis=1),
        helper.make_node("Mul", ["grid_box", stride], ["pixel_box"]),
        helper.make_node("Concat", ["pixel_box", score], ["output0"], axis=1),
    ])
    # Remove obsolete corner-box concatenation and rescaling.
    used = {"output0"}
    for i in reversed(range(len(graph.node))):
        node = graph.node[i]
        if used.isdisjoint(node.output):
            del graph.node[i]
        else:
            used.update(node.input)
    graph.output[0].CopyFrom(helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 5, 8400]))
    meta = {p.key: p.value for p in model.metadata_props}
    meta.update(description="Flow26n Person | YOLO26n COCO person-only head, no retraining",
                names="{0: 'person'}", args="{'nms': False, 'batch': 1, 'dynamic': False}",
                source=URL, source_sha256=SOURCE_SHA256, output_format="cxcywh_score")
    helper.set_model_props(model, meta)
    onnx.checker.check_model(model, full_check=True)
    return model.SerializeToString()


def build(output=DEFAULT_MODEL, source=None):
    if source is None:
        print("下载并校验 YOLO26n 基础权重…", flush=True)
        with urlopen(URL, timeout=90) as response:
            raw = response.read(10_000_000)
    else:
        if Path(source).resolve() == output.resolve():
            raise ValueError("请用不同的路径保存生成的模型。")
        raw = Path(source).read_bytes()
    data = specialize(raw)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as f:
        temp = Path(f.name)
    try:
        temp.write_bytes(data)
        os.replace(temp, output)
    finally:
        temp.unlink(missing_ok=True)
    print(f"{output}  SHA256 {hashlib.sha256(data).hexdigest()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Use a previously downloaded, unmodified base export")
    parser.add_argument("--output", type=Path, default=DEFAULT_MODEL)
    args = parser.parse_args()
    build(args.output, args.source)
