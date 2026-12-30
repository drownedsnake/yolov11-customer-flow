"""Convert a hash-pinned Intel OMZ FP32 model to a portable trainable ONNX head."""
import argparse
import hashlib
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.request import urlopen

import numpy as np

MODEL = "person-attributes-recognition-crossroad-0230"
URL = f"https://storage.openvinotoolkit.org/repositories/open_model_zoo/2023.0/models_bin/1/{MODEL}/FP32/{MODEL}"
HASH = {"xml": "ca288994e74a27bc1912e610460054ca79165ad68c2ec555ccda2738591c1502",
        "bin": "9a2c20aa88b282219d31b67c9252cdf844d6ce387090eb676e79e284fa3a25d8"}
BASE = Path(__file__).resolve().parent / "models" / "person-attributes.onnx"


def build(source=None, output=BASE):
    from onnx import TensorProto, checker, helper, numpy_helper

    def read(ext):
        if source:
            data = Path(source).with_suffix("." + ext).read_bytes()
        else:
            with urlopen(URL + "." + ext, timeout=90) as f:
                data = f.read(4_000_000)
        if hashlib.sha256(data).hexdigest() != HASH[ext]:
            raise ValueError(f"Intel 模型的 {ext} 校验失败。")
        return data

    layers = ET.fromstring(read("xml"))
    weights = read("bin")
    links = {}
    for edge in layers.findall("edges/edge"):
        links.setdefault(edge.get("to-layer"), {})[int(edge.get("to-port"))] = edge.get("from-layer")
    nodes, params = [], []
    numeric = lambda val: [int(i) for i in val.split(",")]
    ops = {"Subtract": "Sub", "Multiply": "Mul", "Add": "Add", "ReLU": "Relu", "Concat": "Concat",
           "Convolution": "Conv", "MaxPool": "MaxPool"}
    name = lambda ix: {"0": "bgr", "345": "features"}.get(ix, "v" + ix)
    for layer in layers.findall("layers/layer"):
        ix, kind = layer.get("id"), layer.get("type")
        if kind == "Parameter" or (int(ix) > 345 and ix != "358"):
            continue
        d = layer.find("data")
        if kind == "Const":
            value = np.frombuffer(weights, dtype="<f4", count=int(d.get("size")) // 4,
                                  offset=int(d.get("offset"))).reshape(numeric(d.get("shape")))
            if ix == "358":
                params.append(numpy_helper.from_array(value[:1], "male_weight"))
            else:
                params.append(numpy_helper.from_array(value, name(ix)))
            continue
        attrs = {}
        if kind in {"MaxPool", "Convolution"}:
            attrs.update(strides=numeric(d.get("strides")), dilations=numeric(d.get("dilations")),
                         pads=numeric(d.get("pads_begin")) + numeric(d.get("pads_end")))
            if kind == "MaxPool":
                attrs.update(kernel_shape=numeric(d.get("kernel")))
        if kind == "Concat":
            attrs["axis"] = int(d.get("axis"))
        args = [name(v) for _, v in sorted(links[ix].items())]
        nodes.append(helper.make_node(ops[kind], args, [name(ix)], **attrs))
    params.append(numpy_helper.from_array(np.zeros(1, np.float32), "male_bias"))
    nodes.extend([helper.make_node("Conv", ["features", "male_weight", "male_bias"], ["maps"]),
                  helper.make_node("ReduceMax", ["maps"], ["score"], axes=[2, 3], keepdims=1),
                  helper.make_node("Sigmoid", ["score"], ["male"])])
    def tensor(key, shape):
        return helper.make_tensor_value_info(key, TensorProto.FLOAT, ["batch", *shape])
    graph = helper.make_graph(nodes, "Flow26 · OMZ 0230", [tensor("bgr", [3, 160, 80])],
                              [tensor("male", [1, 1, 1]), tensor("features", [256, 10, 5])], params)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    helper.set_model_props(model, {"source": URL, "format": "flow26-appearance-1",
                                   "change": "Single attribute, variable batch, trainable bias and feature map"})
    checker.check_model(model, full_check=True)
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_bytes(model.SerializeToString())
    print(output.name, hashlib.sha256(output.read_bytes()).hexdigest())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", help="Local path to the official FP32 .xml with a matching .bin")
    build(ap.parse_args().source)
