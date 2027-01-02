"""Build offline alternatives from immutable, hash-checked upstream releases."""
from pathlib import Path
import hashlib
import json
import os
import shutil
import tempfile
from urllib.request import urlopen

import numpy as np

HERE = Path(__file__).resolve().parent / "models"
INTEL = "person-attributes-recognition-crossroad-0238"
URL = f"https://storage.openvinotoolkit.org/repositories/open_model_zoo/2023.0/models_bin/1/{INTEL}/FP32/{INTEL}"
YOLO = "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26s.pt"
HASHES = {
    "xml": "402745230f7ea71608a07095e3fa081dbd0423c38eaadbde7a04b68c067a7a2b",
    "bin": "92515c4b98fd4b167c94a2c01568b41b7b7ebc70a65898806a27e34a7f07fb35",
    "pt": "646f8bc3fe0a656803d95c294f7852321748cb29d13466a1af8862e2db384a1b",
}


def source(ext, path=None):
    url = YOLO if ext == "pt" else URL + "." + ext
    with (Path(path).open("rb") if path else urlopen(url, timeout=180)) as stream:
        content = stream.read(90_000_000)
    if hashlib.sha256(content).hexdigest() != HASHES[ext]:
        raise ValueError(f"Source verification failed: {ext}")
    return content


def convert(xml, weights, output):
    """Translate only the official FP32 IR. Two-way softmax -> sigmoid(logit1-logit0)."""
    import xml.etree.ElementTree as ET
    from onnx import TensorProto, checker, helper, numpy_helper, save
    layers = ET.fromstring(xml)
    links = {}
    for edge in layers.findall("edges/edge"):
        links.setdefault(edge.get("to-layer"), {})[int(edge.get("to-port"))] = edge.get("from-layer")
    ops = {"Subtract": "Sub", "Add": "Add", "ReLU": "Relu", "Concat": "Concat",
           "Convolution": "Conv", "MaxPool": "MaxPool", "AvgPool": "AveragePool"}
    nodes, params = [], []
    def name(ix):
        return {"0": "bgr", "502": "features"}.get(ix, "v"+ix)
    def numbers(value):
        return list(map(int, value.split(",")))
    for layer in layers.findall("layers/layer"):
        ix, kind, d = layer.get("id"), layer.get("type"), layer.find("data")
        if kind == "Parameter" or (int(ix) > 500 and ix not in ("505", "507")):
            continue
        if kind == "Const":
            value = np.frombuffer(weights, dtype="<f4", count=int(d.get("size"))//4,
                                  offset=int(d.get("offset"))).reshape(numbers(d.get("shape")))
            if ix == "505":
                params.append(numpy_helper.from_array((value[1]-value[0]).reshape(1, 2048, 1, 1), "male_weight"))
            elif ix == "507":
                params.append(numpy_helper.from_array(value[:, 1]-value[:, 0], "male_bias"))
            else:
                params.append(numpy_helper.from_array(value, name(ix)))
            continue
        attr = {}
        if kind in ("MaxPool", "AvgPool", "Convolution"):
            attr.update(strides=numbers(d.get("strides")), pads=numbers(d.get("pads_begin"))+numbers(d.get("pads_end")))
            if kind != "Convolution":
                attr["kernel_shape"] = numbers(d.get("kernel"))
            if kind == "AvgPool":
                attr["count_include_pad"] = int(d.get("exclude-pad") == "false")
            else:
                attr["dilations"] = numbers(d.get("dilations"))
        if kind == "Concat":
            attr["axis"] = int(d.get("axis"))
        args = [name(v) for _, v in sorted(links[ix].items())]
        nodes.append(helper.make_node(ops[kind], args, [name(ix)], **attr))
    nodes.extend([helper.make_node("GlobalAveragePool", ["v500"], ["features"]),
                  helper.make_node("Conv", ["features", "male_weight", "male_bias"], ["score"]),
                  helper.make_node("Sigmoid", ["score"], ["male"])])
    def tensor(key, shape):
        return helper.make_tensor_value_info(key, TensorProto.FLOAT, ["batch", *shape])
    graph = helper.make_graph(nodes, "Flow26 · OMZ 0238", [tensor("bgr", [3, 160, 80])],
                              [tensor("male", [1, 1, 1]), tensor("features", [2048, 1, 1])], params)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    helper.set_model_props(model, {"format": "flow26-appearance-1", "source": URL,
                                   "change": "Dynamic batch, first binary softmax as trainable sigmoid."})
    checker.check_model(model, full_check=True)
    save(model, output)


def export_yolo(pt=None):
    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false")
    from ultralytics import YOLO as Model
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "yolo26s.pt"
        path.write_bytes(source("pt", pt))
        result = Model(str(path)).export(format="onnx", imgsz=640, batch=1, dynamic=False,
                                         simplify=False, opset=17, device="cpu", end2end=False)
        shutil.copyfile(result, HERE / "yolo26s.onnx")


def pp_classifier():
    """Build a trainable positive-male head from PP-Human's positive-female channel."""
    import onnx
    from onnx import helper, numpy_helper, TensorProto
    from prepare_orientation import FORMAT

    model = onnx.load(str(HERE / "orientation.onnx"))
    if {p.key: p.value for p in model.metadata_props}.get("format") != FORMAT:
        raise ValueError("请恢复随安装包提供的朝向模型。")
    g = model.graph
    tensors = {a.name: a for a in g.initializer}
    w = numpy_helper.to_array(tensors["linear_0.w_0"])
    b = numpy_helper.to_array(tensors["linear_0.b_0"])
    if w.shape != (1280, 4) or b.shape != (4,) or g.node[-3].op_type != "Flatten":
        raise ValueError("PP-Human 特征层不匹配。")
    source = g.node[-3].input[0]
    # sigmoid(-x) = 1-sigmoid(x), not the reverse of the dataset label.
    weight = numpy_helper.from_array((-w[:, 3]).reshape(1, 1280, 1, 1), "male_weight")
    bias = numpy_helper.from_array(-b[3:], "male_bias")
    del g.node[-3:]
    del g.output[:]
    for key in ("linear_0.w_0", "linear_0.b_0"):
        g.initializer.remove(tensors[key])
    g.initializer.extend([weight, bias])
    g.node.extend([helper.make_node("Identity", [source], ["features"]),
                   helper.make_node("Conv", ["features", "male_weight", "male_bias"], ["logit"]),
                   helper.make_node("Sigmoid", ["logit"], ["male"])])
    g.output.extend([helper.make_tensor_value_info(key, TensorProto.FLOAT, ["batch", c, 1, 1])
                     for key, c in (("male", 1), ("features", 1280))])
    helper.set_model_props(model, dict(format="flow26-appearance-1", backbone="pphuman-1280",
                                        source="PP-Human LCNet 945, PA-100K balanced head"))
    onnx.checker.check_model(model, full_check=True)
    return model


def export_balanced():
    from attributes import BALANCED, _export
    preset = HERE.parent / "presets" / "appearance-balanced.json"
    head = json.loads(preset.read_text(encoding="utf8"))
    w = np.asarray(head["weight"], dtype=np.float32)
    bias = np.array([head["bias"]], dtype=np.float32)
    if (head["backbone"] != "pphuman-1280" or w.shape != (1280,) or bias.shape != (1,)
            or not np.isfinite(w).all() or not np.isfinite(bias).all()):
        raise ValueError("Invalid balanced appearance preset")
    _export(BALANCED, dict(male_weight=w.reshape(1, 1280, 1, 1), male_bias=bias))


def export_parts():
    from appearance_cues import PARTS, PARTS_SHA, PARTS_URL
    with urlopen(PARTS_URL, timeout=180) as stream:
        data = stream.read(17_000_000)
    if hashlib.sha256(data).hexdigest() != PARTS_SHA:
        raise ValueError("Invalid MediaPipe model")
    PARTS.write_bytes(data)


def export_outline(pt=None):
    """Generate the person-instance mask model. Discard export timestamp metadata."""
    import onnx
    import torch
    from ultralytics import YOLO as Model
    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false")
    url = "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n-seg.pt"
    with (Path(pt).open("rb") if pt else urlopen(url, timeout=180)) as stream:
        data = stream.read(7_000_000)
    if hashlib.sha256(data).hexdigest() != "361fbfabab285c3237700b6bb91d7ecfa602cd945fffda8dbe1242829b71e73f":
        raise ValueError("Invalid YOLO26n-seg weights")
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "yolo26n-seg.pt"
        path.write_bytes(data)
        torch.set_num_threads(1)
        result = Model(str(path)).export(format="onnx", imgsz=[384, 256], batch=1,
                                          simplify=False, opset=17, dynamic=False, device="cpu")
        m = onnx.load(result)
        del m.metadata_props[:]
        onnx.checker.check_model(m)
        (HERE / "outline.onnx").write_bytes(m.SerializeToString())


def export_retail():
    from retail_head import URL as address, SHA, VISION
    with urlopen(address, timeout=240) as stream:
        data = stream.read(100_000_000)
    if hashlib.sha256(data).hexdigest() != SHA:
        raise ValueError("Invalid visual encoder")
    VISION.write_bytes(data)


if __name__ == "__main__":
    HERE.mkdir(exist_ok=True)
    convert(source("xml"), source("bin"), HERE / "person-attributes-0238.onnx")
    export_yolo()
    export_balanced()
    export_parts()
    export_retail()
    export_outline()
