"""Build the four needed outputs of a pinned PP-Human LCNet FP32 checkpoint.

The source is PaddleDetection's PPLCNet_x1_0_person_attribute_945_infer.
This converter only handles that exact archive. It reads plain FP32 tensors
without importing Paddle, running the source graph or loading pickle files.
"""
import argparse
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
import struct
import tempfile
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np

NAME = "PPLCNet_x1_0_person_attribute_945_infer"
SHA256 = "d1d28223d1ff7a1b0b1ff2e9af6747df143c228ec6e9bd78e7f91ab6b2ced5df"
URLS = (f"https://bj.bcebos.com/v1/paddledet/models/pipeline/{NAME}.zip",
        f"https://paddledet.bj.bcebos.com/models/pipeline/{NAME}.zip")
BASE = Path(__file__).resolve().parent / "models" / "orientation.onnx"
FORMAT = "flow26-pphuman-front-side-back-female-1"


def read_archive(source=None):
    errors = []
    for url in ([Path(source)] if source else URLS):
        try:
            with (url.open("rb") if source else urlopen(url, timeout=60)) as stream:
                data = stream.read(8_000_000)
            if sha256(data).hexdigest() != SHA256:
                raise ValueError(f"Wrong SHA-256 for {NAME}.zip")
            with ZipFile(BytesIO(data)) as archive:
                return archive.read(NAME + "/inference.pdiparams")
        except (OSError, ValueError) as exc:
            errors.append(str(exc))
    raise ValueError("PP-Human download or verification failed: " + " / ".join(errors))


def _weights(raw):
    # Paddle inference stores the dense, zero-LoD tensors in sorted name order.
    names = ["linear_0.w_0", "linear_0.b_0"]
    names.extend(f"conv2d_{i}.w_0" for i in range(32))
    names.extend(f"conv2d_{i}.b_0" for i in (24, 25, 28, 29))
    names.extend(f"batch_norm2d_{i}.{suffix}" for i in range(27)
                 for suffix in ("w_0", "b_0", "w_1", "w_2"))
    values = {}
    offset = 0
    for key in sorted(names):
        if raw[offset:offset+16] != bytes(16):
            raise ValueError("Unsupported Paddle tensor")
        n = struct.unpack_from("<I", raw, offset + 16)[0]
        desc = raw[offset+20:offset+20+n]
        if not desc.startswith(b"\x08\x05"):  # protobuf TensorDesc.data_type = FP32
            raise ValueError("Expected float32 parameters")
        shape = []
        i = 2
        while i < n:
            if desc[i] != 16:  # TensorDesc.dims, unpacked varint
                raise ValueError("Unexpected tensor descriptor")
            i += 1
            dim, shift = 0, 0
            while True:
                byte = desc[i]
                i += 1
                dim |= (byte & 127) << shift
                if byte < 128:
                    break
                shift += 7
            shape.append(dim)
        offset += 20+n
        tensor = np.frombuffer(raw, dtype="<f4", count=int(np.prod(shape)), offset=offset).reshape(shape)
        offset += tensor.nbytes
        values[key] = tensor
    if offset != len(raw):
        raise ValueError("Unexpected parameter length")
    return values


def convert(raw):
    import onnx
    from onnx import helper, numpy_helper

    weights = _weights(raw)
    # The archive's infer_cfg.yml orders attributes as Female, Front, Side,
    # Back at indices 22..25. Exclude all unused attributes from the export.
    weights["linear_0.w_0"] = weights["linear_0.w_0"][:, [23, 24, 25, 22]]
    weights["linear_0.b_0"] = weights["linear_0.b_0"][[23, 24, 25, 22]]
    weights["dropout_scale"] = np.array([.8], dtype=np.float32)
    nodes = []

    def op(kind, *inputs, **kwargs):
        name = f"v{len(nodes)}" if kind != "Sigmoid" else "scores"
        nodes.append(helper.make_node(kind, list(inputs), [name], **kwargs))
        return name

    def conv(x, i):
        key = f"conv2d_{i}"
        w = key + ".w_0"
        out_channels, in_channels, k, _ = weights[w].shape
        stride = 2 if i in (0, 3, 7, 11, 23) else 1
        bias = [key + ".b_0"] if key + ".b_0" in weights else []
        return op("Conv", x, w, *bias, strides=[stride]*2, pads=[k//2]*4,
                  group=out_channels if in_channels == 1 else 1)

    x = "rgb"
    bn = 0
    for i in range(31):
        if i in (24, 25, 28, 29):
            continue
        x = conv(x, i)
        stats = [f"batch_norm2d_{bn}.{suffix}" for suffix in ("w_0", "b_0", "w_1", "w_2")]
        x = op("HardSwish", op("BatchNormalization", x, *stats, epsilon=1.e-5))
        bn += 1
        if i in (23, 27):
            squeeze = op("Relu", conv(op("GlobalAveragePool", x), i+1))
            excite = op("HardSigmoid", conv(squeeze, i+2), alpha=.1666667, beta=.5)
            x = op("Mul", x, excite)
    x = op("HardSwish", conv(op("GlobalAveragePool", x), 31))
    x = op("Flatten", op("Mul", x, "dropout_scale"), axis=1)
    op("Sigmoid", op("Gemm", x, "linear_0.w_0", "linear_0.b_0"))

    def desc(name, dims):
        return helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, ["batch", *dims])

    graph = helper.make_graph(nodes, NAME, [desc("rgb", [3, 256, 192])], [desc("scores", [4])],
                              [numpy_helper.from_array(a, name) for name, a in weights.items()])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 14)], ir_version=8)
    helper.set_model_props(model, {"format": FORMAT, "source": URLS[0], "source_sha256": SHA256})
    onnx.checker.check_model(model)
    return model.SerializeToString()


def verify(blob):
    """Compare with the original unmodified Paddle graph via OpenVINO CPU FP32."""
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    sess = ort.InferenceSession(blob, sess_options=opts, providers=["CPUExecutionProvider"])
    data = np.zeros((3, 3, 256, 192), dtype=np.float32)
    grid = np.arange(3*256*192, dtype=np.float32).reshape(3, 256, 192)
    data[1] = grid % 257 / 65 - 2
    data[2] = grid % 173 / 42 - 2
    expected = [[.76340526, .23375037, .00995431, .00504832],
                [.12970255, .39671418, .04548487, .86370430],
                [.93508410, .03821691, .00097886, .57631683]]
    actual = sess.run(["scores"], {"rgb": data})[0]
    np.testing.assert_allclose(actual, expected, atol=.0003, rtol=0)


def build(source=None, output=BASE):
    blob = convert(read_archive(source))
    verify(blob)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as f:
        temp = Path(f.name)
        f.write(blob)
    try:
        os.replace(temp, output)
    finally:
        temp.unlink(missing_ok=True)
    print(f"Verified PP-Human FP32 orientation and appearance: {output} SHA256 {sha256(blob).hexdigest()}")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, help=f"Offline verified {NAME}.zip")
    parser.add_argument("--output", type=Path, default=BASE)
    args = parser.parse_args()
    build(args.source, args.output)
