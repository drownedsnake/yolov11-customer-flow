import unittest
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from unittest.mock import patch, Mock

import count_gpu
import detector
import ort_local


class CudaDetection(unittest.TestCase):
    def test_trace_requires_gpu_compute(self):
        def node(op, provider="CUDAExecutionProvider"):
            return {"cat": "Node", "args": {"provider": provider, "op_name": op}}
        self.assertFalse(count_gpu._computed([node("MemcpyFromHost"), node("Conv","CPUExecutionProvider")]))
        self.assertFalse(count_gpu._computed([node("Shape"),node("Identity"),node("MemcpyToHost")]))
        self.assertTrue(count_gpu._computed([node("Conv")]))

    def test_cpu_only_distribution_has_actionable_explanation(self):
        with patch.object(detector.ort, "get_available_providers", return_value=["CPUExecutionProvider"]):
            ort_local.prepare_cuda.cache_clear()
            with self.assertRaisesRegex(RuntimeError, "GPU 计数"):
                detector.Detector(detector.DEFAULT_MODEL, "cuda")

    def test_provider_demotion_rejected(self):
        with patch.object(detector, "prepare_cuda"), patch.object(detector.ort, "InferenceSession") as ctor:
            ctor.return_value.get_providers.return_value = ["CPUExecutionProvider"]
            with self.assertRaisesRegex(RuntimeError, "CUDA"):
                detector.Detector(detector.DEFAULT_MODEL,"cuda")

    def test_explicit_gpu_never_retries_ep_failure_on_cpu(self):
        with patch.object(detector, "prepare_cuda"), patch.object(detector.ort, "InferenceSession") as ctor:
            m=ctor.return_value
            m.get_providers.return_value=["CUDAExecutionProvider","CPUExecutionProvider"]
            m.get_inputs.return_value=[Mock(shape=[1,3,640,640],type="tensor(float)")]
            m.get_outputs.return_value=[Mock(shape=[1,84,8400])]
            m.get_modelmeta.return_value.custom_metadata_map={}
            detector.Detector(detector.DEFAULT_MODEL,"cuda")
            m.disable_fallback.assert_called_once_with()
            self.assertEqual(ctor.call_args.kwargs["providers"][0],"CUDAExecutionProvider")

    def test_probe_subprocess_isolation(self):
        def run(args,**kw):
            self.assertTrue(args[-1].endswith("路径 空格.onnx"))
            self.assertGreaterEqual(kw["timeout"], 180)
            Path(args[-2]).write_text(json.dumps({"device":"cuda","name":"GPU","reason":"ok"}))
            return Mock(returncode=0)
        with patch.object(subprocess,"run",side_effect=run):
            self.assertEqual(count_gpu.probe("路径 空格.onnx")["device"],"cuda")
        with patch.object(subprocess,"run",side_effect=subprocess.TimeoutExpired("probe",20)):
            self.assertIn("超时",count_gpu.probe()["reason"])
        with patch.object(subprocess,"run",return_value=Mock(returncode=-1)):
            self.assertEqual(count_gpu.probe()["device"],"cpu")

    @unittest.skipUnless(detector.DEFAULT_MODEL.is_file(), "needs YOLO26s")
    def test_real_cpu_profile_does_not_qualify_as_gpu(self):
        import numpy as np
        with TemporaryDirectory() as t:
            m=detector.Detector(detector.DEFAULT_MODEL, "cpu", profile_prefix=Path(t)/"cpu")
            m.detect(np.zeros((288,384,3),np.uint8),.25)
            trace=json.loads(Path(m.session.end_profiling()).read_bytes())
            self.assertTrue(any(n.get("args",{}).get("provider")=="CPUExecutionProvider" for n in trace))
            self.assertFalse(count_gpu._computed(trace))
