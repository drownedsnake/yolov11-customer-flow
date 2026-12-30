"""Opt out before loading ONNX Runtime and before creating its first session."""
import os

os.environ["ORT_DISABLE_TELEMETRY"] = "1"

import onnxruntime as ort

ort.disable_telemetry_events()
