import io
import unittest
from unittest.mock import Mock, call, patch

import gpu_probe


class ProbeTests(unittest.TestCase):
    def setUp(self):
        self.torch, self.vision = Mock(), Mock()
        self.torch.version.cuda = "12.8"
        self.torch.cuda.is_available.return_value = True
        self.torch.cuda.device_count.return_value = 1
        self.torch.cuda.get_device_name.side_effect = lambda i: f"GPU {i}"
        self.torch.cuda.mem_get_info.side_effect = lambda i: [(300, 1600), (600, 800)][i]
        self.torch.backends.cudnn.is_acceptable.return_value = True
        self.torch.isfinite.return_value.all.return_value.item.return_value = True
        self.vision.ops.nms.return_value.tolist.return_value = [0, 2]
        self.enterContext(patch.object(gpu_probe.sys, "platform", "linux"))
        self.enterContext(patch.object(gpu_probe.sys, "stderr", io.StringIO()))
        self.libs = self.enterContext(patch.object(gpu_probe, "_libraries", return_value=(self.torch, self.vision)))

    def test_missing_windows_driver_skips_torch_import(self):
        with patch.object(gpu_probe.sys, "platform", "win32"), patch.object(
            gpu_probe.ctypes, "WinDLL", create=True, side_effect=OSError("missing")
        ):
            result = gpu_probe.probe()
        self.assertEqual(result["device"], "cpu")
        self.assertIn("驱动", result["reason"])
        self.libs.assert_not_called()

    def test_windows_driver_init_fails(self):
        with patch.object(gpu_probe.sys, "platform", "win32"), patch.object(
            gpu_probe.ctypes, "WinDLL", create=True
        ) as dll:
            dll.return_value.cuInit.return_value = 35
            self.assertIn("35", gpu_probe.probe()["reason"])
        self.libs.assert_not_called()

    def test_corrupt_libraries(self):
        self.libs.side_effect = OSError("DLL load failed")
        self.assertIn("组件加载失败", gpu_probe.probe()["reason"])

    def test_cpu_wheel_and_unavailable_gpu(self):
        self.torch.version.cuda = None
        self.assertEqual(gpu_probe.probe()["device"], "cpu")
        self.torch.version.cuda = "12.8"
        self.torch.cuda.is_available.return_value = False
        self.assertEqual(gpu_probe.probe()["device"], "cpu")
        self.torch.cuda.set_device.assert_not_called()

    def test_rank_by_free_memory_not_total_memory(self):
        self.torch.cuda.device_count.return_value = 2
        result = gpu_probe.probe()
        self.assertEqual((result["device"], result["index"], result["name"]), ("cuda", 1, "GPU 1"))
        self.assertEqual(result["free_bytes"], 600)
        self.assertEqual(self.torch.cuda.set_device.call_args_list, [call(0), call(1)])
        self.assertEqual(self.torch.cuda.synchronize.call_args_list, [call(0), call(1)])
        conv = self.torch.nn.functional.conv2d.return_value
        self.assertEqual(conv.square.return_value.mean.return_value.backward.call_count, 2)
        self.assertEqual(self.vision.ops.nms.call_count, 2)

    def test_failing_first_card_does_not_hide_second(self):
        self.torch.cuda.device_count.return_value = 2
        self.torch.cuda.set_device.side_effect = [RuntimeError("bad kernel"), None]
        self.assertEqual(gpu_probe.probe()["index"], 1)
        self.torch.cuda.mem_get_info.assert_called_once_with(1)

    def test_nonfinite_gradients_or_wrong_nms_fail_card(self):
        finite = self.torch.isfinite.return_value.all.return_value.item
        finite.return_value = False
        self.assertEqual(gpu_probe.probe()["device"], "cpu")
        self.vision.ops.nms.assert_not_called()
        finite.return_value = True
        self.vision.ops.nms.return_value.tolist.return_value = [0, 1]
        self.assertEqual(gpu_probe.probe()["device"], "cpu")

    def test_async_cuda_error_drops_only_the_bad_card(self):
        self.torch.cuda.device_count.return_value = 2
        self.torch.cuda.synchronize.side_effect = [None, RuntimeError("CUDA failure")]
        self.assertEqual(gpu_probe.probe()["index"], 0)
