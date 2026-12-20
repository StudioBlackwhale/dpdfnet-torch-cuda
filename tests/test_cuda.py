import os
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dpdfnet_torch_cuda.cuda import CudaFrameSession, _cuda_device, _Network
from dpdfnet_torch_cuda.stream import (
    DPDFNET_MODEL_SHA256,
    create_dpdfnet_input_enhancer,
)

MODEL = Path(os.getenv("DPDFNET_MODEL", "models/dpdfnet2_48khz_hr.onnx"))


class _Passthrough:
    model_sample_rate = 48000
    window_size = 960
    hop_size = 480
    signal_delay_samples = 0

    def process(self, audio, sample_rate):
        return audio

    def reset(self):
        pass


class CudaFilterTests(unittest.TestCase):
    def test_cpu_default_and_disabled_filter_do_not_prepare_cuda(self):
        with mock.patch("dpdfnet_torch_cuda.cuda.CudaFrameSession") as session:
            args = dict(sample_rate=48000, enhancer_factory=_Passthrough)
            adapter = create_dpdfnet_input_enhancer(**args)
            self.assertTrue(adapter.is_ready)
            self.assertEqual(adapter.backend, "cpu")
            self.assertIsNone(adapter.backend_warning)
            disabled = create_dpdfnet_input_enhancer(
                **args, enabled=False, cuda_device="cuda:0"
            )
            self.assertIsNone(disabled)
            session.assert_not_called()

    def test_init_failure_keeps_cpu_and_reports_once(self):
        with mock.patch(
            "dpdfnet_torch_cuda.cuda.CudaFrameSession",
            side_effect=RuntimeError("capture failed"),
        ):
            adapter = create_dpdfnet_input_enhancer(
                48000, enhancer_factory=_Passthrough, cuda_device="cuda:1"
            )
        self.assertTrue(adapter.is_ready)
        self.assertEqual(adapter.performance_snapshot()["backend"], "cpu")
        self.assertIn("capture failed", adapter.take_backend_warning())
        self.assertTrue(adapter.reset())
        self.assertIsNone(adapter.take_backend_warning())
        self.assertIsNone(adapter.take_failure())
        adapter.close()
        self.assertIsNone(adapter.backend_warning)

    def test_explicit_disable_and_invalid_device_are_respected(self):
        with mock.patch.dict(os.environ, RVC_CUDA_GRAPH="0", RVC_CUDA_GRAPH_AUTO=""):
            with self.assertRaisesRegex(RuntimeError, "explicitly disabled"):
                _cuda_device("cuda:0")
        with (
            mock.patch.dict(os.environ, RVC_CUDA_GRAPH="0", RVC_CUDA_GRAPH_AUTO="0"),
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "device_count", return_value=2),
        ):
            self.assertEqual(_cuda_device("cuda:1"), torch.device("cuda:1"))
            for name in ("cpu", "cuda:2", "cuda:256", "cuda:-1", "cuda:0:1"):
                with self.assertRaises(ValueError):
                    _cuda_device(name)

    def test_unrecognized_model_is_rejected_before_parsing(self):
        with (
            TemporaryDirectory() as root,
            mock.patch("onnx.load_model_from_string") as load,
        ):
            model = Path(root) / "unknown.onnx"
            model.write_bytes(b"not the bundled model")
            with self.assertRaisesRegex(ValueError, "bundled"):
                _Network(model, "cpu")
            load.assert_not_called()

    def test_failed_frame_retried_with_original_state_and_no_later_gpu_use(self):
        session = CudaFrameSession.__new__(CudaFrameSession)
        session.cpu = mock.Mock()
        session.warning = None
        session.backend = "cuda:1"
        outputs = ["spec_e", "state_out"]
        feed = {"state_in": np.ones(5, dtype=np.float32)}
        with mock.patch.object(
            session, "_replay", side_effect=RuntimeError("device lost")
        ) as replay:
            for _ in range(2):
                self.assertIs(session.run(outputs, feed), session.cpu.run.return_value)
            replay.assert_called_once_with(feed)
        self.assertEqual(session.cpu.run.call_args_list, [mock.call(outputs, feed)] * 2)
        self.assertEqual(session.backend, "cpu")
        self.assertIn("device lost", session.warning)


@unittest.skipUnless(
    MODEL.is_file() and torch.cuda.is_available(), "Local model and CUDA required"
)
class CudaFilterIntegrationTests(unittest.TestCase):
    def test_stream_reset_and_gpu_failure_keep_cpu_timeline(self):
        args = dict(
            sample_rate=48000,
            max_callback_frames=4800,
            wet_mix=0.7,
            model_path=MODEL,
            expected_sha256=DPDFNET_MODEL_SHA256,
        )
        cpu = create_dpdfnet_input_enhancer(**args)
        self.addCleanup(cpu.close)
        self.assertTrue(cpu.is_ready, cpu.last_error)
        rng = torch.random.get_rng_state()
        with mock.patch.dict(os.environ, RVC_CUDA_GRAPH="1"):
            gpu = create_dpdfnet_input_enhancer(**args, cuda_device="cuda:0")
        self.addCleanup(gpu.close)
        self.assertTrue(gpu.is_ready, gpu.last_error)
        self.assertEqual(gpu.backend, "cuda:0", gpu.backend_warning)
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
        self.assertEqual(gpu.latency_samples, cpu.latency_samples)

        t = np.arange(14400, dtype=np.float32) / 48000
        audio = np.asarray(0.2 * np.sin(2 * np.pi * 139 * t), dtype=np.float32)
        chunks = np.split(audio, [2063, 4800, 8400, 9400, 10337])

        def render(adapter):
            return np.concatenate([adapter.process_exact(chunk) for chunk in chunks])

        reference = render(cpu)
        result = render(gpu)
        self.assertTrue(gpu.reset_stream())
        with ThreadPoolExecutor(max_workers=1) as worker:
            np.testing.assert_array_equal(result, worker.submit(render, gpu).result())
        self.assertTrue(gpu.reset_stream())
        first = gpu.process_exact(audio[:4800])
        with mock.patch.object(
            gpu._cuda_session, "_replay", side_effect=RuntimeError("device lost")
        ):
            recovered = np.concatenate(
                (
                    first,
                    gpu.process_exact(audio[4800:9600]),
                    gpu.process_exact(audio[9600:]),
                )
            )
        self.assertEqual(gpu.backend, "cpu")
        self.assertTrue(gpu.is_ready)
        self.assertIn("device lost", gpu.take_backend_warning())
        self.assertIsNone(gpu.take_failure())
        for candidate in (result, recovered):
            self.assertLess(
                np.linalg.norm(candidate - reference), 0.005 * np.linalg.norm(reference)
            )
        self.assertTrue(gpu.reset_stream())
        np.testing.assert_array_equal(render(gpu), reference)


if __name__ == "__main__":
    unittest.main()
