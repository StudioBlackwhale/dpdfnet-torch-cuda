import gc
import os
import sys
import threading
import tracemalloc
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dpdfnet_torch_cuda.stream import (
    DPDFNET_MODEL_SHA256,
    DpdfNetInputEnhancer,
    create_dpdfnet_input_enhancer,
)


class _FakeEnhancer:
    model_sample_rate = 48000
    hop_size = 480
    window_size = 960
    signal_delay_samples = 0

    def __init__(self, gain=1.0, fail_after=None):
        self.gain = float(gain)
        self.fail_after = fail_after
        self.calls = 0
        self.reset_count = 0
        self.thread_ids = set()
        self.reset()

    def reset(self):
        self.buffer = np.empty(0, dtype=np.float32)
        self.calls = 0
        self.reset_count += 1

    def process(self, chunk, sample_rate=None):
        if sample_rate != self.model_sample_rate:
            raise ValueError(f"unexpected sample rate {sample_rate}")
        if self.fail_after is not None and self.calls >= self.fail_after:
            raise RuntimeError("planned enhancement failure")
        self.calls += 1
        self.thread_ids.add(threading.get_ident())
        self.buffer = np.concatenate(
            (self.buffer, np.asarray(chunk, dtype=np.float32).reshape(-1))
        )
        output_count = 0
        if self.buffer.size >= self.window_size:
            output_count = (
                (self.buffer.size - self.window_size) // self.hop_size + 1
            ) * self.hop_size
        if output_count == 0:
            return np.empty(0, dtype=np.float32)
        output = self.buffer[:output_count] * self.gain
        self.buffer = self.buffer[output_count:]
        return output


class _DelayedFakeEnhancer:
    model_sample_rate = 48000
    hop_size = 480
    window_size = 960
    signal_delay_samples = 960

    def __init__(self, fail_after=None):
        self.fail_after = fail_after
        self.reset_count = 0
        self.reset()

    def reset(self):
        self.buffer = np.empty(0, dtype=np.float32)
        self.timeline = np.zeros(self.signal_delay_samples, dtype=np.float32)
        self.calls = 0
        self.reset_count += 1

    def process(self, chunk, sample_rate=None):
        if sample_rate != self.model_sample_rate:
            raise ValueError(f"unexpected sample rate {sample_rate}")
        if self.fail_after is not None and self.calls >= self.fail_after:
            raise RuntimeError("planned delayed enhancement failure")
        self.calls += 1
        chunk = np.asarray(chunk, dtype=np.float32).reshape(-1)
        self.buffer = np.concatenate((self.buffer, chunk))
        self.timeline = np.concatenate((self.timeline, chunk))
        output_count = 0
        if self.buffer.size >= self.window_size:
            output_count = (
                (self.buffer.size - self.window_size) // self.hop_size + 1
            ) * self.hop_size
        if output_count == 0:
            return np.empty(0, dtype=np.float32)
        output = self.timeline[:output_count].copy()
        self.timeline = self.timeline[output_count:]
        self.buffer = self.buffer[output_count:]
        return output


def _timeline(start, count):
    indices = np.arange(start, start + count, dtype=np.int64)
    return ((indices % 997) / 997.0 - 0.5).astype(np.float32)


def _expected_delayed(start, count, delay, gain=1.0):
    result = np.zeros(count, dtype=np.float32)
    first_source = max(0, start - delay)
    first_output = max(0, delay - start)
    available = count - first_output
    if available > 0:
        result[first_output:] = _timeline(first_source, available) * gain
    return result


class DpdfNetInputEnhancerTests(unittest.TestCase):
    def _adapter(
        self,
        sample_rate=48000,
        gain=1.0,
        wet_mix=1.0,
        mix_fade_ms=20.0,
        fail_after=None,
        max_callback_frames=65536,
    ):
        fake = _FakeEnhancer(gain=gain, fail_after=fail_after)
        adapter = DpdfNetInputEnhancer(
            max_callback_frames=max_callback_frames,
            wet_mix=wet_mix,
            mix_fade_ms=mix_fade_ms,
            enhancer_factory=lambda: fake,
        )
        self.assertTrue(adapter.initialize(sample_rate), adapter.last_error)
        return adapter, fake

    def test_disabled_factory_does_not_load_or_create_enhancer(self):
        calls = []
        result = create_dpdfnet_input_enhancer(
            enabled=False,
            sample_rate=48000,
            enhancer_factory=lambda: calls.append(True),
        )
        self.assertIsNone(result)
        self.assertEqual(calls, [])

    def test_missing_model_is_unavailable_and_preserves_zero_latency_input(self):
        with TemporaryDirectory() as directory:
            missing = Path(directory) / "missing.onnx"
            adapter = DpdfNetInputEnhancer(model_path=missing)
            self.assertFalse(adapter.initialize(48000))
            self.assertFalse(adapter.is_ready)
            self.assertEqual(adapter.latency_samples, 0)
            audio = _timeline(0, 2048)
            np.testing.assert_array_equal(adapter.process_exact(audio), audio)

    def test_model_sha256_is_checked_before_session_creation(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.onnx"
            path.write_bytes(b"not an onnx model")
            calls = []
            adapter = DpdfNetInputEnhancer(
                model_path=path,
                expected_sha256="0" * 64,
                enhancer_factory=None,
            )
            self.assertFalse(adapter.initialize(48000))
            self.assertIn("SHA-256 mismatch", adapter.last_error)
            self.assertEqual(calls, [])

    def test_arbitrary_chunks_preserve_exact_order_and_count(self):
        adapter, _ = self._adapter(gain=2.0)
        sizes = [64, 128, 256, 480, 512, 960, 137, 509, 31, 1000, 777, 2048, 19]
        offset = 0
        for size in sizes:
            audio = _timeline(offset, size)
            output = adapter.process_exact(audio)
            self.assertEqual(output.shape, audio.shape)
            expected = _expected_delayed(
                offset, size, adapter.latency_samples, gain=2.0
            )
            np.testing.assert_allclose(output, expected, atol=1e-6)
            offset += size
        self.assertTrue(adapter.is_ready, adapter.last_error)

    def test_ten_minute_random_timeline_has_no_drop_duplicate_or_reorder(self):
        sample_rate = 48000
        total_samples = sample_rate * 60 * 10
        adapter, _ = self._adapter(sample_rate=sample_rate, gain=1.0)
        required = [64, 128, 256, 480, 512, 960]
        rng = np.random.default_rng(20260724)
        offset = 0
        chunk_index = 0
        output_total = 0
        while offset < total_samples:
            if chunk_index < len(required):
                size = required[chunk_index]
            else:
                size = int(rng.integers(4096, 65537))
            size = min(size, total_samples - offset)
            audio = _timeline(offset, size)
            output = adapter.process_exact(audio)
            expected = _expected_delayed(
                offset, size, adapter.latency_samples, gain=1.0
            )
            np.testing.assert_allclose(output, expected, atol=1e-6)
            output_total += output.size
            offset += size
            chunk_index += 1
        self.assertEqual(output_total, total_samples)
        self.assertTrue(adapter.is_ready, adapter.last_error)

    def test_supported_sample_rates_keep_exact_device_rate_lengths(self):
        for sample_rate in (44100, 48000, 96000):
            with self.subTest(sample_rate=sample_rate):
                adapter, _ = self._adapter(
                    sample_rate=sample_rate,
                    max_callback_frames=int(sample_rate * 0.8),
                )
                rng = np.random.default_rng(sample_rate)
                total_in = 0
                total_out = 0
                max_depth = 0
                target = sample_rate * 60
                while total_in < target:
                    size = min(
                        int(rng.integers(64, int(sample_rate * 0.8) + 1)),
                        target - total_in,
                    )
                    output = adapter.process_exact(np.zeros(size, dtype=np.float32))
                    self.assertEqual(output.size, size)
                    total_in += size
                    total_out += output.size
                    max_depth = max(max_depth, adapter.fifo_depth_samples)
                self.assertEqual(total_out, total_in)
                self.assertEqual(adapter.sample_rate, sample_rate)
                self.assertTrue(adapter.is_ready, adapter.last_error)
                self.assertLess(max_depth, 8 * sample_rate)

    def test_dry_wet_and_intermediate_mix_are_time_aligned(self):
        adapters = [self._adapter(wet_mix=mix, gain=1.0)[0] for mix in (0.0, 0.5, 1.0)]
        offset = 0
        for size in (64, 512, 960, 137, 4096, 777):
            audio = _timeline(offset, size)
            outputs = [adapter.process_exact(audio) for adapter in adapters]
            np.testing.assert_allclose(outputs[0], outputs[1], atol=1e-6)
            np.testing.assert_allclose(outputs[1], outputs[2], atol=1e-6)
            offset += size

    def test_mix_change_uses_short_sample_ramp_without_click(self):
        adapter, _ = self._adapter(wet_mix=0.0, gain=0.0, mix_fade_ms=10.0)
        adapter.process_exact(np.ones(adapter.latency_samples + 2000, dtype=np.float32))
        adapter.set_mix(1.0, fade_ms=10.0)
        output = adapter.process_exact(np.ones(2000, dtype=np.float32))
        steps = np.abs(np.diff(output))
        self.assertLess(float(steps.max()), 0.01)
        self.assertGreater(float(output[0]), 0.9)
        self.assertLess(float(output[600]), 1e-5)

    def test_runtime_failure_crossfades_to_aligned_dry_without_reset(self):
        adapter, fake = self._adapter(
            wet_mix=1.0,
            gain=0.0,
            mix_fade_ms=2.0,
            fail_after=3,
            max_callback_frames=2048,
        )
        reset_count = fake.reset_count
        outputs = []
        for _ in range(12):
            outputs.append(adapter.process_exact(np.ones(480, dtype=np.float32)))
        output = np.concatenate(outputs)
        self.assertTrue(adapter.failed)
        self.assertEqual(fake.reset_count, reset_count)
        self.assertLess(float(np.max(np.abs(np.diff(output)))), 0.05)
        self.assertGreater(float(output[-1]), 0.99)

    def test_model_signal_delay_is_removed_before_dry_wet_mix(self):
        fake = _DelayedFakeEnhancer()
        adapter = DpdfNetInputEnhancer(
            max_callback_frames=4096,
            wet_mix=0.5,
            enhancer_factory=lambda: fake,
        )
        self.assertTrue(adapter.initialize(48000), adapter.last_error)
        self.assertEqual(adapter.model_signal_delay_samples, 960)
        self.assertEqual(
            adapter.latency_samples,
            adapter.delivery_latency_samples + 960,
        )
        offset = 0
        for size in (64, 128, 256, 480, 512, 960, 137, 2048, 777, 4096):
            audio = _timeline(offset, size)
            output = adapter.process_exact(audio)
            expected = _expected_delayed(offset, size, adapter.latency_samples)
            np.testing.assert_allclose(output, expected, atol=1e-6)
            offset += size

    def test_delayed_model_failure_does_not_skip_source_timeline(self):
        fake = _DelayedFakeEnhancer(fail_after=3)
        adapter = DpdfNetInputEnhancer(
            max_callback_frames=2048,
            wet_mix=1.0,
            mix_fade_ms=2.0,
            enhancer_factory=lambda: fake,
        )
        self.assertTrue(adapter.initialize(48000), adapter.last_error)
        reset_count = fake.reset_count
        offset = 0
        for size in (480,) * 14:
            audio = _timeline(offset, size)
            output = adapter.process_exact(audio)
            expected = _expected_delayed(offset, size, adapter.latency_samples)
            np.testing.assert_allclose(output, expected, atol=1e-6)
            offset += size
        self.assertTrue(adapter.failed)
        self.assertEqual(fake.reset_count, reset_count)

    def test_reset_only_occurs_at_explicit_stream_boundary(self):
        adapter, fake = self._adapter()
        initial_resets = fake.reset_count
        for block in (
            np.zeros(480, dtype=np.float32),
            np.ones(480, dtype=np.float32),
            np.zeros(4800, dtype=np.float32),
        ):
            adapter.process_exact(block)
        self.assertEqual(fake.reset_count, initial_resets)
        self.assertTrue(adapter.reset())
        self.assertEqual(fake.reset_count, initial_resets + 1)

    def test_close_and_reinitialize_builds_one_new_instance(self):
        instances = []

        def factory():
            instance = _FakeEnhancer()
            instances.append(instance)
            return instance

        adapter = DpdfNetInputEnhancer(
            max_callback_frames=4800,
            enhancer_factory=factory,
        )
        self.assertTrue(adapter.initialize(48000))
        first = instances[-1]
        adapter.process_exact(np.zeros(4800, dtype=np.float32))
        self.assertIs(adapter._enhancer, first)
        adapter.close()
        closed_stats = adapter.performance_snapshot()
        self.assertEqual(closed_stats["blocks"], 0)
        self.assertEqual(closed_stats["fifo_depth_samples"], 0)
        self.assertEqual(closed_stats["latency_samples"], 0)
        self.assertIsNone(adapter._enhancer)
        self.assertTrue(adapter.initialize(44100))
        self.assertEqual(len(instances), 2)
        self.assertIsNot(adapter._enhancer, first)

    def test_thirty_minute_state_is_bounded_and_does_not_drift(self):
        sample_rate = 48000
        adapter, _ = self._adapter(
            sample_rate=sample_rate,
            wet_mix=0.0,
            max_callback_frames=8192,
        )
        rng = np.random.default_rng(20260725)
        total_target = sample_rate * 60 * 30
        snapshot_interval = sample_rate * 5
        next_snapshot = snapshot_interval
        snapshots = []
        total = 0
        thread_count_before = threading.active_count()
        tracemalloc.start()
        gc.collect()
        memory_before = tracemalloc.get_traced_memory()[0]

        while total < total_target:
            count = min(int(rng.integers(64, 8193)), total_target - total)
            block = _timeline(total, count)
            output = adapter.process_exact(block)
            self.assertEqual(output.size, block.size)
            np.testing.assert_array_equal(
                output,
                _expected_delayed(total, count, adapter.latency_samples),
            )
            total += output.size
            while total >= next_snapshot:
                stats = adapter.performance_snapshot()
                snapshots.append(
                    {
                        "microphone_input_total_samples": total,
                        "dpdfnet_input_total_samples": stats["input_total_samples"],
                        "dpdfnet_output_total_samples": stats["output_total_samples"],
                        "final_output_total_samples": total,
                        "input_fifo_samples": stats["input_fifo_samples"],
                        "wet_fifo_samples": stats["output_fifo_samples"],
                        "dry_delay_fifo_samples": stats["dry_delay_fifo_samples"],
                        "source_pending_samples": stats["source_pending_samples"],
                        "dpdfnet_latency_samples": stats["latency_samples"],
                        "current_rvc_block_samples": 38400,
                    }
                )
                next_snapshot += snapshot_interval

        gc.collect()
        memory_after = tracemalloc.get_traced_memory()[0]
        tracemalloc.stop()
        self.assertEqual(total, total_target)
        stats = adapter.performance_snapshot()
        self.assertEqual(stats["input_total_samples"], total)
        self.assertEqual(stats["output_total_samples"], total)
        self.assertEqual(len(snapshots), 60 * 30 // 5)
        self.assertTrue(
            all(
                item["input_fifo_samples"] < adapter.model_hop_samples
                for item in snapshots
            )
        )
        self.assertTrue(
            all(
                item["dry_delay_fifo_samples"] == adapter.latency_samples
                for item in snapshots
            )
        )
        self.assertTrue(
            all(
                item["wet_fifo_samples"] + item["source_pending_samples"]
                == adapter.latency_samples
                for item in snapshots
            )
        )
        for key in (
            "microphone_input_total_samples",
            "dpdfnet_input_total_samples",
            "dpdfnet_output_total_samples",
            "final_output_total_samples",
        ):
            values = [item[key] for item in snapshots]
            self.assertTrue(
                all(right >= left for left, right in zip(values, values[1:]))
            )
        self.assertEqual(threading.active_count(), thread_count_before)
        self.assertLess(memory_after - memory_before, 2 * 1024 * 1024)
        self.assertLessEqual(
            adapter._timings._window_count, adapter._timings._values.size
        )
        self.assertTrue(adapter.is_ready, adapter.last_error)
        print(
            "DPDFNet 30-minute continuity: "
            f"input={total} output={stats['output_total_samples']} "
            f"snapshots={len(snapshots)} "
            f"fifo_first={snapshots[0]} fifo_last={snapshots[-1]} "
            f"tracked_memory_delta={memory_after - memory_before} "
            f"thread_delta={threading.active_count() - thread_count_before}",
            flush=True,
        )


@unittest.skipUnless(
    (Path(os.getenv("DPDFNET_MODEL", "models/dpdfnet2_48khz_hr.onnx"))).is_file(),
    "official local DPDFNet model is not present",
)
class RealDpdfNetIntegrationTests(unittest.TestCase):
    def test_real_impulse_latency_is_independent_of_rvc_sampling_length(self):
        sample_rate = 48000
        sampling_lengths = (0.20, 0.40, 0.80, 1.00)
        model_path = Path(os.getenv("DPDFNET_MODEL", "models/dpdfnet2_48khz_hr.onnx"))
        signal = np.zeros(sample_rate * 3, dtype=np.float32)
        click = np.hanning(97).astype(np.float32)
        signal[sample_rate : sample_rate + click.size] = click
        measured = []

        for sampling_length in sampling_lengths:
            block_samples = int(round(sample_rate * sampling_length))
            adapter = DpdfNetInputEnhancer(
                max_callback_frames=block_samples,
                model_path=model_path,
                expected_sha256=DPDFNET_MODEL_SHA256,
                wet_mix=1.0,
            )
            self.assertTrue(adapter.initialize(sample_rate), adapter.last_error)
            output = np.concatenate(
                [
                    adapter.process_exact(signal[start : start + block_samples])
                    for start in range(0, signal.size, block_samples)
                ]
            )
            latency = int(np.argmax(np.abs(output)) - np.argmax(np.abs(signal)))
            ratio = latency / float(block_samples)
            whole_block_detected = latency in {
                block_samples,
                2 * block_samples,
                38400,
                76800,
            }
            print(
                "DPDFNet latency guard: "
                f"sampling_length={sampling_length:.2f}s "
                f"latency_samples={latency} block_samples={block_samples} "
                f"ratio={ratio:.6f} whole_block={whole_block_detected}",
                flush=True,
            )
            self.assertLessEqual(abs(latency - 2879), adapter.model_hop_samples)
            self.assertFalse(whole_block_detected)
            measured.append(latency)
            adapter.close()

        self.assertLessEqual(max(measured) - min(measured), 480)

    def test_real_impulse_delay_is_small_and_not_an_rvc_block(self):
        sample_rate = 48000
        block_samples = 38400
        model_path = Path(os.getenv("DPDFNET_MODEL", "models/dpdfnet2_48khz_hr.onnx"))
        adapter = DpdfNetInputEnhancer(
            max_callback_frames=block_samples,
            model_path=model_path,
            expected_sha256=DPDFNET_MODEL_SHA256,
            wet_mix=1.0,
        )
        self.assertTrue(adapter.initialize(sample_rate), adapter.last_error)
        signal = np.zeros(sample_rate * 3, dtype=np.float32)
        click = np.hanning(97).astype(np.float32)
        signal[sample_rate : sample_rate + click.size] = click
        output = np.concatenate(
            [
                adapter.process_exact(signal[start : start + block_samples])
                for start in range(0, signal.size, block_samples)
            ]
        )
        measured = int(np.argmax(np.abs(output)) - np.argmax(np.abs(signal)))
        self.assertEqual(measured, adapter.latency_samples)
        self.assertEqual(measured, 2879)
        self.assertNotIn(measured, {block_samples, 2 * block_samples})
        stats = adapter.performance_snapshot()
        self.assertEqual(stats["input_total_samples"], signal.size)
        self.assertEqual(stats["output_total_samples"], signal.size)

    def test_real_44100_stream_crosses_old_drift_boundary(self):
        model_path = Path(os.getenv("DPDFNET_MODEL", "models/dpdfnet2_48khz_hr.onnx"))
        adapter = DpdfNetInputEnhancer(
            max_callback_frames=35280,
            model_path=model_path,
            expected_sha256=DPDFNET_MODEL_SHA256,
        )
        self.assertTrue(adapter.initialize(44100), adapter.last_error)
        total = 0
        for _ in range(9):
            block = np.zeros(35280, dtype=np.float32)
            output = adapter.process_exact(block)
            self.assertEqual(output.size, block.size)
            total += output.size
        self.assertEqual(total, 317520)
        self.assertTrue(adapter.is_ready, adapter.last_error)

    def test_real_session_is_cpu_only(self):
        model_path = Path(os.getenv("DPDFNET_MODEL", "models/dpdfnet2_48khz_hr.onnx"))
        adapter = DpdfNetInputEnhancer(
            max_callback_frames=4800,
            model_path=model_path,
            expected_sha256=DPDFNET_MODEL_SHA256,
        )
        self.assertTrue(adapter.initialize(48000), adapter.last_error)
        providers = adapter._enhancer._runtime.session.get_providers()
        self.assertEqual(providers, ["CPUExecutionProvider"])

    def test_real_model_signal_delay_is_compensated_before_mix(self):
        sample_rate = 44100
        model_path = Path(os.getenv("DPDFNET_MODEL", "models/dpdfnet2_48khz_hr.onnx"))
        adapter = DpdfNetInputEnhancer(
            max_callback_frames=35280,
            model_path=model_path,
            expected_sha256=DPDFNET_MODEL_SHA256,
            wet_mix=1.0,
        )
        self.assertTrue(adapter.initialize(sample_rate), adapter.last_error)
        self.assertEqual(adapter.model_signal_delay_samples, 1920)

        count = sample_rate * 2
        time_axis = np.arange(count, dtype=np.float64) / sample_rate
        fundamental = (
            137.0
            + 61.0 * np.sin(2.0 * np.pi * 0.83 * time_axis)
            + 29.0 * np.sin(2.0 * np.pi * 0.271 * time_axis)
            + 17.0 * np.sin(2.0 * np.pi * 1.37 * time_axis)
        )
        phase = 2.0 * np.pi * np.cumsum(fundamental) / sample_rate
        signal = np.zeros(count, dtype=np.float64)
        for harmonic in range(1, 14):
            signal += np.sin(harmonic * phase + harmonic * harmonic * 0.173) / harmonic
        signal = np.ascontiguousarray(
            0.35 * signal / np.max(np.abs(signal)), dtype=np.float32
        )
        wet = np.concatenate(
            [
                adapter.process_exact(signal[start : start + 35280])
                for start in range(0, signal.size, 35280)
            ]
        )
        dry = np.zeros_like(signal)
        dry[adapter.latency_samples :] = signal[: -adapter.latency_samples]
        trim = adapter.latency_samples + sample_rate // 4
        reference = dry[trim : -sample_rate // 4].astype(np.float64)
        candidate = wet[trim : -sample_rate // 4].astype(np.float64)
        scores = []
        source_hop = (
            adapter.model_hop_samples * sample_rate // adapter.model_sample_rate
        )
        for hops in range(9):
            lag = hops * source_hop
            left = reference[:-lag] if lag else reference
            right = candidate[lag:] if lag else candidate
            scores.append(
                float(np.dot(left, right))
                / max(float(np.linalg.norm(left) * np.linalg.norm(right)), 1e-30)
            )
        self.assertEqual(int(np.argmax(scores)), 0, scores)
        self.assertGreater(scores[0], 0.15)

    def test_real_intermediate_mix_uses_the_same_sample_timeline(self):
        sample_rate = 48000
        model_path = Path(os.getenv("DPDFNET_MODEL", "models/dpdfnet2_48khz_hr.onnx"))
        time_axis = np.arange(sample_rate, dtype=np.float64) / sample_rate
        signal = np.ascontiguousarray(
            0.12 * np.sin(2.0 * np.pi * 173.0 * time_axis)
            + 0.04 * np.sin(2.0 * np.pi * 431.0 * time_axis)
            + 0.02 * np.sin(2.0 * np.pi * 997.0 * time_axis),
            dtype=np.float32,
        )

        def render(mix):
            adapter = DpdfNetInputEnhancer(
                max_callback_frames=signal.size,
                model_path=model_path,
                expected_sha256=DPDFNET_MODEL_SHA256,
                wet_mix=mix,
            )
            self.assertTrue(adapter.initialize(sample_rate), adapter.last_error)
            try:
                return adapter.process_exact(signal)
            finally:
                adapter.close()

        dry = render(0.0)
        half = render(0.5)
        wet = render(1.0)
        expected = np.asarray(0.5 * dry + 0.5 * wet, dtype=np.float32)
        np.testing.assert_allclose(half, expected, rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
