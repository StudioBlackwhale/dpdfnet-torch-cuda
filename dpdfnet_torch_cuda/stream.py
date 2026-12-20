from __future__ import annotations

import hashlib
import math
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Callable, Optional

import numpy as np

DPDFNET_MODEL_NAME = "dpdfnet2_48khz_hr"
DPDFNET_MODEL_SHA256 = (
    "7f0575a5cec0ba4ffd8f8bd657e06d007e4ccdd955d76faab922b9d3291dc14b"
)


class _BoundedFloatFifo:
    def __init__(self, capacity: int):
        self.capacity = max(1, int(capacity))
        self._data = np.empty(self.capacity, dtype=np.float32)
        self._start = 0
        self._size = 0

    @property
    def size(self) -> int:
        return self._size

    def clear(self) -> None:
        self._start = 0
        self._size = 0

    def append(self, samples) -> None:
        values = np.asarray(samples, dtype=np.float32).reshape(-1)
        count = int(values.size)
        if count == 0:
            return
        if count > self.capacity - self._size:
            raise BufferError(
                f"DPDFNet FIFO overflow: {self._size} + {count} > {self.capacity}"
            )
        end = (self._start + self._size) % self.capacity
        first = min(count, self.capacity - end)
        self._data[end : end + first] = values[:first]
        if first < count:
            self._data[: count - first] = values[first:]
        self._size += count

    def peek(self, count: int) -> np.ndarray:
        count = int(count)
        if count < 0 or count > self._size:
            raise BufferError(
                f"DPDFNet FIFO underflow: requested {count}, available {self._size}"
            )
        output = np.empty(count, dtype=np.float32)
        first = min(count, self.capacity - self._start)
        output[:first] = self._data[self._start : self._start + first]
        if first < count:
            output[first:] = self._data[: count - first]
        return output

    def pop(self, count: int) -> np.ndarray:
        output = self.peek(count)
        self._start = (self._start + int(count)) % self.capacity
        self._size -= int(count)
        return output

    def pop_all(self) -> np.ndarray:
        return self.pop(self._size)


class _TimingStats:
    def __init__(self, window_size: int = 512):
        self._values = np.zeros(max(8, int(window_size)), dtype=np.float64)
        self._index = 0
        self._window_count = 0
        self._count = 0
        self._total_ms = 0.0
        self._max_ms = 0.0
        self._audio_seconds = 0.0
        self._lock = threading.Lock()

    def reset(self) -> None:
        with self._lock:
            self._index = 0
            self._window_count = 0
            self._count = 0
            self._total_ms = 0.0
            self._max_ms = 0.0
            self._audio_seconds = 0.0

    def record(self, elapsed_ms: float, samples: int, sample_rate: int) -> None:
        elapsed_ms = max(0.0, float(elapsed_ms))
        with self._lock:
            self._values[self._index] = elapsed_ms
            self._index = (self._index + 1) % self._values.size
            self._window_count = min(self._window_count + 1, self._values.size)
            self._count += 1
            self._total_ms += elapsed_ms
            self._max_ms = max(self._max_ms, elapsed_ms)
            if sample_rate > 0:
                self._audio_seconds += max(0, int(samples)) / float(sample_rate)

    def snapshot(self) -> dict:
        with self._lock:
            count = self._count
            average = self._total_ms / count if count else 0.0
            if self._window_count:
                window = self._values[: self._window_count].copy()
                p95 = float(np.percentile(window, 95))
                latest_index = (self._index - 1) % self._values.size
                latest = float(self._values[latest_index])
            else:
                p95 = 0.0
                latest = 0.0
            realtime_factor = (
                (self._total_ms / 1000.0) / self._audio_seconds
                if self._audio_seconds > 0
                else 0.0
            )
            return {
                "blocks": count,
                "latest_ms": latest,
                "average_ms": average,
                "p95_ms": p95,
                "max_ms": self._max_ms,
                "realtime_factor": realtime_factor,
                "audio_seconds": self._audio_seconds,
            }


class _ContextResampler:
    """Bounded overlap-context resampling with exact rational sample counts."""

    def __init__(
        self,
        input_rate: int,
        output_rate: int,
        max_input_frames: int,
        transform_factory: Optional[Callable[[int, int], object]] = None,
    ):
        self.input_rate = int(input_rate)
        self.output_rate = int(output_rate)
        if self.input_rate <= 0 or self.output_rate <= 0:
            raise ValueError("resampler rates must be positive")
        if self.input_rate == self.output_rate:
            raise ValueError("identity conversion does not need a resampler")

        self.quantum_in = max(1, int(round(self.input_rate * 0.010)))
        mapped = self.quantum_in * self.output_rate
        if mapped % self.input_rate:
            raise ValueError(
                f"sample rate {self.input_rate} does not map a 10 ms quantum exactly to {self.output_rate}"
            )
        self.quantum_out = mapped // self.input_rate
        self.context_in = self.quantum_in
        capacity = max(
            8 * self.quantum_in,
            4 * max(1, int(max_input_frames)) + 4 * self.context_in,
        )
        self._pending = _BoundedFloatFifo(capacity)
        self._left_context = np.zeros(self.context_in, dtype=np.float32)

        if transform_factory is None:
            import torch
            import torchaudio.transforms as tat

            self._torch = torch
            self._transform = tat.Resample(
                orig_freq=self.input_rate,
                new_freq=self.output_rate,
                dtype=torch.float32,
            ).cpu()
        else:
            self._torch = None
            self._transform = transform_factory(self.input_rate, self.output_rate)

    @property
    def depth(self) -> int:
        return self._pending.size

    @property
    def maximum_delivery_lag_input_samples(self) -> int:
        return self.context_in + self.quantum_in - 1

    def reset(self) -> None:
        self._pending.clear()
        self._left_context.fill(0.0)

    def process(self, samples) -> np.ndarray:
        self._pending.append(samples)
        available_central = self._pending.size - self.context_in
        central_count = max(0, available_central // self.quantum_in) * self.quantum_in
        if central_count == 0:
            return np.empty(0, dtype=np.float32)

        pending_window = self._pending.peek(central_count + self.context_in)
        window = np.concatenate((self._left_context, pending_window))
        if self._torch is not None:
            with self._torch.no_grad():
                converted = (
                    self._transform(self._torch.from_numpy(window)).cpu().numpy()
                )
        else:
            converted = np.asarray(self._transform(window), dtype=np.float32)

        output_start = self.context_in * self.output_rate // self.input_rate
        output_count = central_count * self.output_rate // self.input_rate
        output_end = output_start + output_count
        if converted.size < output_end:
            raise RuntimeError(
                f"streaming resampler returned {converted.size}, expected at least {output_end}"
            )
        output = np.ascontiguousarray(
            converted[output_start:output_end], dtype=np.float32
        )
        consumed = self._pending.pop(central_count)
        self._left_context[:] = consumed[-self.context_in :]
        return output


class DpdfNetInputEnhancer:
    """Stateful DPDFNet adapter that always returns the exact input length."""

    def __init__(
        self,
        sample_rate: Optional[int] = None,
        max_callback_frames: int = 48000,
        model_path: Optional[Path] = None,
        model: str = DPDFNET_MODEL_NAME,
        wet_mix: float = 1.0,
        mix_fade_ms: float = 20.0,
        expected_sha256: Optional[str] = DPDFNET_MODEL_SHA256,
        enhancer_factory: Optional[Callable[[], object]] = None,
        resampler_factory: Optional[Callable[[int, int], object]] = None,
        cuda_device: Optional[str] = None,
    ):
        self.model_path = Path(model_path).resolve() if model_path is not None else None
        self.model = str(model)
        self.max_callback_frames = max(1, int(max_callback_frames))
        self.expected_sha256 = expected_sha256.lower() if expected_sha256 else None
        self._cuda_device = cuda_device
        self._cuda_session = None
        self._cuda_init_error = None
        self._backend_warning_sent = False
        self._enhancer_factory = enhancer_factory
        self._resampler_factory = resampler_factory
        self._requested_mix = self._clamp_mix(wet_mix)
        self._mix_fade_ms = max(1.0, float(mix_fade_ms))
        self._mix_lock = threading.Lock()
        self._timings = _TimingStats()
        self._initialized = False
        self._stream_failed = False
        self._failure_pending = False
        self._last_error: Optional[str] = None
        self._enhancer = None
        self.sample_rate = 0
        self.model_sample_rate = 0
        self.model_hop_samples = 0
        self.model_window_samples = 0
        self.model_signal_delay_samples = 0
        self.model_signal_delay_device_samples = 0
        self.delivery_latency_samples = 0
        self.latency_samples = 0
        self.latency_seconds = 0.0
        self._input_resampler = None
        self._output_resampler = None
        self._model_input_fifo = None
        self._source_fifo = None
        self._dry_fifo = None
        self._wet_fifo = None
        self._current_mix = self._requested_mix
        self._target_mix = self._requested_mix
        self._fade_remaining = 0
        self._enhanced_prefix_remaining = 0
        self._input_total_samples = 0
        self._output_total_samples = 0
        self._enhancer_input_total_samples = 0
        self._enhancer_output_total_samples = 0
        if sample_rate is not None:
            self.initialize(sample_rate)

    @staticmethod
    def _clamp_mix(value: float) -> float:
        return min(1.0, max(0.0, float(value)))

    @property
    def is_ready(self) -> bool:
        return self._initialized and not self._stream_failed

    @property
    def failed(self) -> bool:
        return self._stream_failed or (
            self._last_error is not None and not self._initialized
        )

    @property
    def last_error(self) -> Optional[str]:
        return self._last_error

    @property
    def backend(self) -> str:
        return self._cuda_session.backend if self._cuda_session is not None else "cpu"

    @property
    def backend_warning(self) -> Optional[str]:
        if self._cuda_session is not None:
            return self._cuda_session.warning
        return self._cuda_init_error

    def take_backend_warning(self) -> Optional[str]:
        warning = self.backend_warning
        if not warning or self._backend_warning_sent:
            return None
        self._backend_warning_sent = True
        return warning

    @property
    def processing_time_ms(self) -> float:
        return float(self._timings.snapshot()["latest_ms"])

    @property
    def fifo_depth_samples(self) -> int:
        total = 0
        for fifo in (
            self._model_input_fifo,
            self._source_fifo,
            self._dry_fifo,
            self._wet_fifo,
        ):
            if fifo is not None:
                total += fifo.size
        if self._input_resampler is not None:
            total += self._input_resampler.depth
        if self._output_resampler is not None and self.model_sample_rate:
            total += int(
                math.ceil(
                    self._output_resampler.depth
                    * self.sample_rate
                    / float(self.model_sample_rate)
                )
            )
        return int(total)

    def performance_snapshot(self) -> dict:
        model_input_fifo = (
            self._model_input_fifo.size if self._model_input_fifo is not None else 0
        )
        input_resampler_fifo = (
            self._input_resampler.depth if self._input_resampler is not None else 0
        )
        wet_fifo = self._wet_fifo.size if self._wet_fifo is not None else 0
        dry_fifo = self._dry_fifo.size if self._dry_fifo is not None else 0
        source_fifo = self._source_fifo.size if self._source_fifo is not None else 0
        result = self._timings.snapshot()
        result.update(
            {
                "ready": self.is_ready,
                "backend": self.backend,
                "backend_warning": self.backend_warning,
                "failed": self.failed,
                "latency_samples": self.latency_samples,
                "delivery_latency_samples": self.delivery_latency_samples,
                "model_signal_delay_samples": self.model_signal_delay_samples,
                "model_signal_delay_device_samples": self.model_signal_delay_device_samples,
                "fifo_depth_samples": self.fifo_depth_samples,
                "input_total_samples": self._input_total_samples,
                "output_total_samples": self._output_total_samples,
                "enhancer_input_total_samples": self._enhancer_input_total_samples,
                "enhancer_output_total_samples": self._enhancer_output_total_samples,
                "input_fifo_samples": model_input_fifo + input_resampler_fifo,
                "output_fifo_samples": wet_fifo,
                "dry_delay_fifo_samples": dry_fifo,
                "source_pending_samples": source_fifo,
                "last_error": self.last_error,
            }
        )
        return result

    def _set_error(self, exc: Exception) -> None:
        self._last_error = f"{type(exc).__name__}: {exc}"
        self._failure_pending = True

    def _validate_model_file(self) -> None:
        if self.model_path is None:
            raise FileNotFoundError(
                "DPDFNet requires an explicit local ONNX model path"
            )
        if not self.model_path.is_file() or self.model_path.stat().st_size <= 0:
            raise FileNotFoundError(
                f"DPDFNet ONNX model not found or empty: {self.model_path}"
            )
        if self.expected_sha256:
            digest = hashlib.sha256()
            with self.model_path.open("rb") as model_file:
                for block in iter(lambda: model_file.read(1024 * 1024), b""):
                    digest.update(block)
            actual = digest.hexdigest().lower()
            if actual != self.expected_sha256:
                raise RuntimeError(
                    f"DPDFNet model SHA-256 mismatch: expected {self.expected_sha256}, got {actual}"
                )

    @staticmethod
    def _read_enhancer_int(enhancer, public_name: str, private_name: str) -> int:
        value = getattr(enhancer, public_name, None)
        if value is None:
            value = getattr(enhancer, private_name, None)
        if value is None:
            raise RuntimeError(f"StreamEnhancer does not expose {public_name}")
        return int(value)

    def _measure_model_signal_delay_samples(self) -> int:
        declared = getattr(self._enhancer, "signal_delay_samples", None)
        if declared is None:
            declared = getattr(self._enhancer, "_signal_delay_samples", None)
        if declared is not None:
            delay = int(declared)
            if delay < 0:
                raise RuntimeError("StreamEnhancer signal delay cannot be negative")
            return delay

        sample_count = max(self.model_sample_rate, 32 * self.model_window_samples)
        time_axis = np.arange(sample_count, dtype=np.float64) / self.model_sample_rate
        fundamental = (
            137.0
            + 61.0 * np.sin(2.0 * np.pi * 0.83 * time_axis)
            + 29.0 * np.sin(2.0 * np.pi * 0.271 * time_axis)
            + 17.0 * np.sin(2.0 * np.pi * 1.37 * time_axis)
        )
        phase = 2.0 * np.pi * np.cumsum(fundamental) / self.model_sample_rate
        probe = np.zeros(sample_count, dtype=np.float64)
        for harmonic in range(1, 14):
            probe += np.sin(harmonic * phase + harmonic * harmonic * 0.173) / harmonic
        envelope = 0.35 + 0.65 * np.sin(2.0 * np.pi * 0.79 * time_axis + 0.23) ** 2
        peak = max(float(np.max(np.abs(probe))), 1e-12)
        probe = np.ascontiguousarray(0.35 * probe * envelope / peak, dtype=np.float32)

        self._enhancer.reset()
        enhanced = np.asarray(
            self._enhancer.process(probe, sample_rate=self.model_sample_rate),
            dtype=np.float32,
        ).reshape(-1)
        self._enhancer.reset()
        usable = min(probe.size, enhanced.size)
        trim = min(usable // 4, max(4 * self.model_window_samples, sample_count // 4))
        if usable - 2 * trim < 8 * self.model_hop_samples:
            raise RuntimeError("StreamEnhancer latency probe returned too little audio")
        reference = probe[trim : usable - trim].astype(np.float64)
        candidate = enhanced[trim : usable - trim].astype(np.float64)
        max_hops = min(
            16, (reference.size - self.model_hop_samples) // self.model_hop_samples
        )
        scores = []
        for hops in range(max_hops + 1):
            lag = hops * self.model_hop_samples
            left = reference[:-lag] if lag else reference
            right = candidate[lag:] if lag else candidate
            denominator = math.sqrt(float(np.dot(left, left) * np.dot(right, right)))
            scores.append(float(np.dot(left, right)) / max(denominator, 1e-30))
        best_hops = int(np.argmax(scores))
        best_score = scores[best_hops]
        second_score = max(
            score for index, score in enumerate(scores) if index != best_hops
        )
        if best_score < 0.15 or best_score - second_score < 0.05:
            raise RuntimeError(
                "could not determine StreamEnhancer signal delay reliably: "
                f"best={best_score:.3f}, second={second_score:.3f}"
            )
        return best_hops * self.model_hop_samples

    def initialize(self, sample_rate: int) -> bool:
        self.close()
        self.sample_rate = int(sample_rate)
        if self.sample_rate <= 0:
            self._set_error(ValueError("sample_rate must be positive"))
            return False
        try:
            if self._enhancer_factory is None:
                self._validate_model_file()
                import dpdfnet

                self._enhancer = dpdfnet.StreamEnhancer(
                    model=self.model,
                    onnx_path=str(self.model_path),
                    verbose=False,
                )
            else:
                self._enhancer = self._enhancer_factory()

            self.model_sample_rate = self._read_enhancer_int(
                self._enhancer, "model_sample_rate", "_model_sr"
            )
            self.model_hop_samples = self._read_enhancer_int(
                self._enhancer, "hop_size", "_hop_size"
            )
            self.model_window_samples = self._read_enhancer_int(
                self._enhancer, "window_size", "_win_len"
            )
            if not 0 < self.model_hop_samples < self.model_window_samples:
                raise RuntimeError(
                    "invalid StreamEnhancer window/hop: "
                    f"{self.model_window_samples}/{self.model_hop_samples}"
                )

            runtime = getattr(self._enhancer, "_runtime", None)
            session = getattr(runtime, "session", None)
            if session is not None:
                providers = list(session.get_providers())
                if providers != ["CPUExecutionProvider"]:
                    raise RuntimeError(
                        "DPDFNet must use only CPUExecutionProvider; "
                        f"active providers: {providers}"
                    )

            if self._cuda_device is not None:
                try:
                    from .cuda import CudaFrameSession

                    # Keep the CPU session ready for a seamless retry. Only the
                    # frame inference changes, never the STFT or overlap buffers.
                    cuda = CudaFrameSession(runtime, self.model_path, self._cuda_device)
                    self._enhancer._runtime = replace(runtime, session=cuda)
                    self._cuda_session = cuda
                except Exception as exc:
                    self._cuda_init_error = f"{type(exc).__name__}: {exc}"

            self.model_signal_delay_samples = self._measure_model_signal_delay_samples()

            model_frames_for_callback = int(
                math.ceil(
                    self.max_callback_frames
                    * self.model_sample_rate
                    / float(self.sample_rate)
                )
            )
            if self.sample_rate != self.model_sample_rate:
                self._input_resampler = _ContextResampler(
                    self.sample_rate,
                    self.model_sample_rate,
                    self.max_callback_frames,
                    self._resampler_factory,
                )
                self._output_resampler = _ContextResampler(
                    self.model_sample_rate,
                    self.sample_rate,
                    max(model_frames_for_callback, self.model_window_samples),
                    self._resampler_factory,
                )
                input_lag = self._input_resampler.maximum_delivery_lag_input_samples
                output_lag = int(
                    math.ceil(
                        self._output_resampler.maximum_delivery_lag_input_samples
                        * self.sample_rate
                        / float(self.model_sample_rate)
                    )
                )
            else:
                input_lag = 0
                output_lag = 0

            if self._input_resampler is None:
                # Arbitrary native-rate chunks can leave up to one incomplete hop
                # outside StreamEnhancer in addition to its causal frame delay.
                model_latency = self.model_window_samples - 1
            else:
                # The contextual SRC emits exact 10 ms model quanta, so there is
                # no additional partial-hop uncertainty at this boundary.
                model_latency = self.model_window_samples - self.model_hop_samples
            model_latency_at_input = int(
                math.ceil(
                    model_latency * self.sample_rate / float(self.model_sample_rate)
                )
            )
            self.delivery_latency_samples = (
                input_lag + model_latency_at_input + output_lag
            )
            self.model_signal_delay_device_samples = int(
                round(
                    self.model_signal_delay_samples
                    * self.sample_rate
                    / float(self.model_sample_rate)
                )
            )
            self.latency_samples = (
                self.delivery_latency_samples + self.model_signal_delay_device_samples
            )
            self.latency_seconds = self.latency_samples / float(self.sample_rate)

            device_capacity = max(
                2 * self.sample_rate,
                4 * self.max_callback_frames,
                8 * max(1, self.latency_samples),
            )
            model_capacity = max(
                2 * self.model_sample_rate,
                4 * model_frames_for_callback,
                8 * self.model_window_samples,
            )
            self._model_input_fifo = _BoundedFloatFifo(model_capacity)
            self._source_fifo = _BoundedFloatFifo(device_capacity)
            self._dry_fifo = _BoundedFloatFifo(device_capacity)
            self._wet_fifo = _BoundedFloatFifo(device_capacity)

            self._enhancer.reset()
            self._enhancer.process(
                np.zeros(self.model_window_samples, dtype=np.float32),
                sample_rate=self.model_sample_rate,
            )
            self._enhancer.reset()
            self._initialized = True
            self._last_error = None
            self._failure_pending = False
            self.reset()
            warmup_frames = max(
                int(round(self.sample_rate * 0.100)),
                self.latency_samples + 1,
            )
            self.process_exact(np.zeros(warmup_frames, dtype=np.float32))
            if self._stream_failed:
                raise RuntimeError(
                    self._last_error or "DPDFNet streaming warmup failed"
                )
            self.reset()
            return True
        except Exception as exc:
            self._set_error(exc)
            self._initialized = False
            self._enhancer = None
            self._cuda_session = None
            return False

    def _reset_fifos(self) -> None:
        self._model_input_fifo.clear()
        self._source_fifo.clear()
        self._dry_fifo.clear()
        self._wet_fifo.clear()
        if self._input_resampler is not None:
            self._input_resampler.reset()
        if self._output_resampler is not None:
            self._output_resampler.reset()
        delay = np.zeros(self.latency_samples, dtype=np.float32)
        self._dry_fifo.append(delay)
        self._wet_fifo.append(delay)
        self._enhanced_prefix_remaining = self.model_signal_delay_device_samples

    def reset(self) -> bool:
        if not self._initialized or self._enhancer is None:
            return False
        try:
            self._enhancer.reset()
            self._stream_failed = False
            self._last_error = None
            self._failure_pending = False
            self._reset_fifos()
            with self._mix_lock:
                self._current_mix = self._requested_mix
                self._target_mix = self._requested_mix
                self._fade_remaining = 0
            self._timings.reset()
            self._input_total_samples = 0
            self._output_total_samples = 0
            self._enhancer_input_total_samples = 0
            self._enhancer_output_total_samples = 0
            return True
        except Exception as exc:
            self._set_error(exc)
            self._stream_failed = True
            return False

    def reset_stream(self) -> bool:
        return self.reset()

    def close(self) -> None:
        self._timings.reset()
        self._initialized = False
        self._stream_failed = False
        self._enhancer = None
        self._cuda_session = None
        self._cuda_init_error = None
        self._backend_warning_sent = False
        self._input_resampler = None
        self._output_resampler = None
        self._model_input_fifo = None
        self._source_fifo = None
        self._dry_fifo = None
        self._wet_fifo = None
        self.sample_rate = 0
        self.model_sample_rate = 0
        self.model_hop_samples = 0
        self.model_window_samples = 0
        self.model_signal_delay_samples = 0
        self.model_signal_delay_device_samples = 0
        self.delivery_latency_samples = 0
        self.latency_samples = 0
        self.latency_seconds = 0.0
        self._enhanced_prefix_remaining = 0
        self._input_total_samples = 0
        self._output_total_samples = 0
        self._enhancer_input_total_samples = 0
        self._enhancer_output_total_samples = 0

    def set_mix(self, wet_mix: float, fade_ms: Optional[float] = None) -> None:
        requested = self._clamp_mix(wet_mix)
        with self._mix_lock:
            self._requested_mix = requested
            if fade_ms is not None:
                self._mix_fade_ms = max(1.0, float(fade_ms))
            self._target_mix = 0.0 if self._stream_failed else requested
            self._fade_remaining = max(
                1, int(round(self.sample_rate * self._mix_fade_ms / 1000.0))
            )

    def _append_raw_wet(self, samples) -> None:
        wet = np.asarray(samples, dtype=np.float32).reshape(-1)
        if wet.size == 0:
            return
        discard = min(wet.size, self._enhanced_prefix_remaining)
        self._enhanced_prefix_remaining -= discard
        aligned = wet[discard:]
        if aligned.size > self._source_fifo.size:
            raise RuntimeError(
                f"DPDFNet produced {aligned.size} aligned samples for only "
                f"{self._source_fifo.size} source samples"
            )
        self._wet_fifo.append(aligned)
        self._source_fifo.pop(aligned.size)

    def _enter_fallback(self, exc: Exception) -> None:
        if not self._stream_failed:
            self._set_error(exc)
        self._stream_failed = True
        if self._source_fifo is not None and self._source_fifo.size:
            self._wet_fifo.append(self._source_fifo.pop_all())
        if self._model_input_fifo is not None:
            self._model_input_fifo.clear()
        if self._input_resampler is not None:
            self._input_resampler.reset()
        if self._output_resampler is not None:
            self._output_resampler.reset()
        self._enhanced_prefix_remaining = 0
        with self._mix_lock:
            self._target_mix = 0.0
            self._fade_remaining = max(
                1, int(round(self.sample_rate * self._mix_fade_ms / 1000.0))
            )

    def _run_enhancer(self, audio: np.ndarray) -> None:
        model_input = (
            self._input_resampler.process(audio)
            if self._input_resampler is not None
            else audio
        )
        self._model_input_fifo.append(model_input)
        process_count = (
            self._model_input_fifo.size // self.model_hop_samples
        ) * self.model_hop_samples
        if process_count == 0:
            return
        model_chunk = self._model_input_fifo.pop(process_count)
        self._enhancer_input_total_samples += int(model_chunk.size)
        enhanced_model = np.asarray(
            self._enhancer.process(
                model_chunk,
                sample_rate=self.model_sample_rate,
            ),
            dtype=np.float32,
        ).reshape(-1)
        self._enhancer_output_total_samples += int(enhanced_model.size)
        if not np.all(np.isfinite(enhanced_model)):
            raise RuntimeError("DPDFNet returned non-finite samples")
        enhanced_device = (
            self._output_resampler.process(enhanced_model)
            if self._output_resampler is not None
            else enhanced_model
        )
        self._append_raw_wet(enhanced_device)

    def _mix_output(self, dry: np.ndarray, wet: np.ndarray) -> np.ndarray:
        count = int(dry.size)
        with self._mix_lock:
            current = self._current_mix
            target = self._target_mix
            remaining = self._fade_remaining
            if remaining <= 0:
                if target <= 0.0:
                    return dry
                if target >= 1.0:
                    return wet
                return np.asarray(dry * (1.0 - target) + wet * target, dtype=np.float32)

            ramp_count = min(count, remaining)
            delta = (target - current) / float(remaining)
            weights = np.empty(count, dtype=np.float32)
            if ramp_count:
                weights[:ramp_count] = current + delta * np.arange(
                    1, ramp_count + 1, dtype=np.float32
                )
            new_current = current + delta * ramp_count
            if ramp_count < count:
                weights[ramp_count:] = target
                new_current = target
            self._fade_remaining = remaining - ramp_count
            self._current_mix = target if self._fade_remaining == 0 else new_current
        return np.asarray(dry * (1.0 - weights) + wet * weights, dtype=np.float32)

    def process_exact(self, input_chunk) -> np.ndarray:
        audio = np.ascontiguousarray(input_chunk, dtype=np.float32).reshape(-1)
        count = int(audio.size)
        if count == 0:
            return audio
        if not self._initialized:
            return audio.copy()

        started_at = time.perf_counter()
        self._input_total_samples += count
        try:
            self._dry_fifo.append(audio)
            self._source_fifo.append(audio)
            if self._stream_failed:
                self._wet_fifo.append(self._source_fifo.pop_all())
            else:
                try:
                    self._run_enhancer(audio)
                except Exception as exc:
                    self._enter_fallback(exc)

            dry = self._dry_fifo.pop(count)
            if self._wet_fifo.size < count:
                self._enter_fallback(
                    RuntimeError(
                        "DPDFNet wet FIFO could not supply the requested fixed-latency block"
                    )
                )
            wet = self._wet_fifo.pop(count)
            output = self._mix_output(dry, wet)
            self._output_total_samples += int(output.size)
            return np.ascontiguousarray(output, dtype=np.float32)
        finally:
            elapsed_ms = (time.perf_counter() - started_at) * 1000.0
            self._timings.record(elapsed_ms, count, self.sample_rate)

    def process(self, samples) -> np.ndarray:
        return self.process_exact(samples)

    def take_failure(self) -> Optional[str]:
        if not self._failure_pending:
            return None
        self._failure_pending = False
        return self._last_error


DPDFNetInputEnhancer = DpdfNetInputEnhancer


def create_dpdfnet_input_enhancer(
    sample_rate: Optional[int] = None,
    max_callback_frames: int = 48000,
    model_path: Optional[Path] = None,
    wet_mix: float = 1.0,
    mix_fade_ms: float = 20.0,
    expected_sha256: Optional[str] = DPDFNET_MODEL_SHA256,
    enabled: bool = True,
    enhancer_factory: Optional[Callable[[], object]] = None,
    resampler_factory: Optional[Callable[[int, int], object]] = None,
    cuda_device: Optional[str] = None,
) -> Optional[DpdfNetInputEnhancer]:
    if not enabled:
        return None
    enhancer = DpdfNetInputEnhancer(
        max_callback_frames=max_callback_frames,
        model_path=model_path,
        wet_mix=wet_mix,
        mix_fade_ms=mix_fade_ms,
        expected_sha256=expected_sha256,
        enhancer_factory=enhancer_factory,
        resampler_factory=resampler_factory,
        cuda_device=cuda_device,
    )
    if sample_rate is not None:
        enhancer.initialize(sample_rate)
    return enhancer
