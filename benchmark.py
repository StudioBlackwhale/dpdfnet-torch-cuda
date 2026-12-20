"""Compare aligned CPU and CUDA output and warm callback costs on synthetic audio."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dpdfnet_torch_cuda import create_dpdfnet_input_enhancer


def render(path, rate, chunks, device):
    stream = create_dpdfnet_input_enhancer(
        sample_rate=rate,
        model_path=path,
        max_callback_frames=len(chunks[0]),
        cuda_device=device,
    )
    try:
        if not stream.is_ready:
            raise RuntimeError(stream.last_error)
        if stream.backend != (device or "cpu"):
            raise RuntimeError(stream.backend_warning or "Unexpected backend")
        values, times = [], []
        for i, chunk in enumerate(chunks):
            start = time.perf_counter_ns()
            out = stream.process_exact(chunk)
            elapsed = (time.perf_counter_ns() - start) / 1e6
            if i >= 3:
                times.append(elapsed)
            if (
                stream.failed
                or len(out) != len(chunk)
                or stream.backend != (device or "cpu")
                or not np.isfinite(out).all()
            ):
                raise RuntimeError(
                    stream.last_error or stream.backend_warning or "Bad frame"
                )
            values.append(out.copy())
        return np.concatenate(values), {
            "backend": stream.backend,
            "latency_samples": int(stream.latency_samples),
            "p50_ms": float(np.median(times)),
            "p95_ms": float(np.percentile(times, 95)),
        }
    finally:
        stream.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument(
        "--chunks", type=int, default=40, help="Number of 100 ms input blocks"
    )
    p.add_argument("--cpu-only", action="store_true")
    args = p.parse_args()
    if args.chunks < 8 or args.gpu < 0:
        p.error("Use at least 8 blocks and a nonnegative device index")
    torch.set_num_threads(1)
    for rate in (44100, 48000):
        t = np.arange(args.chunks * (rate // 10), dtype=np.float64) / rate
        x = np.sin(2 * np.pi * (152 * t + 17 * t * t)) * 0.16 + np.random.default_rng(
            37
        ).normal(0, 0.02, len(t))
        blocks = np.split(x.astype(np.float32), args.chunks)
        cpu, info = render(args.model, rate, blocks, None)
        result = {"sample_rate": rate, "cpu": info}
        if not args.cpu_only:
            gpu, other = render(args.model, rate, blocks, f"cuda:{args.gpu}")
            error = float(
                np.linalg.norm(gpu - cpu) / max(float(np.linalg.norm(cpu)), 1e-8)
            )
            result.update(cuda=other, relative_l2=error)
            if info["latency_samples"] != other["latency_samples"] or not error < 0.005:
                raise RuntimeError(result)
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
