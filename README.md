# DPDFNet 2 streaming with PyTorch CUDA

Run the **DPDFNet 2 48 kHz HR** noise suppressor on variable-length mono audio blocks. CPU is the default. An optional PyTorch CUDA graph evaluates the pinned ONNX frame network while the upstream `dpdfnet.StreamEnhancer` owns the STFT, overlap-add and recurrent state. The same local ONNX file serves both backends. The CUDA path needs no ONNX Runtime CUDA provider.

- The adapter produces one output sample per input sample, with a measured buffering delay. It aligns the dry and wet signals for mixing.
- An initialization check compares CPU and CUDA frame outputs. If CUDA setup fails, the stream can continue on CPU. A failed replay retries the same frame with the original state on CPU.
- This graph reader is specific to one model hash. The CPU session must report `CPUExecutionProvider` as its only provider.

## Setup

Use an isolated Python environment and install compatible PyTorch and torchaudio builds for your device before `python -m pip install .`. For GPU execution use a CUDA-enabled PyTorch build. Our Windows x64 run used Python 3.14, torch 2.15.0+cu132, torchaudio 2.11.1, numpy 2.5.5, onnx 1.23.2, CPU onnxruntime 1.32.0 and dpdfnet 0.6.0.

Get [dpdfnet2_48khz_hr.onnx](https://huggingface.co/Ceva-IP/DPDFNet/tree/main/onnx) separately and place it in `models/`. The adapter checks SHA-256 `7f0575a5cec0ba4ffd8f8bd657e06d007e4ccdd955d76faab922b9d3291dc14b` by default. If upstream changes the file, use a revision with this digest.

```python
import numpy as np
from dpdfnet_torch_cuda import create_dpdfnet_input_enhancer

stream = create_dpdfnet_input_enhancer(
    sample_rate=48000, max_callback_frames=4800, wet_mix=0.7,
    model_path="models/dpdfnet2_48khz_hr.onnx", cuda_device="cuda:0",
)
try:
    if not stream.is_ready:
        raise RuntimeError(stream.last_error)
    print(stream.backend, stream.latency_samples, stream.take_backend_warning())
    # Feed consecutive mono float32 blocks using this same stream.
    y = stream.process_exact(np.zeros(4800, dtype=np.float32))
    assert y.shape == (4800,)
finally:
    stream.close()
```

Omit `cuda_device` to request CPU. Create one adapter per source, outside the audio callback. Use `reset_stream()` between independent streams. Monitor `take_backend_warning()` for a fallback and `take_failure()` for a stream error. The first samples include the buffering delay. Account for it if processing a finite file.

## Measure and test

Run from the repository root. To use a different model path for the tests set `DPDFNET_MODEL`. Model integration tests skip when the file is absent. The CUDA integration test also needs a CUDA device.

```shell
python -m unittest discover -s tests -v
python benchmark.py models/dpdfnet2_48khz_hr.onnx
```

The benchmark processes forty 100 ms blocks at 44.1 and 48 kHz and excludes three warm-up blocks from its p50 and p95 timing statistics. It checks the actual backend, equal delay in samples and relative L2 output error below 0.005. Use `--cpu-only` to run just the CPU timing pass. Block processing time and signal delay are independent quantities.

In one Windows run on an RTX 4080, the 26 tests passed, including injection of a replay failure. The CPU and CUDA paths both delayed the signal by 3,968 samples at 44.1 kHz and 2,879 at 48 kHz. Relative L2 errors were 0.00367 and 0.00197. Performance varies with load and hardware.

## Credits

The adapter and tests come from [Blackwhale RVC](https://github.com/StudioBlackwhale/blackwhale-rvc/tree/b913bbc186135bda71046858b9d2d51c7b7ffe36/tools) under the MIT license. [DPDFNet](https://github.com/ceva-ip/DPDFNet) is an upstream dependency. See its [notice](licenses/DPDFNet-NOTICE.txt) and [Apache 2.0 license](licenses/DPDFNet-LICENSE.txt). This repository contains no models or recordings.
