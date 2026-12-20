"""CUDA execution for the pinned DPDFNet 2 48 kHz HR graph.

Imported only when CUDA input filtering is requested. StreamEnhancer owns the
STFT, overlap-add, reset and recurrent state for both processing paths.
"""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path

import numpy as np
import onnx
import torch
from torch.nn import functional as F

from .stream import DPDFNET_MODEL_SHA256


def _cuda_device(requested):
    if os.getenv("RVC_CUDA_GRAPH") == "0" and os.getenv("RVC_CUDA_GRAPH_AUTO") != "0":
        raise RuntimeError("CUDA graphs explicitly disabled")
    if not re.fullmatch(r"cuda(?::(?:0|[1-9][0-9]*))?", str(requested)):
        raise ValueError(f"Invalid CUDA device {requested!r}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    _, _, ordinal = str(requested).partition(":")
    index = int(ordinal) if ordinal else torch.cuda.current_device()
    if not 0 <= index < torch.cuda.device_count():
        raise ValueError(f"CUDA device {index} is unavailable")
    return torch.device("cuda", index)


class _PretrainedGRU(torch.nn.GRU):
    def reset_parameters(self):
        # All weights are copied below. Avoid changing the voice model's RNG.
        pass


def _gru(attributes, weights, recurrent, bias, device):
    if (
        attributes["direction"] != b"bidirectional"
        or not attributes["linear_before_reset"]
    ):
        raise ValueError("Unexpected DPDFNet GRU layout")
    size = attributes["hidden_size"]
    layer = _PretrainedGRU(
        size, size, bidirectional=True, dtype=torch.float32, device="cpu"
    )
    for direction, suffix in enumerate(("", "_reverse")):
        params = (weights[direction], recurrent[direction], *bias[direction].chunk(2))
        for name, value in zip(
            ("weight_ih", "weight_hh", "bias_ih", "bias_hh"), params
        ):
            # ONNX uses update/reset/candidate. PyTorch uses reset/update/candidate.
            z, r, n = value.chunk(3)
            getattr(layer, name + "_l0" + suffix).copy_(torch.cat((r, z, n)))
    return layer.eval().requires_grad_(False).to(device)


def _operation(kind, args, attrs):
    """The fixed operators and attributes in the hash-checked export only."""
    x = args[0]
    match kind:
        case "Add":
            return x + args[1]
        case "Mul":
            return x * args[1]
        case "Sub":
            return x - args[1]
        case "Div":
            return x / args[1]
        case "Pow":
            return x.pow(args[1])
        case "ReduceSum":
            return x.sum(dim=args[1][0])
        case "Sqrt":
            return x.sqrt()
        case "Log":
            return x.log()
        case "Gather":
            return x.select(attrs["axis"], args[1])
        case "Slice":
            slices = [slice(None)] * x.ndim
            for i, (start, end, axis) in enumerate(zip(*args[1:4])):
                slices[axis] = slice(start, end, args[4][i] if len(args) > 4 else 1)
            return x[tuple(slices)]
        case "Reshape":
            return x.reshape(
                tuple(x.shape[i] if d == 0 else d for i, d in enumerate(args[1]))
            )
        case "Unsqueeze":
            return x.unsqueeze(args[1][0])
        case "Squeeze":
            return x.squeeze(args[1][0])
        case "Transpose":
            return x.permute(attrs["perm"])
        case "Flatten":
            return x.flatten(attrs["axis"])
        case "Concat":
            return torch.cat(args, dim=attrs["axis"])
        case "Tanh":
            return x.tanh()
        case "Sigmoid":
            return x.sigmoid()
        case "Relu":
            return x.relu()
        case "Conv":
            return F.conv2d(
                *args,
                stride=attrs["strides"],
                padding=attrs["pads"][:2],
                dilation=attrs["dilations"],
                groups=attrs["group"],
            )
        case "Gemm":
            return F.linear(*args)
        case "MatMul":
            return x @ args[1]
        case "LayerNormalization":
            return F.layer_norm(x, (x.shape[-1],), *args[1:], eps=attrs["epsilon"])
        case "Pad":
            return F.pad(x, (0, 1, 0, 0), mode="reflect")
        case _:
            raise ValueError(f"Unsupported DPDFNet operation {kind}")


class _Network:
    def __init__(self, model_path, device):
        data = Path(model_path).read_bytes()
        if hashlib.sha256(data).hexdigest() != DPDFNET_MODEL_SHA256:
            raise ValueError(
                "CUDA filtering requires the bundled DPDFNet 2 48 kHz HR model"
            )
        graph = onnx.load_model_from_string(data).graph
        constants = {}
        for arg in graph.initializer:
            array = onnx.numpy_helper.to_array(arg)
            if array.dtype == np.int64:
                constants[arg.name] = array.tolist()
            elif array.dtype == np.float32:
                constants[arg.name] = torch.from_numpy(array.copy())
            else:
                raise TypeError(f"Unsupported DPDFNet constant {arg.name}")

        self.steps = []
        self.grus = {}
        for node in graph.node:
            inputs, outputs = tuple(node.input), tuple(node.output)
            attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
            if node.op_type == "GRU":
                weights = [constants.pop(key) for key in inputs[1:4]]
                self.grus[outputs[0]] = _gru(attrs, *weights, device)
                inputs = (inputs[0], inputs[5])
            self.steps.append((node.op_type, inputs, outputs, attrs))
        self.constants = {
            key: value.to(device) if torch.is_tensor(value) else value
            for key, value in constants.items()
        }

    def __call__(self, spec, state):
        values = self.constants.copy()
        values.update(spec=spec, state_in=state)
        for kind, inputs, outputs, attrs in self.steps:
            args = tuple(values[key] for key in inputs)
            if kind == "Split":
                values.update(zip(outputs, args[0].split(args[1], dim=attrs["axis"])))
            elif kind == "GRU":
                y, h = self.grus[outputs[0]](*args)
                values[outputs[0]] = y.reshape(y.shape[0], y.shape[1], 2, -1).transpose(
                    1, 2
                )
                values[outputs[1]] = h
            else:
                values[outputs[0]] = _operation(kind, args, attrs)
        return torch.cat((values["spec_e"].flatten(), values["state_out"]))


class CudaFrameSession:
    """Per-enhancer CUDA graph with same-frame failover to the ready CPU session."""

    @torch.inference_mode()
    def __init__(self, runtime, model_path, requested):
        self.cpu = runtime.session
        self.warning = None
        device = _cuda_device(requested)
        self.backend = str(device)
        with torch.cuda.device(device), torch.autocast("cuda", enabled=False):
            self.stream = torch.cuda.Stream(device=device)
            with torch.cuda.stream(self.stream):
                # Hold the constants and static buffers for the graph's lifetime.
                self.network = _Network(model_path, device)
                self.spec = torch.zeros(
                    (1, 1, 481, 2), dtype=torch.float32, device=device
                )
                self.state = torch.from_numpy(runtime.init_state).to(device)
                for _ in range(3):
                    self.network(self.spec, self.state)
                self.stream.synchronize()
                self.graph = torch.cuda.CUDAGraph()
                self.graph.capture_begin()
                try:
                    self.output = self.network(self.spec, self.state)
                finally:
                    self.graph.capture_end()
            self._check(runtime.init_state)

    def _check(self, initial_state):
        # Test the actual capture against ORT before the first audio callback.
        sample = (
            np.random.default_rng(37)
            .normal(0, 0.05, self.spec.shape)
            .astype(np.float32)
        )
        feed = {"spec": sample, "state_in": initial_state}
        reference = self.cpu.run(["spec_e", "state_out"], feed)
        actual = self._replay(feed)
        for target, result in zip(reference, actual):
            delta = np.linalg.norm(result - target)
            if delta > 0.005 * max(np.linalg.norm(target), 1e-6):
                raise RuntimeError("DPDFNet CUDA result differs from CPU reference")

    @torch.inference_mode()
    def _replay(self, feed):
        with torch.cuda.stream(self.stream):
            self.spec.copy_(torch.from_numpy(feed["spec"]), non_blocking=True)
            self.state.copy_(torch.from_numpy(feed["state_in"]), non_blocking=True)
            self.graph.replay()
            # A single transfer returns the output and a fresh snapshot of the RNN
            # state. The caller's previous state remains valid until successful return.
            result = self.output.cpu().numpy()
        if not np.isfinite(result).all():
            raise RuntimeError("DPDFNet CUDA returned non-finite output")
        count = self.spec.numel()
        return result[:count].reshape(self.spec.shape), result[count:]

    def run(self, output_names, feed):
        if self.warning is None:
            try:
                return self._replay(feed)
            except Exception as exc:
                # Defer graph destruction until close. Never capture again on the
                # audio thread, even after StreamEnhancer.reset().
                self.backend = "cpu"
                self.warning = f"{type(exc).__name__}: {exc}"
        return self.cpu.run(output_names, feed)
