"""Range calibration and precision arms for the separate RUOD-R development run.

The histogram observation follows the image-only procedure used in report 67.
Historical gate0 entry points and their max-abs defaults remain available.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import gate0


def histogram_ranges(counts: np.ndarray, maximum: float) -> tuple[dict, dict]:
    counts = np.asarray(counts, dtype=np.float64)
    if counts.ndim != 1 or not counts.size or counts.sum() <= 0:
        raise ValueError("Require a nonempty activation histogram")
    if not np.isfinite(counts).all() or (counts < 0).any() or not math.isfinite(maximum) or maximum < 0:
        raise ValueError("Invalid histogram or activation maximum")
    maximum = max(float(maximum), 1e-12)
    centers = (np.arange(len(counts)) + 0.5) * maximum / len(counts)
    cumulative = np.cumsum(counts)

    def percentile_range(percent: float) -> float:
        index = np.searchsorted(cumulative, cumulative[-1] * percent / 100.0)
        return min(maximum, (int(index) + 1) * maximum / len(counts))

    candidates = np.unique(np.concatenate((maximum * np.linspace(0.1, 1, 91),
        [percentile_range(percent) for percent in (99, 99.9, 99.99, 99.999, 100)])))
    scales = candidates[:, None] / 127.0
    reconstructed = np.clip(np.rint(centers[None, :] / scales), 0, 127) * scales
    errors = ((reconstructed - centers[None, :]) ** 2 * counts[None, :]).sum(1) / counts.sum()
    best = int(np.argmin(errors))
    ranges = {"maxabs": maximum, "mse": float(candidates[best]),
              "percentile_99.99": percentile_range(99.99)}
    details = {"sampled_values": int(counts.sum()), "mse": float(errors[best]),
               "maxabs_mse": float(errors[np.flatnonzero(candidates == maximum)[0]]),
               "mse_clip_fraction": float(candidates[best] / maximum)}
    return ranges, details


def calibrate_ranges(model: nn.Module, paths: list[Path], size: int, device: torch.device,
                     log_path: Path, destination: Path, conv_rows=None) -> dict[str, dict[str, float]]:
    rows = gate0.list_conv_modules(model) if conv_rows is None else conv_rows
    maxima = gate0.calibrate(model, paths, size, device, log_path, rows)
    histograms = {name: np.zeros(4096, dtype=np.int64) for name in maxima}
    observations = {name: 0 for name in maxima}

    def hook(name):
        def capture(_module, inputs):
            values = inputs[0].detach().reshape(-1)
            step = max(1, math.ceil(values.numel() / 32768))
            sample = values[::step].abs().float().cpu().numpy().astype(np.float64)
            if not np.isfinite(sample).all():
                raise ValueError(f"Nonfinite calibration activation: {name}")
            maximum = max(maxima[name], 1e-12)
            if (sample > maximum * (1 + 1e-6)).any():
                raise ValueError(f"Calibration range changed between passes: {name}")
            bins = np.minimum((sample / maximum * 4096).astype(np.int64), 4095)
            histograms[name] += np.bincount(bins, minlength=4096)
            observations[name] += 1
        return capture

    handles = [module.register_forward_pre_hook(hook(name))
               for name, module, _ in rows]
    try:
        with torch.inference_mode():
            for index, path in enumerate(paths, 1):
                tensor, *_ = gate0.image_tensor(path, size, device)
                model(tensor)
                if index % 16 == 0:
                    gate0.append_log(log_path, f"histogram calibration {index}/{len(paths)}")
    finally:
        for handle in handles:
            handle.remove()
    if any(count != len(paths) for count in observations.values()):
        raise ValueError("Incomplete convolution calibration coverage")
    methods = {method: {} for method in ("maxabs", "mse", "percentile_99.99")}
    details = {}
    for name in maxima:
        ranges, details[name] = histogram_ranges(histograms[name], maxima[name])
        for method, maximum in ranges.items():
            methods[method][name] = maximum
    destination.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination / "histograms.npz", **histograms)
    gate0.write_json(destination / "ranges.json", {"ranges": methods, "details": details,
        "observations": observations, "bins": 4096, "sample_limit_per_image_conv": 32768})
    return methods


class PrecisionConv(gate0.QDQConv2d):
    def __init__(self, original, name, group, maximum):
        super().__init__(original, name, group, maximum)
        self.restore_fp16 = False
        self.keep_input_float = False
        self.register_buffer("float16_weight", original.weight.detach().half())
        self.register_buffer("float16_bias", None if original.bias is None else original.bias.detach().half())

    def forward(self, tensor):
        if not self.enabled and self.restore_fp16:
            output = F.conv2d(tensor.half(), self.float16_weight, self.float16_bias,
                              self.original.stride, self.original.padding,
                              self.original.dilation, self.original.groups)
            return output.to(tensor.dtype)
        if self.enabled and self.keep_input_float:
            return F.conv2d(tensor, self.quantized_weight.to(tensor), self.original.bias,
                            self.original.stride, self.original.padding,
                            self.original.dilation, self.original.groups)
        return super().forward(tensor)


def install(model, ranges, conv_rows=None):
    wrappers = []
    for name, module, group in gate0.list_conv_modules(model) if conv_rows is None else conv_rows:
        wrapper = PrecisionConv(module, name, group, ranges[name])
        gate0.replace_child(model, name, wrapper)
        wrappers.append(wrapper)
    if wrappers[0].name != "model.0.conv":
        raise ValueError("Unexpected first convolution")
    return wrappers


def configure(wrappers, arm, ranges=None):
    allowed = {"FP32", "Q", "R_G1", "R_stem", "R_G1_FP16", "R_stem_FP16", "R_input"}
    if arm not in allowed:
        raise ValueError(f"Unknown precision arm: {arm}")
    for wrapper in wrappers:
        restore = arm == "FP32" or (arm.startswith("R_G1") and wrapper.group == "G1") or (
            arm.startswith("R_stem") and wrapper.name == "model.0.conv")
        wrapper.enabled = not restore
        wrapper.restore_fp16 = arm.endswith("_FP16") and restore
        wrapper.keep_input_float = arm == "R_input" and wrapper.name == "model.0.conv"
        if ranges is not None:
            wrapper.activation_scale.fill_(max(float(ranges[wrapper.name]) / 127, 1e-12))
