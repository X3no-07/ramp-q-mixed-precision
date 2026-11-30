"""Engine loading and execution helpers shared by the board inference and latency scripts.

The board has TensorRT 8.5.2.2 and PyTorch 2.0.0+nv23.05.  TensorRT 8.5 exposes both the
older ``execute_async_v2`` binding interface and the newer name-based ``execute_async_v3``
interface, so the working one is selected once per engine by an actual execution and the
choice is recorded in the output.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

DTYPE_MAP = {
    "DataType.FLOAT": np.float32,
    "DataType.HALF": np.float16,
    "DataType.INT8": np.int8,
    "DataType.INT32": np.int32,
}


def torch_dtype(trt_dtype):
    import torch

    name = str(trt_dtype)
    if "FLOAT" in name and "INT" not in name:
        return torch.float32
    if "HALF" in name or "FP16" in name:
        return torch.float16
    if "INT8" in name:
        return torch.int8
    if "INT32" in name:
        return torch.int32
    if "BOOL" in name:
        return torch.bool
    raise ValueError("Unsupported binding dtype: " + name)


class LoadedEngine:
    """One deserialised engine with its device buffers and a validated execution path."""

    def __init__(self, engine_path: Path, config: str):
        import tensorrt as trt
        import torch

        self.trt = trt
        self.config = config
        self.engine_path = Path(engine_path)
        logger = trt.Logger(trt.Logger.WARNING)
        trt.init_libnvinfer_plugins(logger, "")
        self.runtime = trt.Runtime(logger)
        plan = self.engine_path.read_bytes()
        self.engine = self.runtime.deserialize_cuda_engine(plan)
        if self.engine is None:
            raise RuntimeError("Could not deserialise the engine: " + str(engine_path))
        self.context = self.engine.create_execution_context()
        self.names = [self.engine.get_binding_name(i) for i in range(self.engine.num_bindings)]
        self.shapes = [tuple(self.context.get_binding_shape(i)) for i in range(self.engine.num_bindings)]
        self.is_input = [bool(self.engine.binding_is_input(i)) for i in range(self.engine.num_bindings)]
        self.tensors: Dict[str, Any] = {}
        for index, name in enumerate(self.names):
            size = int(np.prod(self.shapes[index])) if self.shapes[index] else 1
            self.tensors[name] = torch.empty(size, dtype=torch_dtype(self.engine.get_binding_dtype(index)),
                                            device="cuda:0")
        self.stream = torch.cuda.Stream()
        self.execution_api = self._select_api()

    def _set_input(self, array: np.ndarray) -> None:
        import torch

        index = next(i for i, name in enumerate(self.names) if self.is_input[i])
        shape = self.shapes[index]
        expected = int(np.prod(shape))
        flat = np.ascontiguousarray(array, dtype=np.float32).reshape(-1)
        if flat.size != expected:
            raise ValueError("Input size mismatch: %d vs %d" % (flat.size, expected))
        self.tensors[self.names[index]].copy_(torch.from_numpy(flat))

    def _run(self) -> None:
        import torch

        pointers = [int(self.tensors[name].data_ptr()) for name in self.names]
        if self.execution_api == "execute_async_v3":
            # TensorRT 8.5: the addresses are set per tensor and the call takes only the
            # stream handle.
            for index, name in enumerate(self.names):
                self.context.set_tensor_address(name, pointers[index])
            ok = self.context.execute_async_v3(self.stream.cuda_stream)
        else:
            # TensorRT 8.5: the binding list comes first and holds the device pointers.
            ok = self.context.execute_async_v2(pointers, self.stream.cuda_stream)
        if not ok:
            raise RuntimeError("TensorRT execution failed")
        self.stream.synchronize()

    def _select_api(self) -> str:
        """Pick the execution interface that produces a finite output."""
        import torch

        index = next(i for i, name in enumerate(self.names) if self.is_input[i])
        probe = np.zeros(self.shapes[index], dtype=np.float32)
        errors = []
        for api in ("execute_async_v3", "execute_async_v2"):
            try:
                self.execution_api = api
                self._set_input(probe)
                self._run()
                output = self.read_output()
                if np.isfinite(output).all():
                    return api
                errors.append(api + ": non-finite output")
            except Exception as error:
                errors.append(api + ": " + type(error).__name__ + ": " + str(error))
        raise RuntimeError("No usable TensorRT execution interface: " + "; ".join(errors))

    def read_output(self) -> np.ndarray:
        import torch

        index = next(i for i, name in enumerate(self.names) if not self.is_input[i])
        name = self.names[index]
        return self.tensors[name].cpu().numpy().reshape(self.shapes[index])

    def infer(self, array: np.ndarray) -> np.ndarray:
        self._set_input(array)
        self._run()
        return self.read_output()

    def describe(self) -> Dict[str, Any]:
        return {
            "config": self.config,
            "engine_path": str(self.engine_path),
            "execution_api": self.execution_api,
            "bindings": [
                {"name": name, "input": self.is_input[index], "shape": list(self.shapes[index]),
                 "dtype": str(self.engine.get_binding_dtype(index))}
                for index, name in enumerate(self.names)
            ],
        }


def load_engines(engine_root: Path, configs: List[str]) -> Dict[str, LoadedEngine]:
    engines = {}
    for config in configs:
        path = Path(engine_root) / config / "model.engine"
        if not path.is_file():
            raise FileNotFoundError("Missing engine: " + str(path))
        engines[config] = LoadedEngine(path, config)
    return engines
