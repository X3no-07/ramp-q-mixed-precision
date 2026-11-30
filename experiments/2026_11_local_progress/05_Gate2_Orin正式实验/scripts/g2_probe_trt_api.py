"""Report the TensorRT and PyTorch API surface available on this board."""

import json

import tensorrt as trt
import torch

print("tensorrt", trt.__version__)
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device", torch.cuda.get_device_name(0))

print("\nIExecutionContext execute/tensor methods:")
print(sorted(m for m in dir(trt.IExecutionContext) if "execute" in m.lower() or "tensor" in m.lower()
                             or "bind" in m.lower() or "shape" in m.lower()))
print("\nIExecutionEngine binding/tensor methods:")
print(sorted(m for m in dir(trt.IExecutionEngine) if "bind" in m.lower() or "tensor" in m.lower()
                             or "shape" in m.lower()))
print("\nnetwork build methods sample:")
print(sorted(m for m in dir(trt.INetworkDefinition) if m.startswith("add_"))[:20])
print("\nMemoryPoolType:", [m for m in dir(trt.MemoryPoolType) if not m.startswith("_")])
try:
    print("builder.create_builder_config:", hasattr(trt.Builder, "create_builder_config"))
except Exception as exc:
    print("builder probe failed", exc)
