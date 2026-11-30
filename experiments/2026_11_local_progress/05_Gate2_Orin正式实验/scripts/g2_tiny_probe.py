"""Build the tiny Q/DQ network on the board with several trtexec variants and compare to ORT."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path("/home/nvidia/rampq/gate2/tiny")
OUT = Path("/home/nvidia/rampq/gate2/tiny/results")
OUT.mkdir(parents=True, exist_ok=True)
TRTEXEC = "/usr/src/tensorrt/bin/trtexec"

VARIANTS = {
    "A_io_formats": ["--int8", "--fp16", "--noTF32", "--memPoolSize=workspace:1024",
                     "--buildOnly", "--profilingVerbosity=detailed",
                     "--inputIOFormats=fp32:chw", "--outputIOFormats=fp32:chw"],
    "B_no_io_formats": ["--int8", "--fp16", "--noTF32", "--memPoolSize=workspace:1024",
                        "--buildOnly", "--profilingVerbosity=detailed"],
    "C_obey": ["--int8", "--fp16", "--noTF32", "--memPoolSize=workspace:1024",
               "--buildOnly", "--profilingVerbosity=detailed", "--precisionConstraints=obey",
               "--inputIOFormats=fp32:chw", "--outputIOFormats=fp32:chw"],
}

runner = r'''
import json, sys
import numpy as np, torch, tensorrt as trt
plan_path, input_path, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
logger = trt.Logger(trt.Logger.WARNING)
runtime = trt.Runtime(logger)
engine = runtime.deserialize_cuda_engine(open(plan_path, 'rb').read())
context = engine.create_execution_context()
names = [engine.get_binding_name(i) for i in range(engine.num_bindings)]
tensors = {}
for i, n in enumerate(names):
    shape = tuple(context.get_binding_shape(i))
    size = int(np.prod(shape)) if shape else 1
    dt = torch.float32 if 'FLOAT' in str(engine.get_binding_dtype(i)) else torch.float16
    tensors[n] = torch.empty(size, dtype=dt, device='cuda')
inp = np.load(input_path)
inp = inp.astype(np.float32).reshape(-1)
idx = [i for i, n in enumerate(names) if engine.binding_is_input(i)][0]
tensors[names[idx]].copy_(torch.from_numpy(inp))
stream = torch.cuda.Stream()
ptrs = [int(tensors[n].data_ptr()) for n in names]
for i, n in enumerate(names):
    context.set_tensor_address(n, ptrs[i])
ok = context.execute_async_v3(stream.cuda_stream)
stream.synchronize()
out_i = [i for i, n in enumerate(names) if not engine.binding_is_input(i)][0]
out = tensors[names[out_i]].cpu().numpy().reshape(tuple(context.get_binding_shape(out_i)))
np.save(out_path, out)
print('OK bindings', names, 'out shape', out.shape)
'''

runner_path = OUT / "run_engine.py"
runner_path.write_text(runner, encoding="utf-8")

reference = np.load(ROOT / "reference.npy")
images = np.load(ROOT / "input.npy")
results = {}

for name, flags in VARIANTS.items():
    engine_path = OUT / ("%s.engine" % name)
    command = [TRTEXEC, "--onnx=" + str(ROOT / "tiny_qdq.onnx"), "--saveEngine=" + str(engine_path)] + flags
    log = OUT / ("%s.log" % name)
    with log.open("w") as handle:
        code = subprocess.call(command, stdout=handle, stderr=subprocess.STDOUT)
    if code != 0 or not engine_path.is_file():
        errors = [line.strip() for line in log.read_text(errors="replace").splitlines()
                  if "[E]" in line][:2]
        results[name] = {"status": "BUILD_FAILED", "errors": errors}
        print("### %-16s BUILD FAILED: %s" % (name, errors[:1]))
        continue
    out_path = OUT / ("%s.npy" % name)
    run = subprocess.run(["python3", str(runner_path), str(engine_path), str(ROOT / "input.npy"),
                          str(out_path)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         universal_newlines=True)
    if run.returncode != 0:
        results[name] = {"status": "RUN_FAILED", "error": run.stdout[-400:]}
        print("### %-16s RUN FAILED" % name)
        continue
    actual = np.load(out_path)
    ratio = float(reference.max() / max(actual.max(), 1e-30))
    results[name] = {
        "status": "OK",
        "reference_max": float(reference.max()),
        "actual_max": float(actual.max()),
        "max_abs_difference": float(np.abs(reference - actual).max()),
        "scale_ratio": ratio,
    }
    print("### %-16s ref_max=%.6f trt_max=%.8f ratio=%.4f maxdiff=%.6g"
          % (name, reference.max(), actual.max(), ratio, results[name]["max_abs_difference"]))

(OUT / "variant_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
print("written", OUT / "variant_results.json")
