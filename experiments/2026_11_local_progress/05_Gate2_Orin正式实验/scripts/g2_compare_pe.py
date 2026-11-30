"""Compare the neighbourhood of the attention PE convolution between two ONNX graphs."""

from __future__ import annotations

from pathlib import Path
import sys

import onnx

BASE = Path(__file__).resolve().parents[1] / "artifacts" / "compare"


def describe(path: Path, label: str) -> None:
    graph = onnx.load(str(path)).graph
    producers = {output: node for node in graph.node for output in node.output}
    consumers = {}
    for node in graph.node:
        for name in node.input:
            consumers.setdefault(name, []).append(node)
    pe = None
    for node in graph.node:
        if node.op_type == "Conv" and node.name and "attn/pe" in node.name:
            pe = node
            break
    print("=" * 78)
    print(label, "|", path.name)
    print("  nodes:", len(graph.node))
    if pe is None:
        print("  PE conv not found")
        return
    print("  PE node:", pe.name)
    print("    inputs :", list(pe.input))
    print("    outputs:", list(pe.output))
    for name in pe.input:
        producer = producers.get(name)
        print("    input %-46s <- %s (%s)" % (
            name[:46], producer.name if producer else "GRAPH_INPUT", producer.op_type if producer else "-"))
    for name in pe.output:
        for consumer in consumers.get(name, []):
            print("    output %-45s -> %s (%s)" % (name[:45], consumer.name, consumer.op_type))
    for name in pe.input:
        producer = producers.get(name)
        if producer is None or producer.op_type != "DequantizeLinear":
            continue
        quantize = producers.get(producer.input[0])
        clip = producers.get(quantize.input[0]) if quantize else None
        print("    PE activation chain: %s(%s) -> %s(%s) -> %s(%s)" % (
            clip.name if clip else None, clip.op_type if clip else "-",
            quantize.name if quantize else None, quantize.op_type if quantize else "-",
            producer.name, producer.op_type))
        print("    clip inputs:", list(clip.input) if clip else None)
        if clip is not None:
            source = producers.get(clip.input[0])
            print("    clip source:", source.name if source else "GRAPH_INPUT",
                  source.op_type if source else "-")
            if source is not None:
                for consumer in consumers.get(source.output[0], []):
                    print("      clip source also consumed by:", consumer.name, consumer.op_type)
            print("    clip min/max dtypes:", [initializers[i].data_type for i in clip.input[1:]]
                  if clip else None)


if __name__ == "__main__":
    for name in sys.argv[1:] or ["historical_r_only_G1.onnx", "mine_int8_d1.onnx"]:
        describe(BASE / name, name)
