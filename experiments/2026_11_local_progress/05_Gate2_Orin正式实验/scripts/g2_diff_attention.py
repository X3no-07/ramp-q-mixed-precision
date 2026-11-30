"""Diff the attention block between the historical graph and the new one, node by node."""

from __future__ import annotations

from pathlib import Path
import sys

import onnx

BASE = Path(__file__).resolve().parents[1] / "artifacts" / "compare"


def attention_nodes(path: Path):
    graph = onnx.load(str(path)).graph
    rows = []
    for node in graph.node:
        if "attn" in (node.name or ""):
            rows.append((node.name, node.op_type, tuple(node.input), tuple(node.output)))
    return rows


def main() -> None:
    left = attention_nodes(BASE / "historical_r_only_G1.onnx")
    right = attention_nodes(BASE / "mine_int8_d1.onnx")
    left_map = {row[0]: row for row in left}
    right_map = {row[0]: row for row in right}
    print("historical attention nodes:", len(left), " new attention nodes:", len(right))
    print()
    for name in sorted(set(left_map) | set(right_map)):
        a = left_map.get(name)
        b = right_map.get(name)
        if a == b:
            continue
        print("### %s" % name)
        print("  HIST : op=%s in=%s out=%s" % (a[1], a[2], a[3]) if a else "  HIST : <absent>")
        print("  NEW  : op=%s in=%s out=%s" % (b[1], b[2], b[3]) if b else "  NEW  : <absent>")
    print()
    print("=== node-name sets only in one graph ===")
    print("only historical:", sorted(set(left_map) - set(right_map)))
    print("only new       :", sorted(set(right_map) - set(left_map)))


if __name__ == "__main__":
    main()
