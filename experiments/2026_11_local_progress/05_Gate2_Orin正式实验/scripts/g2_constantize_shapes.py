"""Replace the dynamic Shape/Gather reshape-shape chains with constant shape tensors.

Ultralytics' attention block reshapes with ``x.view(b, c, 1, 1)`` and ``(x @ v).view(b, c, w, h)``.
The exporter turns those into ``Shape -> Gather -> Reshape`` chains, so the reshape target is a
computed value rather than a constant.  TensorRT cannot fold such a reshape into a layout
change, and the graph that does have constant shape tensors (the historical Gate 0.5 graph)
behaves completely differently: with dynamic shapes the head convolutions receive wrongly
laid out tensors and the class scores collapse to exactly zero.

This pass evaluates the shape chains on the static graph and rewrites them as ``Constant``
nodes, so the exported graph has the same structure as the one that is known to work.
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np


def constantize_shapes(graph, inference) -> Dict[str, Any]:
    """Rewrite Shape/Gather chains in ``graph`` into Constant nodes. Returns a small report."""
    from onnx import helper, numpy_helper

    shapes: Dict[str, List[int]] = {}
    for value in list(graph.value_info) + list(graph.input) + list(graph.output):
        tensor = value.type.tensor_type
        if not tensor.HasField("shape"):
            continue
        dims = []
        concrete = True
        for dim in tensor.shape.dim:
            if dim.HasField("dim_value"):
                dims.append(int(dim.dim_value))
            elif dim.HasField("dim_param") and dim.dim_param:
                concrete = False
                break
            else:
                concrete = False
                break
        if concrete:
            shapes[value.name] = dims

    constants: Dict[str, np.ndarray] = {}
    for initializer in graph.initializer:
        constants[initializer.name] = numpy_helper.to_array(initializer)
    replaced_nodes = 0
    replaced_consumers = 0

    def constant_for(name: str):
        """Value of a tensor, if it can be known statically."""
        if name in constants:
            return constants[name]
        return None

    changed = True
    rounds = 0
    while changed and rounds < 8:
        changed = False
        rounds += 1
        node_list = list(graph.node)
        for index, node in enumerate(node_list):
            if node.op_type == "Shape":
                source = node.input[0]
                value = constant_for(source)
                if value is None and source in shapes:
                    value = np.asarray(shapes[source], dtype=np.int64)
                if value is None:
                    continue
                replacement = helper.make_node(
                    "Constant", [], [node.output[0]], name=node.name + "_const",
                    value=numpy_helper.from_array(value.astype(np.int64)))
                node_list[index] = replacement
                constants[node.output[0]] = value
                shapes[node.output[0]] = list(value)
                replaced_nodes += 1
                changed = True
            elif node.op_type == "Gather":
                data = constant_for(node.input[0])
                indices = constant_for(node.input[1])
                if data is None or indices is None:
                    continue
                gather_index = np.asarray(indices, dtype=np.int64)
                if gather_index.size and (gather_index.max() >= data.size or gather_index.min() < 0):
                    continue
                value = np.take(data, gather_index)
                replacement = helper.make_node(
                    "Constant", [], [node.output[0]], name=node.name + "_const",
                    value=numpy_helper.from_array(value.astype(np.int64)))
                node_list[index] = replacement
                constants[node.output[0]] = value
                shapes[node.output[0]] = list(value)
                replaced_nodes += 1
                changed = True
        del graph.node[:]
        graph.node.extend(node_list)

    # Any Reshape whose target is still computed keeps the original behaviour; report it.
    remaining = sorted({node.name for node in graph.node
                        if node.op_type in ("Shape", "Gather")})
    dynamic_reshape = []
    for node in graph.node:
        if node.op_type != "Reshape":
            continue
        producer = None
        for candidate in graph.node:
            if node.input[1] in candidate.output:
                producer = candidate
                break
        if producer is not None and producer.op_type not in ("Constant",):
            dynamic_reshape.append({"reshape": node.name, "shape_source": producer.name,
                                    "shape_op": producer.op_type})
    return {
        "rounds": rounds,
        "nodes_replaced_by_constants": replaced_nodes,
        "remaining_shape_or_gather_nodes": remaining,
        "reshapes_with_computed_target": dynamic_reshape,
    }
