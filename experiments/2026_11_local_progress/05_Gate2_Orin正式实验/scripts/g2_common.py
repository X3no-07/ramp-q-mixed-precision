"""Shared preprocessing, NMS and decode used identically on the Windows PC and the Orin NX.

Every function here is a faithful re-implementation of the frozen local pipeline so that the
board produces byte-comparable inputs and the same post-NMS candidate set:

* ``letterbox`` mirrors ``ultralytics.data.augment.LetterBox((640,640), auto=False,
  scale_fill=False, scaleup=True, center=True, stride=32, padding_value=114,
  interpolation=cv2.INTER_LINEAR)`` as used by the frozen bundle ``core.Engine.input``.
* ``decode_raw`` mirrors ``ultralytics.utils.nms.non_max_suppression`` called through
  ``qualify_gate1_float_baseline.guarded_nms`` with
  ``conf_thres=0.001, iou_thres=0.7, agnostic=False, multi_label=False, max_det=1000,
  nc=10, max_time_img=60.0, max_nms=30000, max_wh=7680, return_idxs=True``.
* ``restore_boxes`` mirrors ``qualify_gate1_float_baseline.restored_predictions`` and returns
  the same ``[x1, y1, w, h, score, category]`` rows and anchor identities the frozen matcher
  consumes.

Nothing here may drift from the frozen definitions; ``g2_verify_equivalence.py`` re-checks the
board copy against the frozen local implementation.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

IMGSZ = 640
CONF_FLOOR = 0.001
IOU_THRESH = 0.7
MAX_DET = 1000
NC = 10
MAX_NMS = 30000
MAX_WH = 7680
STRIDE = 32
PADDING_VALUE = 114


def sha256_bytes(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path: Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    os.replace(str(temporary), str(path))


# --------------------------------------------------------------------------------------
# Preprocessing
# --------------------------------------------------------------------------------------

def letterbox(image: np.ndarray, size: int = IMGSZ) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Return the padded BGR canvas and the Ultralytics letterbox parameters.

    The arithmetic follows Ultralytics 8.4 ``LetterBox`` with ``auto=False`` and
    ``scale_fill=False``: the ratio is not reduced modulo the stride, so the padded canvas is
    always exactly ``size x size`` and the padding is symmetric to within one pixel.
    """
    import cv2

    if image is None or image.size == 0:
        raise ValueError("Cannot letterbox an empty image")
    height, width = image.shape[:2]
    ratio = min(size / height, size / width)
    new_width, new_height = int(round(width * ratio)), int(round(height * ratio))
    pad_width, pad_height = size - new_width, size - new_height
    top = int(round(pad_height / 2 - 0.1))
    bottom = int(round(pad_height / 2 + 0.1))
    left = int(round(pad_width / 2 - 0.1))
    right = int(round(pad_width / 2 + 0.1))
    resized = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
    canvas = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(PADDING_VALUE,) * 3
    )
    params = {
        "shape": (height, width),
        "new_shape": (size, size),
        "ratio": (ratio, ratio),
        "left": left,
        "top": top,
        "dw": pad_width,
        "dh": pad_height,
    }
    return canvas, params


def image_tensor(canvas: np.ndarray) -> np.ndarray:
    """Convert the padded BGR canvas into the NCHW float32 RGB input, scaled to [0, 1]."""
    rgb = canvas[:, :, ::-1].transpose(2, 0, 1)
    return (np.ascontiguousarray(rgb, dtype=np.float32) / 255.0)[None, ...]


def preprocess(blob: bytes) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Decode JPEG bytes and produce the engine input plus the letterbox parameters."""
    import cv2

    image = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError("Cannot decode image")
    canvas, params = letterbox(image)
    return image_tensor(canvas), params


# --------------------------------------------------------------------------------------
# Post-processing
# --------------------------------------------------------------------------------------

def decode_raw(raw: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Replicate the frozen ``guarded_nms`` call and return (detections, anchor indices).

    ``raw`` is the ``(1, 14, 8400)`` detector output.  The returned detection rows are
    ``[x1, y1, x2, y2, score, class_zero_based]`` in letterboxed pixels.
    """
    import torch
    import torchvision

    tensor = torch.from_numpy(np.ascontiguousarray(raw, dtype=np.float32)).clone()
    if tensor.ndim != 3 or tensor.shape[0] != 1 or tensor.shape[1] != 4 + NC:
        raise ValueError("Unexpected raw detector output shape: %r" % (tuple(tensor.shape),))

    conf_floor = CONF_FLOOR
    candidates = tensor[:, 4:4 + NC].amax(1) > conf_floor          # (1, 8400)
    anchors = torch.arange(tensor.shape[-1]).expand(1, -1)[..., None]

    prediction = tensor.transpose(-1, -2)                            # (1, 8400, 14)
    prediction[..., :4] = xywh2xyxy(prediction[..., :4])

    keep_rows: List[torch.Tensor] = []
    keep_anchors: List[torch.Tensor] = []
    for index in range(prediction.shape[0]):
        filtered = prediction[index][candidates[index]]
        filtered_anchors = anchors[index][candidates[index]]
        if filtered.shape[0] == 0:
            continue
        boxes, classes = filtered[:, :4], filtered[:, 4:4 + NC]
        conf, index_max = classes.max(1, keepdim=True)
        keep = conf.view(-1) > conf_floor
        merged = torch.cat((boxes, conf, index_max.float()), 1)[keep]
        filtered_anchors = filtered_anchors[keep]
        if merged.shape[0] == 0:
            continue
        if merged.shape[0] > MAX_NMS:
            order = merged[:, 4].argsort(descending=True)[:MAX_NMS]
            merged = merged[order]
            filtered_anchors = filtered_anchors[order]
        offset = merged[:, 5:6] * MAX_WH
        offset_boxes = merged[:, :4] + offset
        selected = torchvision.ops.nms(offset_boxes, merged[:, 4], IOU_THRESH)[:MAX_DET]
        keep_rows.append(merged[selected])
        keep_anchors.append(filtered_anchors[selected].view(-1))

    if not keep_rows:
        return np.zeros((0, 6), dtype=np.float32), np.zeros((0,), dtype=np.int64)
    detections = torch.cat(keep_rows, 0).numpy().astype(np.float32)
    anchor_ids = torch.cat(keep_anchors, 0).numpy().astype(np.int64)
    return detections, anchor_ids


def xywh2xyxy(boxes):
    """Convert xywh boxes to xyxy, matching ``ultralytics.utils.ops.xywh2xyxy``."""
    converted = boxes.clone() if hasattr(boxes, "clone") else boxes.copy()
    converted[..., 0] = boxes[..., 0] - boxes[..., 2] / 2
    converted[..., 1] = boxes[..., 1] - boxes[..., 3] / 2
    converted[..., 2] = boxes[..., 0] + boxes[..., 2] / 2
    converted[..., 3] = boxes[..., 1] + boxes[..., 3] / 2
    return converted


def restore_boxes(detections: np.ndarray, anchor_ids: np.ndarray, params: Dict[str, Any]) -> np.ndarray:
    """Map NMS boxes back to original pixels and emit the frozen matcher row layout.

    The frozen matcher consumes ``[x1, y1, w, h, score, category_one_based]`` rows and the
    original anchor identity.  Clipping is deliberately not applied here; the frozen matcher
    performs the ignore-region filter afterwards.
    """
    if detections.shape[0] == 0:
        return np.zeros((0, 6), dtype=np.float64)
    # The frozen implementation upcasts the NMS output to float64 before the
    # letterbox inverse, so the arithmetic must be float64 as well.
    values = np.asarray(detections, dtype=np.float64)
    ratio_x, ratio_y = params["ratio"]
    left, top = params["left"], params["top"]
    x1 = (values[:, 0] - left) / ratio_x
    y1 = (values[:, 1] - top) / ratio_y
    x2 = (values[:, 2] - left) / ratio_x
    y2 = (values[:, 3] - top) / ratio_y
    scores = values[:, 4]
    categories = values[:, 5] + 1.0
    return np.stack([x1, y1, x2 - x1, y2 - y1, scores, categories], axis=1)


def select_vehicle_classes(rows: np.ndarray, categories: Tuple[int, ...]) -> np.ndarray:
    """Keep only the evaluated VisDrone vehicle classes (1-based class ids)."""
    if rows.shape[0] == 0:
        return rows
    keep = np.isin(rows[:, 5].astype(np.int32), np.asarray(categories, dtype=np.int32))
    return rows[keep]
