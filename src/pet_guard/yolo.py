"""YOLO ONNX preprocess and postprocess (YOLOv8 / YOLO11 nano).

Ultralytics ONNX exports are RGB, 0..1, NCHW. The box head is ``cx, cy, w, h``
in pixels of the square network input, followed by per-class scores. YOLOv5-style
outputs with a leading objectness score (85 values) are accepted too.

The channel axis is the small one: ``(1, 84, N)`` or ``(1, N, 84)``.
Class ids default to COCO: cat=15, dog=16. Only those classes are returned.
"""

from __future__ import annotations

import numpy as np

from pet_guard.events import Detection

_KNOWN_CHANNELS = set(range(6, 128))


def letterbox(
    frame: np.ndarray,
    new_size: int,
    color: tuple[int, int, int] = (114, 114, 114),
) -> tuple[np.ndarray, float, int, int]:
    """Fit ``frame`` into a square canvas. Returns canvas, scale, pad_x, pad_y."""
    height, width = frame.shape[:2]
    if height <= 0 or width <= 0:
        raise ValueError("empty frame")
    scale = min(new_size / height, new_size / width)
    resized_w = max(1, min(new_size, int(round(width * scale))))
    resized_h = max(1, min(new_size, int(round(height * scale))))
    pad_x = (new_size - resized_w) // 2
    pad_y = (new_size - resized_h) // 2
    resized = _resize(frame, resized_w, resized_h)
    canvas = np.full((new_size, new_size, 3), color, dtype=np.uint8)
    canvas[pad_y : pad_y + resized_h, pad_x : pad_x + resized_w] = resized
    return canvas, scale, pad_x, pad_y


def preprocess(
    frame: np.ndarray,
    input_size: int,
) -> tuple[np.ndarray, float, int, int]:
    """Return NCHW float32 RGB in 0..1, plus letterbox metadata."""
    canvas, scale, pad_x, pad_y = letterbox(frame, input_size)
    rgb = canvas[:, :, ::-1]
    blob = np.transpose(rgb.astype(np.float32) / 255.0, (2, 0, 1))[None]
    return np.ascontiguousarray(blob), scale, pad_x, pad_y


def letterbox_rgb_uint8(
    frame: np.ndarray,
    input_size: int,
) -> tuple[np.ndarray, float, int, int]:
    """NHWC RGB uint8 canvas. Matches the RKNN config mean=0, std=255."""
    canvas, scale, pad_x, pad_y = letterbox(frame, input_size)
    rgb = np.ascontiguousarray(canvas[:, :, ::-1])
    return rgb, scale, pad_x, pad_y


def decode_yolo(
    output: np.ndarray,
    *,
    input_size: int,
    scale: float,
    pad_x: int,
    pad_y: int,
    frame_width: int,
    frame_height: int,
    class_ids: dict[str, int],
    confidence: float,
    iou_threshold: float,
    max_det: int = 20,
) -> list[Detection]:
    rows = predictions_as_rows(output)
    if rows.size == 0 or rows.shape[0] == 0 or rows.shape[1] < 6:
        return []
    class_scores = _class_scores(rows[:, 4:])
    boxes = _cxcywh_to_xyxy(rows[:, :4])
    boxes = _unletterbox(boxes, scale, pad_x, pad_y, frame_width, frame_height)

    kept: list[Detection] = []
    for name, index in class_ids.items():
        if index < 0 or index >= class_scores.shape[1]:
            continue
        scores = class_scores[:, index]
        mask = scores >= confidence
        if not np.any(mask):
            continue
        sel_boxes = boxes[mask]
        sel_scores = scores[mask]
        for pick in _nms(sel_boxes, sel_scores, iou_threshold):
            x1, y1, x2, y2 = (float(v) for v in sel_boxes[pick])
            if x2 - x1 < 1.0 or y2 - y1 < 1.0:
                continue
            kept.append(
                Detection(
                    class_name=name,
                    confidence=float(sel_scores[pick]),
                    xyxy=(x1, y1, x2, y2),
                )
            )
    kept.sort(key=lambda det: det.confidence, reverse=True)
    return kept[:max_det]


def predictions_as_rows(output: np.ndarray) -> np.ndarray:
    """Return ``(N, C)`` with ``C`` the box-plus-class width."""
    arr = np.asarray(output, dtype=np.float32)
    if arr.ndim == 3:
        if arr.shape[0] != 1:
            raise ValueError(f"expected batch size 1, got shape {tuple(arr.shape)}")
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"unexpected YOLO output shape {tuple(np.shape(output))}")
    channels_first = arr.shape[0] in _KNOWN_CHANNELS and (
        arr.shape[1] not in _KNOWN_CHANNELS or arr.shape[0] < arr.shape[1]
    )
    if channels_first:
        arr = arr.T
    return arr


def _class_scores(feats: np.ndarray) -> np.ndarray:
    # YOLOv5: objectness + 80 class scores.
    if feats.shape[1] == 81:
        return feats[:, :1] * feats[:, 1:]
    return feats


def _cxcywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    cx = boxes[:, 0]
    cy = boxes[:, 1]
    w = boxes[:, 2]
    h = boxes[:, 3]
    return np.stack([cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0], axis=1)


def _unletterbox(
    boxes: np.ndarray,
    scale: float,
    pad_x: int,
    pad_y: int,
    frame_width: int,
    frame_height: int,
) -> np.ndarray:
    out = boxes.copy()
    out[:, [0, 2]] -= pad_x
    out[:, [1, 3]] -= pad_y
    out /= scale if scale else 1.0
    out[:, [0, 2]] = np.clip(out[:, [0, 2]], 0, max(0, frame_width - 1))
    out[:, [1, 3]] = np.clip(out[:, [1, 3]], 0, max(0, frame_height - 1))
    return out


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list[int]:
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size:
        current = int(order[0])
        keep.append(current)
        if order.size == 1:
            break
        rest = order[1:]
        ious = _iou_one(boxes[current], boxes[rest])
        order = rest[ious < iou_threshold]
    return keep


def _iou_one(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_box = max(0.0, float(box[2] - box[0])) * max(0.0, float(box[3] - box[1]))
    areas = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(
        0.0, boxes[:, 3] - boxes[:, 1]
    )
    union = area_box + areas - inter
    return inter / np.maximum(union, 1e-6)


def _resize(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    import cv2

    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_LINEAR)
