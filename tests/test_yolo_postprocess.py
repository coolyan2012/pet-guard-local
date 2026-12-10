"""YOLO head decoding without a weight file."""

import numpy as np
import pytest

from pet_guard.yolo import decode_yolo, letterbox, predictions_as_rows


def _tensor(rows, channels=84):
    count = len(rows)
    output = np.zeros((1, channels, count), dtype=np.float32)
    for index, (cx, cy, width, height, class_id, score) in enumerate(rows):
        output[0, 0, index] = cx
        output[0, 1, index] = cy
        output[0, 2, index] = width
        output[0, 3, index] = height
        output[0, 4 + class_id, index] = score
    return output


def _decode(output, **kwargs):
    settings = dict(
        input_size=640,
        scale=1.0,
        pad_x=0,
        pad_y=0,
        frame_width=640,
        frame_height=640,
        class_ids={"cat": 15, "dog": 16},
        confidence=0.35,
        iou_threshold=0.45,
    )
    settings.update(kwargs)
    return decode_yolo(output, **settings)


def test_cat_and_dog_survive_and_a_person_does_not():
    output = _tensor(
        [
            (100, 100, 40, 40, 15, 0.9),
            (400, 400, 50, 80, 16, 0.7),
            (200, 200, 30, 30, 0, 0.99),
            (300, 300, 30, 30, 15, 0.1),
        ]
    )
    found = _decode(output)
    assert [(det.class_name, round(det.confidence, 2)) for det in found] == [
        ("cat", 0.9),
        ("dog", 0.7),
    ]
    assert found[0].xyxy == (80.0, 80.0, 120.0, 120.0)


def test_nms_keeps_the_higher_score_of_two_overlapping_cats():
    output = _tensor(
        [
            (100, 100, 40, 40, 15, 0.9),
            (102, 100, 40, 40, 15, 0.6),
        ]
    )
    found = _decode(output)
    assert len(found) == 1
    assert found[0].confidence == pytest.approx(0.9)


def test_channels_last_layout_matches_channels_first():
    first = _tensor([(100, 120, 20, 30, 16, 0.8)])
    last = np.transpose(first, (0, 2, 1))
    assert predictions_as_rows(first).shape == (1, 84)
    assert predictions_as_rows(last).shape == (1, 84)
    a = _decode(first)
    b = _decode(last)
    assert a[0].class_name == b[0].class_name == "dog"
    assert a[0].xyxy == b[0].xyxy


def test_yolov5_objectness_is_multiplied_into_the_class_score():
    output = np.zeros((1, 85, 1), dtype=np.float32)
    output[0, 0, 0] = 100
    output[0, 1, 0] = 100
    output[0, 2, 0] = 40
    output[0, 3, 0] = 40
    output[0, 4, 0] = 0.5
    output[0, 5 + 16, 0] = 0.8
    found = _decode(output)
    assert len(found) == 1
    assert found[0].class_name == "dog"
    assert found[0].confidence == pytest.approx(0.4)


def test_letterbox_undo_maps_back_to_the_original_frame():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    canvas, scale, pad_x, pad_y = letterbox(frame, 640)
    assert canvas.shape == (640, 640, 3)
    assert scale == 1.0
    assert pad_x == 0
    assert pad_y == 80
    # Original box (100, 50, 180, 150) sits 80px lower on the square canvas.
    output = _tensor([(140, 180, 80, 100, 15, 0.95)])
    found = _decode(
        output,
        scale=scale,
        pad_x=pad_x,
        pad_y=pad_y,
        frame_width=640,
        frame_height=480,
    )
    assert len(found) == 1
    x1, y1, x2, y2 = found[0].xyxy
    assert (x1, y1, x2, y2) == (100.0, 50.0, 180.0, 150.0)


def test_empty_output_returns_no_detections():
    assert _decode(np.zeros((1, 84, 0), dtype=np.float32)) == []
