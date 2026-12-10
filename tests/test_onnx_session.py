"""ONNX Runtime wiring with a tiny constant graph, not a YOLO weight file."""

from pathlib import Path

import numpy as np
import pytest

from pet_guard.onnx_detect import OnnxDetector


def test_missing_model_points_at_the_download_script(tmp_path):
    with pytest.raises(FileNotFoundError, match="download_model"):
        OnnxDetector(str(tmp_path / "missing.onnx"))


def _write_constant_model(path: Path) -> None:
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from onnx import TensorProto, helper, numpy_helper

    vector = np.zeros((1, 84, 1), dtype=np.float32)
    vector[0, 0, 0] = 120.0
    vector[0, 1, 0] = 160.0
    vector[0, 2, 0] = 40.0
    vector[0, 3, 0] = 60.0
    vector[0, 4 + 15, 0] = 0.9

    images = helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 640, 640])
    output = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 84, 1])
    nodes = [
        helper.make_node("ReduceSum", ["images"], ["sum"], axes=[0, 1, 2, 3], keepdims=0),
        helper.make_node("Mul", ["sum", "zero"], ["nothing"]),
        helper.make_node("Reshape", ["nothing", "shape"], ["nothing_b"]),
        helper.make_node("Add", ["const", "nothing_b"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes,
        "constant-cat",
        [images],
        [output],
        initializer=[
            numpy_helper.from_array(vector, name="const"),
            numpy_helper.from_array(np.array(0.0, dtype=np.float32), name="zero"),
            numpy_helper.from_array(np.array([1, 1, 1], dtype=np.int64), name="shape"),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 11)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def test_onnxruntime_decodes_a_constant_cat_box(tmp_path):
    model = tmp_path / "constant.onnx"
    _write_constant_model(model)
    detector = OnnxDetector(
        str(model),
        input_size=640,
        confidence=0.35,
        iou=0.45,
        threads=1,
    )
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    found = detector.detect(frame)
    assert len(found) == 1
    assert found[0].class_name == "cat"
    assert found[0].confidence == pytest.approx(0.9)
    x1, y1, x2, y2 = found[0].xyxy
    assert (x1, y1, x2, y2) == pytest.approx((100.0, 50.0, 140.0, 110.0))
