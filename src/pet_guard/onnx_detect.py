"""ONNX Runtime detector. CPU execution provider only."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from pet_guard.events import Detection
from pet_guard.yolo import decode_yolo, preprocess


class OnnxDetector:
    def __init__(
        self,
        model_path: str,
        *,
        input_size: int = 640,
        confidence: float = 0.35,
        iou: float = 0.45,
        threads: int = 2,
        class_ids: dict[str, int] | None = None,
    ) -> None:
        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(
                f"ONNX model not found at {path}. "
                "Run: python scripts/download_model.py"
            )
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = max(1, threads)
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(path),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.input_size = input_size
        self.confidence = confidence
        self.iou = iou
        self.class_ids = class_ids or {"cat": 15, "dog": 16}

    def detect(self, frame: np.ndarray) -> list[Detection]:
        blob, scale, pad_x, pad_y = preprocess(frame, self.input_size)
        outputs = self.session.run(None, {self.input_name: blob})
        height, width = frame.shape[:2]
        return decode_yolo(
            outputs[0],
            input_size=self.input_size,
            scale=scale,
            pad_x=pad_x,
            pad_y=pad_y,
            frame_width=width,
            frame_height=height,
            class_ids=self.class_ids,
            confidence=self.confidence,
            iou_threshold=self.iou,
        )
