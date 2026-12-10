"""RK3588 detector using rknn-toolkit-lite2.

UNTESTED on real RK3588 hardware. Importing this module does nothing.
Constructing ``RknnDetector`` loads ``rknnlite`` and the ``.rknn`` file.
If the toolkit is missing, it raises ``RuntimeError`` and says so.
See ``docs/rk3588.md``.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from pet_guard.events import Detection
from pet_guard.yolo import decode_yolo, letterbox_rgb_uint8

log = logging.getLogger(__name__)

UNTESTED_NOTICE = (
    "RKNN backend is UNTESTED on real RK3588 hardware. "
    "See docs/rk3588.md."
)


class RknnDetector:
    """NPU detector for a converted YOLO model.

    UNTESTED on real RK3588 hardware.
    """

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
        del threads  # the lite runtime picks cores itself; kept for a shared signature
        log.warning(UNTESTED_NOTICE)
        try:
            from rknnlite.api import RKNNLite
        except ImportError as exc:
            raise RuntimeError(
                "rknn-toolkit-lite2 is not installed, so the RKNN backend cannot start. "
                + UNTESTED_NOTICE
            ) from exc
        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(
                f"RKNN model not found at {path}. "
                "Convert ONNX with scripts/convert_to_rknn.py on a build machine. "
                + UNTESTED_NOTICE
            )
        self._rknn = RKNNLite()
        loaded = self._rknn.load_rknn(str(path))
        if loaded != 0:
            raise RuntimeError(f"load_rknn failed ({loaded}). {UNTESTED_NOTICE}")
        ready = self._rknn.init_runtime()
        if ready != 0:
            raise RuntimeError(f"init_runtime failed ({ready}). {UNTESTED_NOTICE}")
        self.input_size = input_size
        self.confidence = confidence
        self.iou = iou
        self.class_ids = class_ids or {"cat": 15, "dog": 16}
        log.warning("Loaded %s. %s", path, UNTESTED_NOTICE)

    def detect(self, frame: np.ndarray) -> list[Detection]:
        rgb, scale, pad_x, pad_y = letterbox_rgb_uint8(frame, self.input_size)
        outputs = self._rknn.inference(inputs=[rgb])
        if not outputs:
            return []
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

    def close(self) -> None:
        release = getattr(self._rknn, "release", None)
        if callable(release):
            release()
