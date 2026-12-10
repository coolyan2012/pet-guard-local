"""Color stand-in used by ``--mock``.

An orange blob is a cat and a blue blob is a dog. The built-in demo draws an
orange circle, so zones, meals, and MQTT can be tried without YOLO weights.
This is not an animal detector.
"""

from __future__ import annotations

import numpy as np

from pet_guard.events import Detection

# OpenCV HSV: H 0..179, S 0..255, V 0..255.
_RANGES = (
    ("cat", (5, 150, 150), (22, 255, 255)),
    ("dog", (100, 150, 150), (130, 255, 255)),
)
_MIN_AREA = 150.0


class MockDetector:
    def detect(self, frame: np.ndarray) -> list[Detection]:
        import cv2

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        found: list[Detection] = []
        for name, low, high in _RANGES:
            mask = cv2.inRange(hsv, np.array(low, dtype=np.uint8), np.array(high, dtype=np.uint8))
            contours, _hierarchy = cv2.findContours(
                mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            if not contours:
                continue
            contour = max(contours, key=cv2.contourArea)
            area = float(cv2.contourArea(contour))
            if area < _MIN_AREA:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            found.append(
                Detection(
                    class_name=name,
                    confidence=0.99,
                    xyxy=(float(x), float(y), float(x + w), float(y + h)),
                )
            )
        return found
