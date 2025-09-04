import time
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

from src.utils.signals import eye_aspect_ratio, mouth_aspect_ratio, SignalSmoother


@dataclass
class DrowsinessState:
    is_eye_closed: bool
    is_yawning: bool
    ear: float
    mar: float
    eye_closed_seconds: float
    yawn_seconds: float


class DrowsinessDetector:
    def __init__(self, ear_threshold: float, mar_threshold: float, close_seconds: float, yawn_seconds: float):
        self.ear_threshold = ear_threshold
        self.mar_threshold = mar_threshold
        self.close_seconds = close_seconds
        self.yawn_seconds = yawn_seconds

        self.ear_smoother = SignalSmoother(alpha=0.5)
        self.mar_smoother = SignalSmoother(alpha=0.5)

        self._eye_closed_start: Optional[float] = None
        self._yawn_start: Optional[float] = None

    def update(self, landmarks_xyz: np.ndarray) -> DrowsinessState:
        ear_raw = (eye_aspect_ratio(landmarks_xyz, eye_indices=[33,160,158,133,153,144]) +
                   eye_aspect_ratio(landmarks_xyz, eye_indices=[362,385,387,263,373,380])) / 2.0
        mar_raw = mouth_aspect_ratio(landmarks_xyz, mouth_indices=[13,14,78,308])

        ear = self.ear_smoother.update(ear_raw)
        mar = self.mar_smoother.update(mar_raw)

        now = time.time()
        is_eye_closed = ear < self.ear_threshold
        is_yawning = mar > self.mar_threshold

        if is_eye_closed:
            if self._eye_closed_start is None:
                self._eye_closed_start = now
        else:
            self._eye_closed_start = None

        if is_yawning:
            if self._yawn_start is None:
                self._yawn_start = now
        else:
            self._yawn_start = None

        eye_closed_seconds = (now - self._eye_closed_start) if self._eye_closed_start else 0.0
        yawn_seconds = (now - self._yawn_start) if self._yawn_start else 0.0

        return DrowsinessState(
            is_eye_closed=is_eye_closed,
            is_yawning=is_yawning,
            ear=ear,
            mar=mar,
            eye_closed_seconds=eye_closed_seconds,
            yawn_seconds=yawn_seconds,
        )
