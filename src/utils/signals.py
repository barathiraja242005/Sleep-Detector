import math
from typing import Tuple
import numpy as np


# FaceMesh landmark indices for eyes and mouth
# Using canonical 468-landmark set
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
MOUTH = [13, 14, 78, 308]  # top, bottom, left, right


def euclidean_distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def eye_aspect_ratio(landmarks: np.ndarray, eye_indices=LEFT_EYE) -> float:
    p1, p2, p3, p4, p5, p6 = [landmarks[i] for i in eye_indices]
    vert1 = euclidean_distance(p2, p6)
    vert2 = euclidean_distance(p3, p5)
    horiz = euclidean_distance(p1, p4)
    if horiz <= 1e-6:
        return 0.0
    return (vert1 + vert2) / (2.0 * horiz)


def mouth_aspect_ratio(landmarks: np.ndarray, mouth_indices=MOUTH) -> float:
    top, bottom, left, right = [landmarks[i] for i in mouth_indices]
    vert = euclidean_distance(top, bottom)
    horiz = euclidean_distance(left, right)
    if horiz <= 1e-6:
        return 0.0
    return vert / horiz


class SignalSmoother:
    def __init__(self, alpha: float = 0.6):
        self.alpha = alpha
        self.prev: float = math.nan

    def update(self, value: float) -> float:
        if math.isnan(self.prev):
            self.prev = value
        else:
            self.prev = self.alpha * value + (1 - self.alpha) * self.prev
        return self.prev
