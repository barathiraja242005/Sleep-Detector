import time
from typing import Optional, Tuple

import cv2
import numpy as np

try:
    import mediapipe as mp
    MP_AVAILABLE = True
except Exception:
    MP_AVAILABLE = False


class FaceMeshTracker:
    def __init__(self, max_num_faces: int = 1):
        if not MP_AVAILABLE:
            raise RuntimeError("MediaPipe is not installed. Please install a compatible build.")
        self.mp_face_mesh = mp.solutions.face_mesh
        self.mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=max_num_faces,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

    def process(self, frame_bgr: np.ndarray) -> Optional[np.ndarray]:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        res = self.mesh.process(rgb)
        if not res.multi_face_landmarks:
            return None
        face = res.multi_face_landmarks[0]
        landmarks = []
        h, w = frame_bgr.shape[:2]
        for lm in face.landmark:
            x = lm.x * w
            y = lm.y * h
            z = lm.z * w  # scale z by width
            landmarks.append([x, y, z])
        return np.array(landmarks, dtype=np.float32)

    def draw(self, frame_bgr: np.ndarray, draw_landmarks: bool = False) -> None:
        if not draw_landmarks:
            return
        # Drawing is handled externally using mp.solutions.drawing_utils if needed
        pass

    def close(self):
        self.mesh.close()
