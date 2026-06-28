import os
import cv2
import numpy as np
from typing import List, Optional


class FaceDetector:
    def __init__(self,
                 model_path: Optional[str] = None,
                 conf_threshold: float = 0.97,
                 device: str = 'cuda'):
        self.conf_threshold = conf_threshold
        self.device = device
        self.backend = self._init_backend(model_path)
        print(f'[FaceDetector] 使用后端: {self.backend}')

    def _init_backend(self, model_path: Optional[str]) -> str:
        try:
            from insightface.app import FaceAnalysis
            self._app = FaceAnalysis(
                name='buffalo_l',
                providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
            self._app.prepare(ctx_id=0 if self.device == 'cuda' else -1,
                              det_size=(512, 512))
            return 'insightface'
        except Exception:
            pass

        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        if os.path.exists(cascade_path):
            self._cascade = cv2.CascadeClassifier(cascade_path)
            if not self._cascade.empty():
                return 'opencv'

        self._cascade = None
        return 'none'

    def detect(self, img_bgr: np.ndarray) -> List[dict]:
        if self.backend == 'insightface':
            return self._detect_insightface(img_bgr)
        if self.backend == 'opencv':
            return self._detect_opencv(img_bgr)
        return []

    def _detect_insightface(self, img_bgr: np.ndarray) -> List[dict]:
        faces = self._app.get(img_bgr)
        results = []
        for f in faces:
            if f.det_score < self.conf_threshold:
                continue
            x1, y1, x2, y2 = f.bbox.astype(int).tolist()
            lm = f.kps.astype(np.float32) if f.kps is not None else None
            results.append({
                'bbox': [x1, y1, x2, y2],
                'confidence': float(f.det_score),
                'landmarks': lm,
            })
        return results

    def _detect_opencv(self, img_bgr: np.ndarray) -> List[dict]:
        if self._cascade is None or self._cascade.empty():
            return []
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        rects = self._cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
        results = []
        if len(rects) == 0:
            return results
        for (x, y, w, h) in rects:
            lm = self._estimate_landmarks(x, y, w, h)
            results.append({
                'bbox': [x, y, x + w, y + h],
                'confidence': 0.9,
                'landmarks': lm,
            })
        return results

    @staticmethod
    def _estimate_landmarks(x: int, y: int, w: int, h: int) -> np.ndarray:
        lm = np.array([
            [x + w * 0.35, y + h * 0.4],
            [x + w * 0.65, y + h * 0.4],
            [x + w * 0.50, y + h * 0.6],
            [x + w * 0.35, y + h * 0.75],
            [x + w * 0.65, y + h * 0.75],
        ], dtype=np.float32)
        return lm
