import cv2
import numpy as np
from typing import Tuple

FFHQ_REF_PTS_512 = np.array([
    [192.98138, 239.94708],
    [318.90277, 240.1936],
    [256.63416, 314.01935],
    [201.26117, 371.41043],
    [313.08905, 371.15118],
], dtype=np.float32)


def get_ref_pts(resolution: int) -> np.ndarray:
    return FFHQ_REF_PTS_512 * (resolution / 512.0)


class FaceAligner:
    def __init__(self, resolution: int = 512):
        self.resolution = resolution
        self.ref_pts = get_ref_pts(resolution)

    def align(self, img_bgr: np.ndarray, landmarks_5: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        src = landmarks_5.astype(np.float32)
        M, _ = cv2.estimateAffinePartial2D(src, self.ref_pts, method=cv2.LMEDS)
        if M is None:
            M = cv2.getAffineTransform(src[:3], self.ref_pts[:3])

        aligned = cv2.warpAffine(
            img_bgr,
            M,
            (self.resolution, self.resolution),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        return aligned, M

    @staticmethod
    def _invert_affine(M: np.ndarray) -> np.ndarray:
        M3 = np.vstack([M, [0, 0, 1]])
        M3_inv = np.linalg.inv(M3)
        return M3_inv[:2]

    def restore_to_image(self, original_bgr: np.ndarray, restored_face: np.ndarray, M: np.ndarray, use_poisson: bool = True) -> np.ndarray:
        h, w = original_bgr.shape[:2]
        M_inv = self._invert_affine(M)

        restored_in_orig = cv2.warpAffine(restored_face, M_inv, (w, h), flags=cv2.INTER_LINEAR)

        face_mask = np.zeros((self.resolution, self.resolution), dtype=np.uint8)
        cx, cy = self.resolution // 2, self.resolution // 2
        ax, ay = int(self.resolution * 0.42), int(self.resolution * 0.48)
        cv2.ellipse(face_mask, (cx, cy), (ax, ay), 0, 0, 360, 255, -1)
        face_mask = cv2.GaussianBlur(face_mask, (51, 51), 0)

        mask_in_orig = cv2.warpAffine(face_mask, M_inv, (w, h), flags=cv2.INTER_LINEAR)
        mask_f = mask_in_orig.astype(np.float32)[:, :, np.newaxis] / 255.0

        result = original_bgr.copy().astype(np.float32)

        if use_poisson:
            mask_bin = (mask_in_orig > 10).astype(np.uint8) * 255
            ys, xs = np.where(mask_bin > 0)
            if len(xs) > 0:
                cx_orig = int((xs.min() + xs.max()) / 2)
                cy_orig = int((ys.min() + ys.max()) / 2)
                try:
                    result = cv2.seamlessClone(restored_in_orig, original_bgr, mask_bin, (cx_orig, cy_orig), cv2.NORMAL_CLONE).astype(np.float32)
                    return result.astype(np.uint8)
                except Exception:
                    pass

        result = restored_in_orig.astype(np.float32) * mask_f + result * (1 - mask_f)
        return result.astype(np.uint8)
