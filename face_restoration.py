import os
import sys
import time
from typing import Optional, Tuple

from PIL import Image

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from inpainting import LamaInpainter
from utils.image_utils import pil2cv, cv2pil


class FaceRestorer:
    def __init__(self):
        self.inpainter = LamaInpainter()
        print('[FaceRestorer] 初始化完成（LaMa Only）')

    def restore(
        self,
        pil_image: Image.Image,
        use_lama: bool = True,
        manual_mask: Optional[object] = None,
        require_lama: bool = False,
    ) -> Tuple[Image.Image, str]:
        t0 = time.time()
        img_bgr = pil2cv(pil_image)
        log = [f'输入尺寸: {pil_image.width}x{pil_image.height}']

        if use_lama:
            t_lama = time.time()
            out_bgr, lama_msg = self.inpainter.inpaint(
                img_bgr,
                manual_mask=manual_mask,
                require_lama=require_lama,
            )
            log.append(f'{lama_msg} (耗时={time.time()-t_lama:.2f}s)')
        else:
            out_bgr = img_bgr
            log.append('LaMa链路: 关闭，返回原图')

        log.append(f'总耗时: {time.time()-t0:.2f}s')
        log.append('修复引擎: LaMa')
        return cv2pil(out_bgr), '\n'.join(log)


_restorer: FaceRestorer = None


def _get_restorer() -> FaceRestorer:
    global _restorer
    if _restorer is None:
        _restorer = FaceRestorer()
    return _restorer


def detect_faces(image: Image.Image):
    _ = image
    return [], '当前为 LaMa-only 模式：已移除 GPEN 人脸检测/增强链路\n'


def restore_face(image: Image.Image, face_locations=None):
    _ = face_locations
    restorer = _get_restorer()
    result, log = restorer.restore(image, use_lama=True)
    return result, log
