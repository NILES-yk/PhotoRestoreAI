# ============================================================
# 数据集模块
# ============================================================

import os
import random
import cv2
import numpy as np
from torch.utils.data import Dataset
from typing import Optional, Tuple

from utils.image_utils import apply_degradation, add_film_grain, add_scratches


class OldPhotoDataset(Dataset):
    """
    老照片修复数据集。
    支持两种模式：
    1. 配对模式 (paired=True)  : HQ 目录存放高质量人脸，LQ 目录存放对应的退化图像
    2. 单目录模式 (paired=False): 只有 HQ 目录，LQ 由程序在线随机生成
    """

    EXTS = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')

    def __init__(self,
                 hq_dir: str,
                 lq_dir: Optional[str] = None,
                 resolution: int = 512,
                 augment: bool = True):
        self.hq_dir     = hq_dir
        self.lq_dir     = lq_dir
        self.resolution = resolution
        self.augment    = augment
        self.paired     = (lq_dir is not None and os.path.isdir(lq_dir))

        self.hq_paths   = self._scan(hq_dir)
        if self.paired:
            self.lq_paths = self._scan(lq_dir)
            # 保证数量一致（取交集文件名）
            hq_names = {os.path.splitext(os.path.basename(p))[0]: p
                        for p in self.hq_paths}
            lq_names = {os.path.splitext(os.path.basename(p))[0]: p
                        for p in self.lq_paths}
            common = sorted(set(hq_names) & set(lq_names))
            self.hq_paths = [hq_names[k] for k in common]
            self.lq_paths = [lq_names[k] for k in common]

        print(f'[Dataset] HQ={len(self.hq_paths)}, '
              f'paired={self.paired}, resolution={resolution}')

    def _scan(self, directory: str):
        paths = []
        for root, _, files in os.walk(directory):
            for f in files:
                if os.path.splitext(f)[1].lower() in self.EXTS:
                    paths.append(os.path.join(root, f))
        return sorted(paths)

    def __len__(self):
        return len(self.hq_paths)

    def __getitem__(self, idx: int) -> Tuple[np.ndarray, np.ndarray]:
        # 读取 HQ
        hq = cv2.imread(self.hq_paths[idx])
        if hq is None:
            hq = np.zeros((self.resolution, self.resolution, 3), dtype=np.uint8)
        hq = cv2.resize(hq, (self.resolution, self.resolution))

        if self.paired:
            lq = cv2.imread(self.lq_paths[idx])
            if lq is None:
                lq = hq.copy()
            lq = cv2.resize(lq, (self.resolution, self.resolution))
        else:
            lq = apply_degradation(hq)
            if random.random() < 0.4:
                lq = add_film_grain(lq)
            if random.random() < 0.3:
                lq = add_scratches(lq)

        if self.augment:
            hq, lq = self._augment(hq, lq)

        # BGR -> RGB, [0,255] -> [-1,1]
        hq_t = self._to_tensor(hq)
        lq_t = self._to_tensor(lq)
        return lq_t, hq_t

    def _augment(self, hq, lq):
        # 随机水平翻转
        if random.random() < 0.5:
            hq = cv2.flip(hq, 1)
            lq = cv2.flip(lq, 1)
        return hq, lq

    @staticmethod
    def _to_tensor(img_bgr: np.ndarray) -> np.ndarray:
        img = img_bgr[:, :, ::-1].astype(np.float32) / 127.5 - 1.0
        return img.transpose(2, 0, 1)  # (3, H, W)
