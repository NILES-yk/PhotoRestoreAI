import os
import sys
from typing import Optional, Tuple

import cv2
import numpy as np
import torch


def _patch_numpy_for_legacy_deps() -> None:
    if hasattr(np, 'sctypes'):
        return
    np.sctypes = {
        'int': [np.int8, np.int16, np.int32, np.int64],
        'uint': [np.uint8, np.uint16, np.uint32, np.uint64],
        'float': [np.float16, np.float32, np.float64],
        'complex': [np.complex64, np.complex128],
        'others': [np.bool_, np.object_, np.str_, np.bytes_],
    }


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOCAL_LAMA_DIR = os.path.join(BASE_DIR, 'lama')
if os.path.isdir(LOCAL_LAMA_DIR) and LOCAL_LAMA_DIR not in sys.path:
    sys.path.insert(0, LOCAL_LAMA_DIR)

from config import LAMA_CONFIG


class LamaInpainter:
    def is_lama_ready(self) -> Tuple[bool, str]:
        return self._lama_ready, self._lama_error

    def __init__(self):
        self.config = LAMA_CONFIG
        self.backend = 'opencv_inpaint'
        self._model = None
        self._predict_config = None
        self._move_to_device = None
        self._lama_ready = False
        self._lama_error = ''
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        if self.config.get('enabled', True):
            self._try_init_lama()

    def _try_init_lama(self) -> None:
        model_dir = self.config.get('model_dir', '')
        config_path = self.config.get('config_path', '')
        checkpoint_path = self.config.get('checkpoint_path', '')

        if not os.path.isdir(model_dir):
            self._lama_error = f'LaMa模型目录不存在: {model_dir}'
            return
        if not os.path.exists(config_path):
            self._lama_error = f'LaMa配置文件不存在: {config_path}'
            return
        if not os.path.exists(checkpoint_path):
            self._lama_error = f'LaMa权重不存在: {checkpoint_path}'
            return

        try:
            _patch_numpy_for_legacy_deps()
            from omegaconf import OmegaConf
            from saicinpainting.evaluation.utils import move_to_device
            from saicinpainting.training.trainers import load_checkpoint
        except Exception as exc:
            self._lama_error = (
                'LaMa依赖不可用，请安装官方 saicinpainting 及 omegaconf 依赖；'
                f'当前错误: {exc}'
            )
            return

        try:
            predict_config = OmegaConf.load(config_path)
            train_config_path = os.path.join(model_dir, 'config.yaml')
            train_config = OmegaConf.load(train_config_path)
            train_config.training_model.predict_only = True
            train_config.visualizer.kind = 'noop'

            model = load_checkpoint(train_config, checkpoint_path, strict=False, map_location='cpu')
            model.freeze()
            model.to(self.device)
            model.eval()

            self._model = model
            self._predict_config = predict_config
            self._move_to_device = move_to_device
            self._lama_ready = True
            self.backend = 'lama'
            print(f'[LaMa] 已加载真实LaMa模型: {checkpoint_path}')
        except Exception as exc:
            self._lama_error = f'LaMa模型初始化失败: {exc}'
            self._model = None
            self._predict_config = None
            self._move_to_device = None
            self._lama_ready = False

    def _build_damage_mask(self, img_bgr: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

        white = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, np.ones((9, 9), np.uint8))
        _, mask_w = cv2.threshold(white, 12, 255, cv2.THRESH_BINARY)

        black = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((9, 9), np.uint8))
        _, mask_b = cv2.threshold(black, 14, 255, cv2.THRESH_BINARY)

        value = hsv[:, :, 2]
        saturation = hsv[:, :, 1]
        local_bg = cv2.GaussianBlur(gray, (0, 0), 15)
        bright_delta = cv2.subtract(gray, local_bg)

        highlight = cv2.inRange(value, 218, 255)
        low_sat = cv2.inRange(saturation, 0, 70)
        bright_anomaly = cv2.inRange(bright_delta, 14, 255)
        mask_hole_seed = cv2.bitwise_and(highlight, low_sat)
        mask_hole_seed = cv2.bitwise_and(mask_hole_seed, bright_anomaly)
        mask_hole_seed = cv2.morphologyEx(mask_hole_seed, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=1)
        mask_hole_seed = cv2.morphologyEx(mask_hole_seed, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8), iterations=2)
        mask_hole_seed = self._filter_components(mask_hole_seed, min_area=12, max_area_ratio=0.40)

        crack_seed = cv2.bitwise_or(mask_w, mask_b)
        grow_seed = cv2.bitwise_or(mask_hole_seed, crack_seed)
        loose_highlight = cv2.inRange(value, 200, 255)
        loose_low_sat = cv2.inRange(saturation, 0, 95)
        loose_delta = cv2.inRange(bright_delta, 8, 255)
        grow_region = cv2.bitwise_and(loose_highlight, loose_low_sat)
        grow_region = cv2.bitwise_and(grow_region, loose_delta)
        grow_region = cv2.morphologyEx(grow_region, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8), iterations=2)
        mask_hole = self._region_grow(grow_seed, grow_region, iterations=24)
        mask_hole = cv2.bitwise_or(mask_hole, mask_hole_seed)
        mask_hole = self._filter_components(mask_hole, min_area=12, max_area_ratio=0.40)

        mask = cv2.bitwise_or(crack_seed, mask_hole)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8), iterations=2)
        mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=2)

        ratio = float((mask > 0).mean())
        if ratio > 0.25:
            _, mask_w = cv2.threshold(white, 28, 255, cv2.THRESH_BINARY)
            _, mask_b = cv2.threshold(black, 28, 255, cv2.THRESH_BINARY)
            crack_seed = cv2.bitwise_or(mask_w, mask_b)
            grow_seed = cv2.bitwise_or(mask_hole_seed, crack_seed)
            mask_hole = self._region_grow(grow_seed, grow_region, iterations=12)
            mask_hole = cv2.bitwise_or(mask_hole, mask_hole_seed)
            mask_hole = self._filter_components(mask_hole, min_area=24, max_area_ratio=0.22)
            mask = cv2.bitwise_or(crack_seed, mask_hole)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=1)

        ratio = float((mask > 0).mean())
        max_ratio = float(self.config.get('max_mask_ratio', 0.40))
        if ratio > max_ratio:
            return np.zeros_like(mask)

        return mask

    @staticmethod
    def _region_grow(seed_mask: np.ndarray, allowed_mask: np.ndarray, iterations: int = 12) -> np.ndarray:
        seed = (seed_mask > 0).astype(np.uint8) * 255
        allowed = (allowed_mask > 0).astype(np.uint8) * 255
        if np.count_nonzero(seed) == 0 or np.count_nonzero(allowed) == 0:
            return seed

        kernel = np.ones((3, 3), np.uint8)
        grown = seed.copy()
        for _ in range(iterations):
            expanded = cv2.dilate(grown, kernel, iterations=1)
            expanded = cv2.bitwise_and(expanded, allowed)
            if np.array_equal(expanded, grown):
                break
            grown = expanded
        return grown

    @staticmethod
    def _filter_components(mask: np.ndarray, min_area: int = 40, max_area_ratio: float = 0.22) -> np.ndarray:
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), 8)
        if num_labels <= 1:
            return np.zeros_like(mask)

        h, w = mask.shape[:2]
        max_area = h * w * max_area_ratio
        out = np.zeros_like(mask)
        for label in range(1, num_labels):
            area = int(stats[label, cv2.CC_STAT_AREA])
            if min_area <= area <= max_area:
                out[labels == label] = 255
        return out

    def _pad_to_mod(self, img_rgb: np.ndarray, mask: np.ndarray, mod: int) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int]]:
        h, w = img_rgb.shape[:2]
        pad_h = (mod - h % mod) % mod
        pad_w = (mod - w % mod) % mod
        if pad_h == 0 and pad_w == 0:
            return img_rgb, mask, (h, w)
        img_pad = cv2.copyMakeBorder(img_rgb, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
        mask_pad = cv2.copyMakeBorder(mask, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=0)
        return img_pad, mask_pad, (h, w)

    @torch.no_grad()
    def _inpaint_lama(self, img_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
        if not self._lama_ready or self._model is None or self._move_to_device is None:
            raise RuntimeError(self._lama_error or 'LaMa模型未初始化')

        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        mod = int(self.config.get('pad_mod', 8))
        img_pad, mask_pad, (h, w) = self._pad_to_mod(img_rgb, mask, mod=mod)

        image_t = torch.from_numpy(img_pad.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
        mask_t = torch.from_numpy((mask_pad > 0).astype(np.float32)).unsqueeze(0).unsqueeze(0)

        batch = {'image': image_t, 'mask': mask_t}
        batch = self._move_to_device(batch, self.device)

        output = self._model(batch)
        if isinstance(output, dict):
            pred = output.get('inpainted')
            if pred is None:
                pred = output.get('prediction')
            if pred is None:
                pred = output.get('output')
            if pred is None:
                pred = output.get('image')
        else:
            pred = output

        if pred is None:
            raise RuntimeError('LaMa推理未返回有效结果')

        pred = pred.detach().float().cpu().clamp(0, 1)
        pred_img = pred[0].permute(1, 2, 0).numpy()
        pred_img = (pred_img * 255.0 + 0.5).astype(np.uint8)
        pred_img = pred_img[:h, :w]
        return cv2.cvtColor(pred_img, cv2.COLOR_RGB2BGR)

    def _inpaint_opencv(self, img_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
        radius = int(self.config.get('fallback_radius', 2))
        return cv2.inpaint(img_bgr, mask, radius, cv2.INPAINT_TELEA)

    def _blend_by_mask(self, original: np.ndarray, restored: np.ndarray, mask: np.ndarray) -> np.ndarray:
        if np.count_nonzero(mask) == 0:
            return original
        dilate_iter = int(self.config.get('blend_dilate_iter', 2))
        sigma = float(self.config.get('blend_sigma', 2.2))
        blend = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=dilate_iter)
        blend = cv2.GaussianBlur(blend, (0, 0), sigma)
        alpha = (blend.astype(np.float32) / 255.0)[:, :, None]
        out = restored.astype(np.float32) * alpha + original.astype(np.float32) * (1.0 - alpha)
        return np.clip(out, 0, 255).astype(np.uint8)

    def inpaint(
        self,
        img_bgr: np.ndarray,
        manual_mask: Optional[object] = None,
        require_lama: bool = False,
    ) -> Tuple[np.ndarray, str]:
        if manual_mask is None:
            mask = self._build_damage_mask(img_bgr)
            mask_mode = '自动掩码'
        else:
            m = manual_mask
            if not isinstance(m, np.ndarray):
                m = np.array(m)
            if m.ndim == 3:
                m = np.max(m, axis=2)
            mask = (m > 0).astype(np.uint8) * 255
            if mask.shape[:2] != img_bgr.shape[:2]:
                mask = cv2.resize(mask, (img_bgr.shape[1], img_bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
            mask_mode = '手工掩码'

        ratio = float((mask > 0).mean())
        min_ratio = float(self.config.get('min_mask_ratio', 0.001))
        if ratio < min_ratio:
            return img_bgr.copy(), f'{mask_mode}: 掩码面积过小，跳过修复'

        if self._lama_ready:
            try:
                restored = self._inpaint_lama(img_bgr, mask)
                fused = self._blend_by_mask(img_bgr, restored, mask)
                return fused, f'{mask_mode}: 使用真实LaMa完成修复'
            except Exception as exc:
                if require_lama:
                    raise
                restored = self._inpaint_opencv(img_bgr, mask)
                fused = self._blend_by_mask(img_bgr, restored, mask)
                return fused, f'{mask_mode}: LaMa失败后回退OpenCV ({exc})'

        if require_lama:
            raise RuntimeError(self._lama_error or 'LaMa不可用，且 require_lama=True')

        restored = self._inpaint_opencv(img_bgr, mask)
        fused = self._blend_by_mask(img_bgr, restored, mask)
        return fused, f'{mask_mode}: 使用OpenCV inpaint修复'
