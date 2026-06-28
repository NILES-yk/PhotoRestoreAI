import os
import cv2
import numpy as np
import torch

from .generator import FullGenerator


class GPENModel:
    def __init__(self,
                 model_path: str,
                 resolution: int = 512,
                 style_dim: int = 512,
                 n_mlp: int = 8,
                 channel_multiplier: int = 2,
                 narrow: float = 1.0,
                 device: str = 'cuda'):
        self.resolution = resolution
        self.device = torch.device(device if torch.cuda.is_available() and device == 'cuda' else 'cpu')
        print(f'[GPEN] 设备: {self.device}, 分辨率: {resolution}')

        self.model = FullGenerator(
            resolution=resolution,
            style_dim=style_dim,
            n_mlp=n_mlp,
            channel_multiplier=channel_multiplier,
            narrow=narrow,
            device=str(self.device),
        ).to(self.device)

        self._load_weights(model_path)
        self.model.eval()

    def _load_weights(self, model_path: str):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f'[GPEN] 权重不存在: {model_path}')
        print(f'[GPEN] 加载权重: {model_path}')
        ckpt = torch.load(model_path, map_location=self.device, weights_only=False)
        if isinstance(ckpt, dict) and any(k.startswith(('generator.', 'ecd', 'final_linear')) for k in ckpt):
            state = ckpt
        elif isinstance(ckpt, dict):
            state = (ckpt.get('g_ema') or ckpt.get('g') or ckpt.get('model') or ckpt.get('state_dict') or ckpt)
        else:
            state = ckpt

        result = self.model.load_state_dict(state, strict=False)
        missing = [k for k in result.missing_keys if 'noise' not in k and 'upsample' not in k]
        if missing:
            print(f'[GPEN] 缺失 {len(missing)} 个 key (前5个):')
            for k in missing[:5]:
                print(f'  {k}')
        if result.unexpected_keys:
            print(f'[GPEN] 多余 {len(result.unexpected_keys)} 个 key')
        if len(missing) > 20 or len(result.unexpected_keys) > 20:
            raise RuntimeError(
                f'GPEN权重与当前网络结构不匹配: missing={len(missing)}, unexpected={len(result.unexpected_keys)}'
            )
        print('[GPEN] 权重加载完成')

    def _preprocess(self, img_bgr: np.ndarray) -> torch.Tensor:
        img = cv2.resize(img_bgr, (self.resolution, self.resolution), interpolation=cv2.INTER_LINEAR)
        img = img[:, :, ::-1].astype(np.float32) / 127.5 - 1.0
        tensor = torch.from_numpy(img.transpose(2, 0, 1)).unsqueeze(0)
        return tensor.to(self.device)

    @staticmethod
    def _postprocess(tensor: torch.Tensor) -> np.ndarray:
        img = tensor.squeeze(0).detach().cpu().float()
        img = (img.clamp(-1, 1) + 1) * 127.5
        img = img.permute(1, 2, 0).numpy().astype(np.uint8)
        return img[:, :, ::-1]

    @torch.no_grad()
    def restore(self, face_bgr: np.ndarray) -> np.ndarray:
        ori_h, ori_w = face_bgr.shape[:2]
        inp = self._preprocess(face_bgr)
        out = self.model(inp)
        restored = self._postprocess(out)
        if restored.shape[:2] != (ori_h, ori_w):
            restored = cv2.resize(restored, (ori_w, ori_h), interpolation=cv2.INTER_LINEAR)
        return restored

    @torch.no_grad()
    def restore_batch(self, faces_bgr: list) -> list:
        return [self.restore(f) for f in faces_bgr]
