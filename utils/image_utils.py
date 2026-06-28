import cv2
import numpy as np
import random
from typing import Tuple
from PIL import Image


def pil2cv(img: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def cv2pil(img: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))


def img2tensor(img_bgr: np.ndarray, device=None):
    import torch
    if device is None:
        device = torch.device('cpu')
    img = img_bgr[:, :, ::-1].astype(np.float32) / 127.5 - 1.0
    tensor = torch.from_numpy(img.transpose(2, 0, 1)).unsqueeze(0)
    return tensor.to(device)


def tensor2img(tensor) -> np.ndarray:
    img = tensor.squeeze(0).detach().cpu().float()
    img = (img.clamp(-1, 1) + 1) * 127.5
    img = img.permute(1, 2, 0).numpy().astype(np.uint8)
    return img[:, :, ::-1]


def apply_degradation(img: np.ndarray,
                      blur_ksize: Tuple[int, int] = (3, 9),
                      noise_range: Tuple[float, float] = (0, 25),
                      jpeg_range: Tuple[int, int] = (30, 95),
                      downsample_range: Tuple[float, float] = (0.3, 1.0),
                      grayscale_prob: float = 0.3,
                      fading_prob: float = 0.3) -> np.ndarray:
    img = img.copy().astype(np.float32)

    if random.random() < 0.8:
        scale = random.uniform(*downsample_range)
        h, w = img.shape[:2]
        lq = cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_LINEAR)
        img = cv2.resize(lq, (w, h), interpolation=cv2.INTER_LINEAR)

    if random.random() < 0.7:
        ksize = random.choice(range(blur_ksize[0], blur_ksize[1] + 1, 2))
        img = cv2.GaussianBlur(img, (ksize, ksize), 0)

    if random.random() < 0.7:
        sigma = random.uniform(*noise_range)
        noise = np.random.randn(*img.shape).astype(np.float32) * sigma
        img = np.clip(img + noise, 0, 255)

    if random.random() < 0.8:
        quality = random.randint(*jpeg_range)
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
        _, enc = cv2.imencode('.jpg', img.astype(np.uint8), encode_param)
        img = cv2.imdecode(enc, 1).astype(np.float32)

    if random.random() < grayscale_prob:
        gray = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_BGR2GRAY)
        img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR).astype(np.float32)

    if random.random() < fading_prob:
        img = color_fade(img)

    return img.astype(np.uint8)


def color_fade(img: np.ndarray, strength: float = None) -> np.ndarray:
    img = img.astype(np.float32)
    s = strength if strength is not None else random.uniform(0.3, 0.8)
    hsv = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] *= (1 - s)
    img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)
    yellow = np.array([20, 40, 60], dtype=np.float32)
    img = img + yellow * s * 0.5
    return np.clip(img, 0, 255)


def add_film_grain(img: np.ndarray, intensity: float = 0.04) -> np.ndarray:
    img = img.astype(np.float32)
    grain = np.random.randn(*img.shape).astype(np.float32)
    img = img + grain * 255 * intensity
    return np.clip(img, 0, 255).astype(np.uint8)


def add_scratches(img: np.ndarray, num_scratches: int = None) -> np.ndarray:
    img = img.copy()
    h, w = img.shape[:2]
    n = num_scratches if num_scratches is not None else random.randint(1, 5)
    for _ in range(n):
        x1 = random.randint(0, w - 1)
        y1 = random.randint(0, h // 3)
        x2 = x1 + random.randint(-10, 10)
        y2 = random.randint(2 * h // 3, h - 1)
        color = random.randint(200, 255)
        thick = random.choice([1, 1, 1, 2])
        cv2.line(img, (x1, y1), (x2, y2), (color, color, color), thick)
    return img
