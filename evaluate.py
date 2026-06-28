#!/usr/bin/env python

import os
import sys
import argparse
import cv2
import numpy as np
from PIL import Image

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from face_restoration import FaceRestorer


def psnr(img1: np.ndarray, img2: np.ndarray) -> float:
    mse = np.mean((img1.astype(float) - img2.astype(float)) ** 2)
    if mse == 0:
        return 100.0
    return 20 * np.log10(255.0 / np.sqrt(mse))


def ssim_channel(c1: np.ndarray, c2: np.ndarray) -> float:
    C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    c1f, c2f = c1.astype(float), c2.astype(float)
    mu1, mu2 = c1f.mean(), c2f.mean()
    s1 = np.var(c1f)
    s2 = np.var(c2f)
    s12 = np.cov(c1f.ravel(), c2f.ravel())[0, 1]
    num = (2 * mu1 * mu2 + C1) * (2 * s12 + C2)
    den = (mu1**2 + mu2**2 + C1) * (s1 + s2 + C2)
    return float(num / den)


def ssim(img1: np.ndarray, img2: np.ndarray) -> float:
    return np.mean([ssim_channel(img1[:, :, c], img2[:, :, c]) for c in range(3)])


def parse_args():
    p = argparse.ArgumentParser(description='修复质量评估')
    p.add_argument('--hq', required=True, help='高质量参考目录')
    p.add_argument('--lq', required=True, help='低质量输入目录')
    p.add_argument('--size', type=int, default=512, help='评估分辨率')
    return p.parse_args()


def main():
    args = parse_args()
    restorer = FaceRestorer()
    exts = ('.jpg', '.jpeg', '.png')

    hq_files = sorted(f for f in os.listdir(args.hq) if os.path.splitext(f)[1].lower() in exts)
    psnr_list, ssim_list = [], []

    for fname in hq_files:
        hq_path = os.path.join(args.hq, fname)
        lq_path = os.path.join(args.lq, fname)
        if not os.path.exists(lq_path):
            continue
        lq_pil = Image.open(lq_path).convert('RGB')
        restored, _ = restorer.restore(lq_pil)
        hq_arr = cv2.resize(cv2.imread(hq_path), (args.size, args.size))
        rest_arr = cv2.resize(np.array(restored)[:, :, ::-1], (args.size, args.size))
        psnr_list.append(psnr(hq_arr, rest_arr))
        ssim_list.append(ssim(hq_arr, rest_arr))
        print(f'  {fname}: PSNR={psnr_list[-1]:.2f}  SSIM={ssim_list[-1]:.4f}')

    if psnr_list:
        print(f'\n平均 PSNR : {np.mean(psnr_list):.2f} dB')
        print(f'平均 SSIM : {np.mean(ssim_list):.4f}')
    else:
        print('未找到配对图片')


if __name__ == '__main__':
    main()
