#!/usr/bin/env python

import os
import sys
import argparse
import cv2

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from face_detection import FaceDetector
from utils.face_align import FaceAligner


def parse_args():
    p = argparse.ArgumentParser(description='数据集准备：批量人脸裁剪对齐')
    p.add_argument('--input', '-i', required=True, help='原始图片目录')
    p.add_argument('--output', '-o', required=True, help='输出目录')
    p.add_argument('--size', type=int, default=512, help='输出分辨率')
    p.add_argument('--conf', type=float, default=0.9, help='检测置信度阈值')
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output, exist_ok=True)

    detector = FaceDetector(conf_threshold=args.conf)
    aligner = FaceAligner(resolution=args.size)

    exts = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
    files = [
        os.path.join(args.input, f)
        for f in sorted(os.listdir(args.input))
        if os.path.splitext(f)[1].lower() in exts
    ]
    print(f'[准备数据] 共 {len(files)} 张图片')

    saved = 0
    for idx, path in enumerate(files):
        img = cv2.imread(path)
        if img is None:
            continue
        faces = detector.detect(img)
        for fi, face in enumerate(faces):
            lm = face.get('landmarks')
            if lm is None:
                continue
            aligned, _ = aligner.align(img, lm)
            stem = os.path.splitext(os.path.basename(path))[0]
            outname = f'{stem}_{fi:02d}.png'
            cv2.imwrite(os.path.join(args.output, outname), aligned)
            saved += 1
        if (idx + 1) % 100 == 0:
            print(f'  处理 {idx+1}/{len(files)}，已保存 {saved} 张人脸')

    print(f'\n完成！共保存 {saved} 张对齐人脸到: {args.output}')


if __name__ == '__main__':
    main()
