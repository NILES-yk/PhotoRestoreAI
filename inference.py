#!/usr/bin/env python

import os
import sys
import argparse
import time
from PIL import Image

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from face_restoration import FaceRestorer


def parse_args():
    p = argparse.ArgumentParser(description='老照片批量修复')
    p.add_argument('--input', '-i', required=True, help='输入目录或单张图片路径')
    p.add_argument('--output', '-o', default='results', help='输出目录（默认: results/）')
    p.add_argument('--suffix', '-s', default='_restored', help='输出文件名后缀（默认: _restored）')
    return p.parse_args()


def collect_images(path: str):
    exts = ('.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tiff')
    if os.path.isfile(path):
        return [path]
    return sorted(
        os.path.join(path, f)
        for f in os.listdir(path)
        if os.path.splitext(f)[1].lower() in exts
    )


def main():
    args = parse_args()
    os.makedirs(args.output, exist_ok=True)

    paths = collect_images(args.input)
    if not paths:
        print(f'[错误] 未找到图片: {args.input}')
        sys.exit(1)

    print(f'[推理] 共 {len(paths)} 张图片，输出目录: {args.output}')
    restorer = FaceRestorer()
    total_t = 0.0

    for idx, path in enumerate(paths):
        stem = os.path.splitext(os.path.basename(path))[0]
        out_path = os.path.join(args.output, f'{stem}{args.suffix}.png')
        print(f'  [{idx+1}/{len(paths)}] {os.path.basename(path)} -> {os.path.basename(out_path)}')
        try:
            pil_img = Image.open(path).convert('RGB')
            t0 = time.time()
            restored, log = restorer.restore(pil_img)
            elapsed = time.time() - t0
            total_t += elapsed
            restored.save(out_path)
            print(f'    完成 ({elapsed:.2f}s)')
        except Exception as e:
            print(f'    [错误] {e}')

    print(f'\n全部完成，平均耗时 {total_t/max(len(paths),1):.2f}s/张')


if __name__ == '__main__':
    main()
