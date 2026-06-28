#!/usr/bin/env python

import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from utils.download import download_models, check_models

if __name__ == '__main__':
    print('\n=== 老照片修复系统 — 模型下载工具 ===')
    print('\n当前模型状态:')
    check_models()
    print()
    download_models(['GPEN-BFR-512', 'RetinaFace-R50', 'ParseNet-latest'])
    print('\nLaMa 模型准备：')
    print('  运行: python download_lama_model.py')
    print('  若脚本自动下载失败，请手动下载 big-lama.zip 后解压到 models/weights/lama/big-lama/')
    print('  目录中应包含 config.yaml 和 models/best.ckpt')
    print('  缺少 LaMa 时系统会自动回退 OpenCV inpaint')
    print('\n下载完成，可运行: python app.py 启动系统')
