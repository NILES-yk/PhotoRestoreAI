#!/usr/bin/env python3
import os
import shutil
import sys
import urllib.request
import zipfile
from typing import List

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LAMA_ROOT = os.path.join(BASE_DIR, 'models', 'weights', 'lama')
TARGET_DIR = os.path.join(LAMA_ROOT, 'big-lama')
ARCHIVE_PATH = os.path.join(LAMA_ROOT, 'big-lama.zip')

LAMA_URLS: List[str] = [
    'https://disk.yandex.ru/d/ouP6l8VJ0HpMZg',
    'https://disk.yandex.ru/d/ouP6l8VJ0HpMZg?download=1',
]


def _progress_hook(count, block_size, total_size):
    percent = int(count * block_size * 100 / max(total_size, 1))
    percent = min(percent, 100)
    bar = '#' * (percent // 2) + '-' * (50 - percent // 2)
    sys.stdout.write(f'\r  [{bar}] {percent}%')
    sys.stdout.flush()
    if percent >= 100:
        print()


def _download_file(url: str, save_path: str) -> bool:
    print(f'  下载: {url}')
    try:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        urllib.request.urlretrieve(url, save_path, _progress_hook)
        print(f'  已保存到: {save_path}')
        return True
    except Exception as exc:
        print(f'  下载失败: {exc}')
        if os.path.exists(save_path):
            os.remove(save_path)
        return False


def _is_lama_ready() -> bool:
    return os.path.isfile(os.path.join(TARGET_DIR, 'config.yaml')) and os.path.isfile(os.path.join(TARGET_DIR, 'models', 'best.ckpt'))


def ensure_lama_model_ready() -> bool:
    if _is_lama_ready():
        print('[LaMa] 已检测到完整模型目录:', TARGET_DIR)
        return True

    print('[LaMa] 开始准备 big-lama 权重...')
    os.makedirs(LAMA_ROOT, exist_ok=True)

    archive_downloaded = False
    for url in LAMA_URLS:
        if _download_file(url, ARCHIVE_PATH):
            archive_downloaded = True
            break

    if not archive_downloaded:
        print('[LaMa] 自动下载失败。请手动下载 big-lama.zip 后，解压到:')
        print(f'  {TARGET_DIR}')
        print('  并确保目录中包含:')
        print('    - config.yaml')
        print('    - models/best.ckpt')
        return False

    print('[LaMa] 开始解压...')
    with zipfile.ZipFile(ARCHIVE_PATH, 'r') as zf:
        zf.extractall(LAMA_ROOT)

    if os.path.exists(os.path.join(LAMA_ROOT, 'big-lama')) and not os.path.exists(TARGET_DIR):
        shutil.move(os.path.join(LAMA_ROOT, 'big-lama'), TARGET_DIR)

    if os.path.exists(ARCHIVE_PATH):
        os.remove(ARCHIVE_PATH)

    if _is_lama_ready():
        print('[LaMa] 准备完成。')
        return True

    print('[LaMa] 解压后仍未找到预期文件。请检查以下路径:')
    print(f'  {TARGET_DIR}')
    return False


if __name__ == '__main__':
    ok = ensure_lama_model_ready()
    sys.exit(0 if ok else 1)
