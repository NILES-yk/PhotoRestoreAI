import os
import sys
import urllib.request
from typing import Optional

from config import MODEL_DIR, MODEL_URLS


def _progress_hook(count, block_size, total_size):
    percent = int(count * block_size * 100 / max(total_size, 1))
    percent = min(percent, 100)
    bar = '#' * (percent // 2) + '-' * (50 - percent // 2)
    sys.stdout.write(f'\r  [{bar}] {percent}%')
    sys.stdout.flush()
    if percent >= 100:
        print()


def download_file(url: str, save_path: str, force: bool = False) -> bool:
    if os.path.exists(save_path) and not force:
        print(f'  [已存在] {os.path.basename(save_path)}')
        return True

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    print(f'  下载: {url}')
    print(f'  保存至: {save_path}')
    try:
        urllib.request.urlretrieve(url, save_path, _progress_hook)
        print(f'  下载完成: {os.path.basename(save_path)}')
        return True
    except Exception as e:
        print(f'  下载失败: {e}')
        if os.path.exists(save_path):
            os.remove(save_path)
        return False


def download_models(model_names: Optional[list] = None, force: bool = False) -> dict:
    if model_names is None:
        model_names = list(MODEL_URLS.keys())

    results = {}
    print('=' * 60)
    print('模型权重下载')
    print('=' * 60)

    for name in model_names:
        if name not in MODEL_URLS:
            print(f'  [未知模型] {name}')
            continue
        url = MODEL_URLS[name]
        path = os.path.join(MODEL_DIR, f'{name}.pth')
        print(f'\n[{name}]')
        ok = download_file(url, path, force=force)
        results[name] = path if ok else None

    print('\n' + '=' * 60)
    success = sum(1 for v in results.values() if v)
    print(f'下载完成: {success}/{len(results)} 个模型')
    return results


def check_models(model_names: Optional[list] = None) -> dict:
    if model_names is None:
        model_names = list(MODEL_URLS.keys())

    status = {}
    for name in model_names:
        path = os.path.join(MODEL_DIR, f'{name}.pth')
        exists = os.path.exists(path)
        status[name] = exists
        icon = '✓' if exists else '✗'
        print(f'  {icon} {name}: {path}')
    return status


if __name__ == '__main__':
    download_models(['GPEN-BFR-512', 'RetinaFace-R50', 'ParseNet-latest'])
