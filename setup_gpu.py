import subprocess
import sys

REQUIRED_PACKAGES = [
    'numpy==1.26.4',
    'opencv-python>=4.8.0',
    'Pillow>=10.0.0,<11.0',
    'scipy>=1.10.0',
    'insightface>=0.7.3',
    'onnxruntime-gpu',
    'tqdm>=4.65.0',
    'requests>=2.31.0',
    'markupsafe~=2.0',
    'huggingface_hub==0.23.4',
]


def install_dependencies() -> None:
    for pkg in REQUIRED_PACKAGES:
        print(f'Installing {pkg}...')
        ret = subprocess.run(
            [sys.executable, '-m', 'pip', 'install', pkg, '--quiet'],
            capture_output=True,
            text=True,
        )
        if ret.returncode == 0:
            print('  OK')
        else:
            print(f'  WARN: {ret.stderr[-200:]}')


def verify_runtime() -> None:
    print('\nVerifying runtime...')

    try:
        import torch

        print(f'torch: {torch.__version__}')
        print(f'CUDA available: {torch.cuda.is_available()}')
        if torch.cuda.is_available():
            print(f'GPU: {torch.cuda.get_device_name(0)}')
            vram_mb = torch.cuda.get_device_properties(0).total_memory // 1024**2
            print(f'VRAM: {vram_mb} MB')
    except Exception as exc:
        print(f'torch error: {exc}')

    try:
        import cv2

        print(f'cv2: {cv2.__version__}')
    except Exception:
        print('cv2: MISSING')

    try:
        import insightface

        print(f'insightface: {insightface.__version__}')
    except Exception:
        print('insightface: MISSING')

    try:
        import numpy as np

        print(f'numpy: {np.__version__}')
    except Exception:
        print('numpy: MISSING')


if __name__ == '__main__':
    install_dependencies()
    verify_runtime()
    print('\nEnvironment check complete. Start service with: python app.py')
