import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_DIR = os.path.join(BASE_DIR, 'models', 'weights')

GPEN_MODEL_PATH = os.path.join(MODEL_DIR, 'GPEN-BFR-512.pth')
GFPGAN_MODEL_PATH = os.path.join(MODEL_DIR, 'GFPGANv1.4.pth')
REALESRGAN_X4_MODEL_PATH = os.path.join(MODEL_DIR, 'RealESRGAN_x4plus.pth')
RETINAFACE_MODEL_PATH = os.path.join(MODEL_DIR, 'RetinaFace-R50.pth')
FACE_PARSE_MODEL_PATH = os.path.join(MODEL_DIR, 'ParseNet-latest.pth')

LAMA_MODEL_DIR = os.path.join(MODEL_DIR, 'lama', 'big-lama')
LAMA_CONFIG_PATH = os.path.join(LAMA_MODEL_DIR, 'config.yaml')
LAMA_CHECKPOINT_PATH = os.path.join(LAMA_MODEL_DIR, 'models', 'best.ckpt')

RESULT_DIR = os.path.join(BASE_DIR, 'results')

DATA_DIR = os.path.join(BASE_DIR, 'data')
TRAIN_DATA_DIR = os.path.join(DATA_DIR, 'train')
VAL_DATA_DIR = os.path.join(DATA_DIR, 'val')
TEST_DATA_DIR = os.path.join(DATA_DIR, 'test')

HQ_DIR = os.path.join(TRAIN_DATA_DIR, 'HQ_images')
LQ_DIR = os.path.join(TRAIN_DATA_DIR, 'LQ')

GPEN_CONFIG = {
    'resolution': 512,
    'style_dim': 512,
    'n_mlp': 8,
    'channel_multiplier': 2,
    'narrow': 1.0,
    'device': 'cuda',
}

DETECTION_CONFIG = {
    'conf_threshold': 0.5,
    'nms_threshold': 0.4,
    'input_size': -1,
    'aligned_size': 512,
    'face_factor': 0.6,
}

TRAIN_CONFIG = {
    'batch_size': 4,
    'num_workers': 4,
    'lr_g': 2e-3,
    'lr_d': 2e-3,
    'total_iter': 800000,
    'save_freq': 10000,
    'log_freq': 100,
    'val_freq': 5000,
    'lambda_adv': 0.1,
    'lambda_l1': 1.0,
    'lambda_per': 1.0,
    'lambda_fm': 1.0,
    'lambda_id': 1.0,
}

DEGRADATION_CONFIG = {
    'blur_kernel_range': (3, 11),
    'noise_range': (0, 30),
    'jpeg_range': (30, 95),
    'downsample_range': (0.25, 1.0),
    'add_scratches': True,
    'add_grain': True,
    'grayscale_prob': 0.5,
    'fading_prob': 0.5,
}

LAMA_CONFIG = {
    'enabled': True,
    'model_dir': LAMA_MODEL_DIR,
    'config_path': LAMA_CONFIG_PATH,
    'checkpoint_path': LAMA_CHECKPOINT_PATH,
    'min_mask_ratio': 0.001,
    'max_mask_ratio': 0.36,
    'pad_mod': 8,
    'fallback_radius': 2,
    'blend_dilate_iter': 2,
    'blend_sigma': 2.2,
}

APP_CONFIG = {
    'server_name': '127.0.0.1',
    'server_port': 8080,
    'share': False,
    'max_file_size': 20,
    'title': '老照片修复系统 | PhotoRestoreAI',
}

MODEL_URLS = {
    'GPEN-BFR-512': 'https://public-vigen-video.oss-cn-shanghai.aliyuncs.com/robin/models/GPEN-BFR-512.pth',
    'GPEN-BFR-256': 'https://public-vigen-video.oss-cn-shanghai.aliyuncs.com/robin/models/GPEN-BFR-256.pth',
    'RetinaFace-R50': 'https://public-vigen-video.oss-cn-shanghai.aliyuncs.com/robin/models/RetinaFace-R50.pth',
    'ParseNet-latest': 'https://public-vigen-video.oss-cn-shanghai.aliyuncs.com/robin/models/ParseNet-latest.pth',
    'GPEN-BFR-512-D': 'https://public-vigen-video.oss-cn-shanghai.aliyuncs.com/robin/models/GPEN-BFR-512-D.pth',
    'GFPGANv1.4': '',
    'RealESRGAN_x4plus': '',
}
