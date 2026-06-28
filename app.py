import os
import sys
import uuid
from datetime import datetime

import cv2
import gradio as gr
import numpy as np
from gradio_client import utils as client_utils
from PIL import Image

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from config import APP_CONFIG, RESULT_DIR, LAMA_MODEL_DIR
from face_restoration import FaceRestorer

_orig_json_schema_to_python_type = client_utils._json_schema_to_python_type


def _safe_json_schema_to_python_type(schema, defs=None):
    if isinstance(schema, bool):
        return 'Any'
    return _orig_json_schema_to_python_type(schema, defs)


client_utils._json_schema_to_python_type = _safe_json_schema_to_python_type

os.makedirs(RESULT_DIR, exist_ok=True)

_restorer = None


def get_restorer():
    global _restorer
    if _restorer is None:
        _restorer = FaceRestorer()
    return _restorer


def check_model_status():
    lama_ok = os.path.isdir(LAMA_MODEL_DIR)
    if lama_ok:
        return '模型目录已就绪'
    return '模型目录缺失'


def get_runtime_status():
    restorer = get_restorer()
    ready, error = restorer.inpainter.is_lama_ready()
    if ready:
        return '真实 LaMa 已加载'
    if error:
        return '真实 LaMa 未加载'
    return '真实 LaMa 尚未初始化'


def save_results(original, restored, log):
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    uid = str(uuid.uuid4())[:8]
    orig_path = os.path.join(RESULT_DIR, f'original_{ts}_{uid}.png')
    restored_path = os.path.join(RESULT_DIR, f'restored_{ts}_{uid}.png')
    log_path = os.path.join(RESULT_DIR, f'log_{ts}_{uid}.txt')
    original.save(orig_path)
    restored.save(restored_path)
    with open(log_path, 'w', encoding='utf-8') as f:
        f.write(f'时间: {datetime.now()}\n')
        f.write(f'原图: {orig_path}\n')
        f.write(f'修复: {restored_path}\n\n')
        f.write(log)
    return orig_path, restored_path, log_path


def extract_manual_mask(editor_value):
    if editor_value is None or not isinstance(editor_value, dict):
        return None

    background = editor_value.get('background')
    composite = editor_value.get('composite')

    if isinstance(background, np.ndarray) and isinstance(composite, np.ndarray):
        if background.ndim == 3 and composite.ndim == 3 and background.shape == composite.shape:
            diff = np.abs(composite.astype(np.int16) - background.astype(np.int16))
            mask = (np.max(diff, axis=2) > 10).astype(np.uint8) * 255
            if np.count_nonzero(mask) > 0:
                return mask

    layers = editor_value.get('layers') or []
    if layers:
        layer = layers[-1]
        if isinstance(layer, np.ndarray):
            base_h = background.shape[0] if isinstance(background, np.ndarray) else None
            base_w = background.shape[1] if isinstance(background, np.ndarray) else None

            if layer.ndim == 3 and layer.shape[2] == 4:
                m = layer[:, :, 3]
            elif layer.ndim == 3:
                m = np.max(layer, axis=2)
            else:
                m = layer

            m = (m > 0).astype(np.uint8) * 255
            if base_h is not None and base_w is not None and m.shape[:2] != (base_h, base_w):
                m = cv2.resize(m, (base_w, base_h), interpolation=cv2.INTER_NEAREST)
            return m

    return None


def process_image(editor_value, use_auto_mask):
    if editor_value is None:
        return None, None, '请先上传图片'

    if isinstance(editor_value, dict):
        input_image = editor_value.get('background')
    else:
        input_image = editor_value

    if input_image is None:
        return None, None, '请先上传图片'

    if isinstance(input_image, np.ndarray):
        input_image = Image.fromarray(input_image.astype(np.uint8))

    manual_mask = None if use_auto_mask else extract_manual_mask(editor_value)
    if not use_auto_mask and manual_mask is None:
        return input_image, None, '请先在左侧图片上涂抹破损区域'

    restorer = get_restorer()
    restored, log = restorer.restore(
        input_image,
        use_lama=True,
        manual_mask=manual_mask,
        require_lama=True,
    )
    save_results(input_image, restored, log)
    return input_image, restored, log


def create_ui():
    css = """
    .gradio-container {
        background: #0b1220;
    }
    .main-wrap {
        max-width: 1320px;
        margin: 0 auto;
    }
    .card {
        border: 1px solid #25324a !important;
        border-radius: 12px !important;
        background: #111a2c !important;
        padding: 12px !important;
        box-shadow: 0 6px 20px rgba(0, 0, 0, 0.18);
    }
    .io-row {
        gap: 14px !important;
        align-items: stretch !important;
    }
    .input-editor, .input-editor .image-container {
        aspect-ratio: 1 / 1 !important;
        width: 100% !important;
    }
    .input-editor .image-container img,
    .input-editor canvas {
        object-fit: contain !important;
    }
    .title-main {
        font-size: 30px;
        font-weight: 700;
        color: #eef2ff;
        margin-bottom: 6px;
        letter-spacing: 0.2px;
    }
    .status-line {
        display: inline-block;
        padding: 6px 10px;
        border: 1px solid #2a3c62;
        border-radius: 8px;
        background: #0e1730;
        color: #c8d2ea;
        font-size: 13px;
        margin-bottom: 10px;
    }
    .run-btn {
        background: #5f7dff !important;
        color: #ffffff !important;
        border: 1px solid #6f8aff !important;
    }
    .run-btn:hover {
        background: #6a86ff !important;
    }
    """

    with gr.Blocks(title=APP_CONFIG['title'], css=css) as demo:
        with gr.Column(elem_classes=['main-wrap']):
            gr.HTML('<div class="title-main">老照片破损修复</div>')
            gr.HTML(f'<div class="status-line">{check_model_status()} | {get_runtime_status()}</div>')

            with gr.Row(equal_height=True, elem_classes=['io-row']):
                with gr.Column(scale=4, elem_classes=['card']):
                    gr.Markdown('### 输入')
                    editor = gr.ImageEditor(
                        label='待修复图片',
                        type='numpy',
                        height=520,
                        width=520,
                        elem_classes=['input-editor'],
                        brush=gr.Brush(colors=['#ffffff'], color_mode='fixed', default_size=20),
                    )
                    with gr.Row():
                        use_auto_mask = gr.Checkbox(value=True, label='自动检测')
                    run_btn = gr.Button('开始修复', variant='primary', elem_classes=['run-btn'])

                with gr.Column(scale=8, elem_classes=['card']):
                    gr.Markdown('### 输出')
                    with gr.Row():
                        original_view = gr.Image(label='原图', height=300)
                        result_view = gr.Image(label='结果', height=300)
                    log_box = gr.Textbox(label='日志', lines=8)

        run_btn.click(
            fn=process_image,
            inputs=[editor, use_auto_mask],
            outputs=[original_view, result_view, log_box],
        )

    return demo


if __name__ == '__main__':
    demo = create_ui()
    demo.launch(
        server_name=APP_CONFIG['server_name'],
        server_port=APP_CONFIG['server_port'],
        share=APP_CONFIG['share'],
    )
