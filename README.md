# PhotoRestoreAI

这是一个基于 LaMa 的老照片修复系统。

## 1. 环境准备

推荐使用 Python 3.10/3.11。

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## 2. 下载模型权重

### 2.1 下载主模型权重

```bash
python download_models.py
```

### 2.2 下载 LaMa 权重

```bash
python download_lama_model.py
```

脚本会尝试自动下载并解压 LaMa 模型到以下目录：

```text
models/weights/lama/big-lama/
```

解压后应包含：

- config.yaml
- models/best.ckpt

如果自动下载失败，请手动下载 big-lama.zip，并解压到上面的目录。

## 3. 启动应用

```bash
python app.py
```

## 4. 说明

- 缺少 LaMa 权重时，系统会自动回退到 OpenCV inpainting。
- 如果你希望强制使用 LaMa，请确保权重文件已正确放置。
