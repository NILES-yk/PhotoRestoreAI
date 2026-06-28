import os
import sys
from pathlib import Path
import io

DATA_DIR = 'data/train/HQ/data'
OUT_DIR = 'data/train/HQ_images'
os.makedirs(OUT_DIR, exist_ok=True)

try:
    import pandas as pd
except ImportError:
    os.system('D:\\Python\\Python39\\python.exe -m pip install pandas pyarrow')
    import pandas as pd

from PIL import Image

parquet_files = sorted(Path(DATA_DIR).glob('*.parquet'))
print('Found {} parquet files'.format(len(parquet_files)))

total = 0
for pf in parquet_files:
    print('Processing: {}'.format(pf.name))
    df = pd.read_parquet(pf)
    print('  Columns: {}, Rows: {}'.format(list(df.columns), len(df)))

    img_col = None
    for col in df.columns:
        if any(k in col.lower() for k in ['image', 'img', 'pixel', 'photo']):
            img_col = col
            break
    if img_col is None:
        img_col = df.columns[0]
    print('  Using column: {}'.format(img_col))

    for idx, row in df.iterrows():
        try:
            val = row[img_col]
            if isinstance(val, dict) and 'bytes' in val:
                img = Image.open(io.BytesIO(val['bytes'])).convert('RGB')
            elif isinstance(val, bytes):
                img = Image.open(io.BytesIO(val)).convert('RGB')
            else:
                continue
            img = img.resize((512, 512), Image.LANCZOS)
            out_path = os.path.join(OUT_DIR, '{:06d}.png'.format(total))
            img.save(out_path)
            total += 1
            if total % 200 == 0:
                print('  Converted {} images...'.format(total))
        except Exception:
            pass

print('\nDone! Total {} images saved to: {}'.format(total, os.path.abspath(OUT_DIR)))
print('Update HQ_DIR in config.py to:', os.path.abspath(OUT_DIR))
