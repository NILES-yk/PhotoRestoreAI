import sys
import time
import numpy as np

sys.path.insert(0, r'd:\desktop\many homework\毕设\PhotoRestoreAI')
from gpen.gpen_model import GPENModel
from config import GPEN_MODEL_PATH

model = GPENModel(GPEN_MODEL_PATH, device='cuda')
img = np.full((512, 512, 3), 128, dtype=np.uint8)
t0 = time.time()
out = model.restore(img)
print('shape=', out.shape)
print('dtype=', out.dtype)
print('minmax=', int(out.min()), int(out.max()))
print('mean_std=', float(out.mean()), float(out.std()))
print('time=', time.time() - t0)
