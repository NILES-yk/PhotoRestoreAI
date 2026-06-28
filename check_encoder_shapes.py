import sys
import torch
sys.path.insert(0, r'd:\desktop\many homework\毕设\PhotoRestoreAI')
from gpen.generator import FullGenerator
m = FullGenerator().cuda().eval()
x = torch.zeros(1, 3, 512, 512, device='cuda')
with torch.no_grad():
    for i in range(8):
        x = getattr(m, f'ecd{i}')(x)
        print(i, tuple(x.shape))
