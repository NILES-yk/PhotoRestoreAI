import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from typing import List


class VGGPerceptualLoss(nn.Module):
    def __init__(self, layers: List[int] = None, device='cuda'):
        super().__init__()
        layers = layers or [3, 8, 15, 22]
        vgg = models.vgg16(weights=models.VGG16_Weights.DEFAULT).features
        self.slices = nn.ModuleList()
        prev = 0
        for l in layers:
            self.slices.append(nn.Sequential(*list(vgg.children())[prev:l+1]))
            prev = l + 1
        for p in self.parameters():
            p.requires_grad = False
        self.to(device)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        loss = 0.0
        x, y = pred, target
        for s in self.slices:
            x = s(x)
            y = s(y)
            loss = loss + F.l1_loss(x, y)
        return loss


class IDLoss(nn.Module):
    def __init__(self, device='cuda'):
        super().__init__()
        self.device = device
        self._model = None

    def _get_model(self):
        if self._model is None:
            try:
                from insightface.app import FaceAnalysis
                app = FaceAnalysis(providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
                app.prepare(ctx_id=0)
                self._model = app
            except Exception:
                self._model = 'unavailable'
        return self._model

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_f = pred.reshape(pred.shape[0], -1)
        target_f = target.reshape(target.shape[0], -1)
        cos_sim = F.cosine_similarity(pred_f, target_f)
        return (1 - cos_sim).mean()


class GANLoss(nn.Module):
    def __init__(self, loss_type: str = 'non_saturating'):
        super().__init__()
        self.loss_type = loss_type

    def g_loss(self, fake_pred: torch.Tensor) -> torch.Tensor:
        if self.loss_type == 'non_saturating':
            return F.softplus(-fake_pred).mean()
        return -fake_pred.mean()

    def d_loss(self, real_pred: torch.Tensor, fake_pred: torch.Tensor) -> torch.Tensor:
        if self.loss_type == 'non_saturating':
            return (F.softplus(-real_pred) + F.softplus(fake_pred)).mean()
        return (fake_pred - real_pred).mean()

    @staticmethod
    def r1_penalty(real_pred: torch.Tensor, real_img: torch.Tensor, weight: float = 10.0) -> torch.Tensor:
        grad = torch.autograd.grad(outputs=real_pred.sum(), inputs=real_img, create_graph=True)[0]
        return weight / 2 * grad.pow(2).reshape(grad.shape[0], -1).sum(1).mean()
