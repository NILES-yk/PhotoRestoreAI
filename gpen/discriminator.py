import math
import torch
import torch.nn as nn
from torch import Tensor

from .generator import EqualConv2d, EqualLinear, ScaledLeakyReLU


class ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv1 = EqualConv2d(in_ch, in_ch, 3, padding=1)
        self.conv2 = EqualConv2d(in_ch, out_ch, 3, padding=1)
        self.skip = EqualConv2d(in_ch, out_ch, 1, bias=False)
        self.act = ScaledLeakyReLU(0.2)
        self.pool = nn.AvgPool2d(2)

    def forward(self, x: Tensor) -> Tensor:
        out = self.act(self.conv1(x))
        out = self.pool(self.act(self.conv2(out)))
        skip = self.pool(self.skip(x))
        return (out + skip) / math.sqrt(2)


class MinibatchStdDev(nn.Module):
    def __init__(self, group_size: int = 4, num_features: int = 1):
        super().__init__()
        self.group_size = group_size
        self.num_features = num_features

    def forward(self, x: Tensor) -> Tensor:
        b, c, h, w = x.shape
        g = min(self.group_size, b)
        y = x.view(g, -1, self.num_features, c // self.num_features, h, w).float()
        y = y - y.mean(dim=0, keepdim=True)
        y = y.pow(2).mean(dim=0)
        y = y.add(1e-8).sqrt().mean(dim=(1, 2, 3), keepdim=True)
        y = y.repeat(g, 1, h, w).to(x.dtype)
        return torch.cat([x, y], dim=1)


class FullDiscriminator(nn.Module):
    def __init__(self, resolution: int = 512, channel_multiplier: int = 2, narrow: float = 1.0):
        super().__init__()

        channels = {
            4: int(512 * narrow),
            8: int(512 * narrow),
            16: int(512 * narrow),
            32: int(512 * narrow),
            64: int(256 * channel_multiplier),
            128: int(128 * channel_multiplier),
            256: int(64 * channel_multiplier),
            512: int(32 * channel_multiplier),
            1024: int(16 * channel_multiplier),
        }

        log_res = int(math.log2(resolution))

        self.from_rgb = nn.Sequential(
            EqualConv2d(3, channels[resolution], 1),
            ScaledLeakyReLU(0.2),
        )

        self.blocks = nn.ModuleList()
        in_ch = channels[resolution]
        cur = resolution
        for _ in range(log_res - 2):
            out_ch = channels[cur // 2]
            self.blocks.append(ResBlock(in_ch, out_ch))
            in_ch = out_ch
            cur //= 2

        self.final_block = nn.Sequential(
            MinibatchStdDev(),
            EqualConv2d(channels[4] + 1, channels[4], 3, padding=1),
            ScaledLeakyReLU(0.2),
            EqualConv2d(channels[4], channels[4], 4),
            ScaledLeakyReLU(0.2),
        )
        self.final_linear = nn.Sequential(
            EqualLinear(channels[4], channels[4]),
            nn.LeakyReLU(0.2, inplace=True),
            EqualLinear(channels[4], 1),
        )

    def forward(self, x: Tensor) -> Tensor:
        h = self.from_rgb(x)
        for block in self.blocks:
            h = block(h)
        h = self.final_block(h)
        h = h.view(h.shape[0], -1)
        return self.final_linear(h)
