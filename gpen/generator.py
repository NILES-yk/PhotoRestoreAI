import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class PixelNorm(nn.Module):
    def forward(self, x):
        return x * torch.rsqrt(torch.mean(x * x, dim=1, keepdim=True) + 1e-8)


def make_kernel(k):
    k = torch.tensor(k, dtype=torch.float32)
    if k.ndim == 1:
        k = k[None, :] * k[:, None]
    return k / k.sum()


class EqualConv2d(nn.Module):
    def __init__(self, in_channel, out_channel, kernel_size, stride=1, padding=0, bias=True):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_channel, in_channel, kernel_size, kernel_size))
        self.scale = 1 / math.sqrt(in_channel * kernel_size ** 2)
        self.stride = stride
        self.padding = padding
        self.bias = nn.Parameter(torch.zeros(out_channel)) if bias else None

    def forward(self, input):
        return F.conv2d(input, self.weight * self.scale, bias=self.bias, stride=self.stride, padding=self.padding)


class EqualLinear(nn.Module):
    def __init__(self, in_dim, out_dim, bias=True, bias_init=0, lr_mul=1, activation=None):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_dim, in_dim).div_(lr_mul))
        self.bias = nn.Parameter(torch.zeros(out_dim).fill_(bias_init)) if bias else None
        self.activation = activation
        self.scale = (1 / math.sqrt(in_dim)) * lr_mul
        self.lr_mul = lr_mul

    def forward(self, input):
        if self.activation:
            out = F.linear(input, self.weight * self.scale)
            out = F.leaky_relu(out + self.bias * self.lr_mul, 0.2) * math.sqrt(2)
        else:
            out = F.linear(input, self.weight * self.scale, bias=self.bias * self.lr_mul if self.bias is not None else None)
        return out


class FusedLeakyReLU(nn.Module):
    def __init__(self, channel, negative_slope=0.2, scale=math.sqrt(2)):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(channel))
        self.negative_slope = negative_slope
        self.scale = scale

    def forward(self, input):
        if input.ndim == 2:
            bias = self.bias.view(1, -1)
        else:
            bias = self.bias.view(1, -1, 1, 1)
        return F.leaky_relu(input + bias, self.negative_slope) * self.scale


class ScaledLeakyReLU(nn.Module):
    def __init__(self, negative_slope=0.2):
        super().__init__()
        self.negative_slope = negative_slope

    def forward(self, input):
        return F.leaky_relu(input, self.negative_slope) * math.sqrt(2)


class Blur(nn.Module):
    def __init__(self, kernel, pad, upsample_factor=1):
        super().__init__()
        kernel = make_kernel(kernel)
        if upsample_factor > 1:
            kernel = kernel * (upsample_factor ** 2)
        self.register_buffer('kernel', kernel)
        self.pad = pad

    def forward(self, input):
        return upfirdn2d(input, self.kernel, pad=self.pad)


def upfirdn2d(input, kernel, up=1, down=1, pad=(0, 0)):
    b, c, h, w = input.shape
    if up > 1:
        out = input.reshape(b, c, h, 1, w, 1)
        out = F.pad(out, (0, up - 1, 0, 0, 0, up - 1, 0, 0))
        out = out.reshape(b, c, h * up, w * up)
    else:
        out = input

    pad_x0, pad_x1 = pad
    pad_y0, pad_y1 = pad
    out = F.pad(out, (max(pad_x0, 0), max(pad_x1, 0), max(pad_y0, 0), max(pad_y1, 0)))
    if pad_x0 < 0:
        out = out[:, :, :, -pad_x0:]
    if pad_x1 < 0:
        out = out[:, :, :, :pad_x1]
    if pad_y0 < 0:
        out = out[:, :, -pad_y0:, :]
    if pad_y1 < 0:
        out = out[:, :, :pad_y1, :]

    kernel = kernel.to(device=out.device, dtype=out.dtype)
    kernel = kernel.flip(0, 1).view(1, 1, kernel.shape[0], kernel.shape[1])
    out = out.reshape(b * c, 1, out.shape[2], out.shape[3])
    out = F.conv2d(out, kernel)
    out = out.reshape(b, c, out.shape[2], out.shape[3])

    if down > 1:
        out = out[:, :, ::down, ::down]
    return out


class Upsample(nn.Module):
    def __init__(self, kernel, factor=2):
        super().__init__()
        self.factor = factor
        kernel = make_kernel(kernel) * (factor ** 2)
        self.register_buffer('kernel', kernel)
        p = kernel.shape[0] - factor
        self.pad = ((p + 1) // 2 + factor - 1, p // 2)

    def forward(self, input):
        return upfirdn2d(input, self.kernel, up=self.factor, pad=self.pad)


class NoiseInjection(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(1))

    def forward(self, image, noise=None):
        if noise is None:
            b, _, h, w = image.shape
            noise = image.new_empty(b, 1, h, w).normal_()
        return image + self.weight * noise


class ConstantInput(nn.Module):
    def __init__(self, channel, size=4):
        super().__init__()
        self.input = nn.Parameter(torch.randn(1, channel, size, size))

    def forward(self, input):
        batch = input.shape[0] if torch.is_tensor(input) else int(input)
        return self.input.repeat(batch, 1, 1, 1)


class ModulatedConv2d(nn.Module):
    def __init__(self, in_channel, out_channel, kernel_size, style_dim, demodulate=True, upsample=False, blur_kernel=(1, 3, 3, 1)):
        super().__init__()
        self.eps = 1e-8
        self.kernel_size = kernel_size
        self.in_channel = in_channel
        self.out_channel = out_channel
        self.upsample = upsample
        self.demodulate = demodulate
        self.padding = kernel_size // 2
        self.weight = nn.Parameter(torch.randn(1, out_channel, in_channel, kernel_size, kernel_size))
        self.scale = 1 / math.sqrt(in_channel * kernel_size ** 2)
        self.modulation = EqualLinear(style_dim, in_channel, bias_init=1)
        if upsample:
            factor = 2
            p = (len(blur_kernel) - factor) - (kernel_size - 1)
            self.blur = Blur(blur_kernel, pad=((p + 1) // 2 + factor - 1, p // 2), upsample_factor=factor)

    def forward(self, input, style):
        batch, in_channel, height, width = input.shape
        style = self.modulation(style).view(batch, 1, self.in_channel, 1, 1)
        weight = self.scale * self.weight * style
        if self.demodulate:
            demod = torch.rsqrt(weight.pow(2).sum([2, 3, 4]) + self.eps)
            weight = weight * demod.view(batch, self.out_channel, 1, 1, 1)

        weight = weight.view(batch * self.out_channel, self.in_channel, self.kernel_size, self.kernel_size)
        if self.upsample:
            input = input.view(1, batch * in_channel, height, width)
            weight = weight.view(batch, self.out_channel, self.in_channel, self.kernel_size, self.kernel_size)
            weight = weight.transpose(1, 2).reshape(batch * self.in_channel, self.out_channel, self.kernel_size, self.kernel_size)
            out = F.conv_transpose2d(input, weight, padding=0, stride=2, groups=batch)
            _, _, height, width = out.shape
            out = out.view(batch, self.out_channel, height, width)
            out = self.blur(out)
        else:
            input = input.view(1, batch * in_channel, height, width)
            out = F.conv2d(input, weight, padding=self.padding, groups=batch)
            _, _, height, width = out.shape
            out = out.view(batch, self.out_channel, height, width)
        return out


class StyledConv(nn.Module):
    def __init__(self, in_channel, out_channel, kernel_size, style_dim, upsample=False, blur_kernel=(1, 3, 3, 1), demodulate=True, activate_channel=None):
        super().__init__()
        self.conv = ModulatedConv2d(in_channel, out_channel, kernel_size, style_dim, upsample=upsample, blur_kernel=blur_kernel, demodulate=demodulate)
        self.noise = NoiseInjection()
        self.activate = FusedLeakyReLU(activate_channel or out_channel)

    def forward(self, input, style, noise=None, skip=None):
        out = self.conv(input, style)
        out = self.noise(out, noise=noise)
        if skip is not None:
            if skip.shape[2:] != out.shape[2:]:
                skip = F.interpolate(skip, size=out.shape[2:], mode='bilinear', align_corners=False)
            out = torch.cat([out, skip], dim=1)
        return self.activate(out)


class ToRGB(nn.Module):
    def __init__(self, in_channel, style_dim, upsample=True, blur_kernel=(1, 3, 3, 1)):
        super().__init__()
        self.upsample = Upsample(blur_kernel) if upsample else None
        self.conv = ModulatedConv2d(in_channel, 3, 1, style_dim, demodulate=False)
        self.bias = nn.Parameter(torch.zeros(1, 3, 1, 1))

    def forward(self, input, style, skip=None):
        out = self.conv(input, style) + self.bias
        if skip is not None:
            skip = self.upsample(skip)
            if skip.shape[2:] != out.shape[2:]:
                skip = F.interpolate(skip, size=out.shape[2:], mode='bilinear', align_corners=False)
            out = out + skip
        return out


class ConvLayer(nn.Sequential):
    def __init__(self, in_channel, out_channel, kernel_size, downsample=False, blur_kernel=(1, 3, 3, 1), bias=True, activate=True):
        layers = []
        if downsample:
            factor = 2
            p = (len(blur_kernel) - factor) + (kernel_size - 1)
            layers.append(Blur(blur_kernel, pad=((p + 1) // 2, p // 2)))
            stride = 2
            padding = 0
        else:
            stride = 1
            padding = kernel_size // 2
        layers.append(EqualConv2d(in_channel, out_channel, kernel_size, padding=padding, stride=stride, bias=bias and not activate))
        if activate:
            layers.append(FusedLeakyReLU(out_channel))
        super().__init__(*layers)


class _StyleGAN2Generator(nn.Module):
    def __init__(self, style_dim=512, n_mlp=8, blur_kernel=(1, 3, 3, 1)):
        super().__init__()
        layers = [PixelNorm()]
        for _ in range(n_mlp):
            layers.append(EqualLinear(style_dim, style_dim, lr_mul=0.01, activation='fused_lrelu'))
        self.style = nn.Sequential(*layers)
        self.input = ConstantInput(512)
        self.conv1 = StyledConv(512, 512, 3, style_dim, activate_channel=1024)
        self.to_rgb1 = ToRGB(1024, style_dim, upsample=False)
        conv_cfgs = [(1024, 512, True, 1024), (1024, 512, False, 1024), (1024, 512, True, 1024), (1024, 512, False, 1024), (1024, 512, True, 1024), (1024, 512, False, 1024), (1024, 512, True, 1024), (1024, 512, False, 1024), (1024, 256, True, 512), (512, 256, False, 512), (512, 128, True, 256), (256, 128, False, 256), (256, 64, True, 128), (128, 64, False, 128)]
        torgb_chs = [1024, 1024, 1024, 1024, 512, 256, 128]
        self.convs = nn.ModuleList([StyledConv(ic, oc, 3, style_dim, upsample=up, blur_kernel=blur_kernel, activate_channel=ac) for ic, oc, up, ac in conv_cfgs])
        self.to_rgbs = nn.ModuleList([ToRGB(ic, style_dim, upsample=True, blur_kernel=blur_kernel) for ic in torgb_chs])

    def forward(self, w, enc_feats):
        ef = list(reversed(enc_feats))
        x = self.input(w)
        x = self.conv1(x, w, skip=ef[0])
        img = self.to_rgb1(x, w)
        for i in range(len(self.to_rgbs)):
            x = self.convs[2 * i](x, w, skip=ef[i + 1])
            x = self.convs[2 * i + 1](x, w, skip=ef[i + 1])
            img = self.to_rgbs[i](x, w, img)
        return torch.tanh(img)


class FullGenerator(nn.Module):
    def __init__(self, resolution=512, style_dim=512, n_mlp=8, channel_multiplier=2, narrow=1.0, device='cpu'):
        super().__init__()
        self.generator = _StyleGAN2Generator(style_dim=style_dim, n_mlp=n_mlp)
        enc_cfgs = [(3, 64, False), (64, 128, True), (128, 256, True), (256, 512, True), (512, 512, True), (512, 512, True), (512, 512, True), (512, 512, True)]
        for i, (ic, oc, down) in enumerate(enc_cfgs):
            setattr(self, f'ecd{i}', nn.Sequential(ConvLayer(ic, oc, 1 if i == 0 else 3, downsample=down)))
        self.final_linear = nn.Sequential(EqualLinear(512 * 4 * 4, style_dim))

    def encode(self, x):
        feats = []
        for i in range(8):
            x = getattr(self, f'ecd{i}')(x)
            feats.append(x)
        w = self.final_linear(x.view(x.shape[0], -1))
        return feats, w

    def forward(self, x, noise=None):
        enc_feats, w_enc = self.encode(x)
        w = self.generator.style(w_enc)
        return self.generator(w, enc_feats)
