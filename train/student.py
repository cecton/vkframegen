"""TinyIFNet: RIFE's coarse-to-fine structure shrunk to the layer's budget.

Each block reads the two frames at pyramid level L (1/2^L), warped by the
current motion estimate, plus that estimate (two motion fields and a blend
mask logit); a stride-2 convolution takes it to level L+1, residual 3x3
convolutions refine it, and a transposed convolution brings a correction of
the estimate back to level L. The last estimate is upsampled to the frame,
where both frames are warped and blended. Apart from the first pyramid level
(2x2 averages of the frames), which reads them once, the full-resolution
work is that warp and blend. shaders/fgi/src/tiny.rs runs the same network.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from common import warp


class ResConv(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, 1, 1)
        self.beta = nn.Parameter(torch.ones(1, c, 1, 1))
        self.act = nn.LeakyReLU(0.2)

    def forward(self, x):
        return self.act(self.conv(x) * self.beta + x)


class Block(nn.Module):
    def __init__(self, cin, c, nres):
        super().__init__()
        self.conv0 = nn.Sequential(nn.Conv2d(cin, c, 3, 2, 1), nn.LeakyReLU(0.2))
        self.res = nn.Sequential(*[ResConv(c) for _ in range(nres)])
        self.last = nn.ConvTranspose2d(c, 5, 4, 2, 1)

    def forward(self, x):
        y = self.last(self.res(self.conv0(x)))
        return y[:, :4], y[:, 4:5]


class TinyIFNet(nn.Module):
    """`levels`: pyramid level of each block's input, coarse to fine;
    `chans`: each block's width; `nres`: residual convolutions per block."""

    def __init__(self, levels=(5, 4, 3, 2), chans=(24, 24, 16, 16), nres=2):
        super().__init__()
        self.levels = levels
        self.blocks = nn.ModuleList([Block(6 if i == 0 else 11, c, nres) for i, c in enumerate(chans)])

    def forward(self, a, b):
        pa, pb = {0: a}, {0: b}
        for level in range(1, max(self.levels) + 1):
            pa[level] = F.avg_pool2d(pa[level - 1], 2)
            pb[level] = F.avg_pool2d(pb[level - 1], 2)
        flow = mask = prev = None
        for block, level in zip(self.blocks, self.levels):
            if flow is None:
                flow, mask = block(torch.cat([pa[level], pb[level]], 1))
            else:
                k = 2 ** (prev - level)
                flow = F.interpolate(flow, scale_factor=k, mode="bilinear", align_corners=False) * k
                mask = F.interpolate(mask, scale_factor=k, mode="bilinear", align_corners=False)
                df, dm = block(torch.cat([warp(pa[level], flow[:, :2]), warp(pb[level], flow[:, 2:]), flow, mask], 1))
                flow, mask = flow + df, mask + dm
            prev = level
        k = 2 ** prev  # the flow is in pixels of level `prev`
        flow = F.interpolate(flow, scale_factor=k, mode="bilinear", align_corners=False) * k
        m = torch.sigmoid(F.interpolate(mask, scale_factor=k, mode="bilinear", align_corners=False))
        return m * warp(a, flow[:, :2]) + (1 - m) * warp(b, flow[:, 2:]), flow, m
