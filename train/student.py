"""TinyIFNet: RIFE's coarse-to-fine structure shrunk to the layer's budget,
with a per-frame feature encoder and a timestep input.

The encoder turns each frame, once, into a pyramid of `feat`-channel features
at levels 2 to 5 (level L is 1/2^L of the frame): the frame's 2x2 average
(level 1), then per level a stride-2 3x3 convolution and a residual one. The
engine encodes each real frame when it arrives and keeps the last two
encodings, so a frame is encoded once although two frame pairs use it.

The blocks then estimate, for the frame at time `t` between the previous
frame `a` (t = 0) and the next frame `b` (t = 1), two motion fields (where
each of its pixels comes from in `a` and in `b`) and a blend mask logit,
coarse to fine. Each block reads both frames' features at its level L,
warped by the current estimate, that estimate, and `t`; a stride-2
convolution takes it to level L+1, residual 3x3 convolutions refine it, and
a transposed convolution brings a correction of the estimate back to level
L. The last estimate is upsampled to the frame, where both frames are warped
and blended. The blocks run once per generated frame, since they depend on
`t`.

Channel order: block 0 reads [a features | b features | t], the others
[warped a features | warped b features | motion a.xy, b.xy | mask, t]; with
`corr` > 0 each block also reads its correlation channels after those. The
shaders pack the same channels in four-channel groups, with the last
correlation channel in the padding after `t` (`train/export.py` moves its
weights there); they compute the correlation for `corr` = 1, `feat` = 8 only
(shaders/fgi/src/tiny.rs).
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


class StrideConv(nn.Conv2d):
    """A stride-2 3x3 convolution with zero padding, computed as unfold and
    matrix product: the same arithmetic as `nn.Conv2d`, which ROCm runs
    about three times slower on the encoder's few-channel, high-resolution
    maps. Same parameters, so checkpoints and export.py do not see it."""

    def __init__(self, cin, cout):
        super().__init__(cin, cout, 3, 2, 1)

    def forward(self, x):
        n, _, h, w = x.shape
        cols = F.unfold(x, 3, padding=1, stride=2)
        y = torch.einsum("ok,nkl->nol", self.weight.reshape(self.out_channels, -1), cols)
        return (y + self.bias[None, :, None]).reshape(n, -1, (h + 1) // 2, (w + 1) // 2)


class Encoder(nn.Module):
    """Frame -> {level: features}, levels 2..`top`."""

    def __init__(self, feat, top):
        super().__init__()
        self.levels = nn.ModuleList(
            [
                nn.Sequential(StrideConv(3 if l == 2 else feat, feat), nn.LeakyReLU(0.2), ResConv(feat))
                for l in range(2, top + 1)
            ]
        )

    def forward(self, x):
        x = F.avg_pool2d(x, 2)
        out = {}
        for level, enc in enumerate(self.levels, start=2):
            x = enc(x)
            out[level] = x
        return out


class Block(nn.Module):
    def __init__(self, cin, c, nres):
        super().__init__()
        self.conv0 = nn.Sequential(nn.Conv2d(cin, c, 3, 2, 1), nn.LeakyReLU(0.2))
        self.res = nn.Sequential(*[ResConv(c) for _ in range(nres)])
        self.last = nn.ConvTranspose2d(c, 5, 4, 2, 1)

    def forward(self, x):
        y = self.last(self.res(self.conv0(x)))
        return y[:, :4], y[:, 4:5]


def _plane(t, like):
    """`t` (a number or one per batch item) as a channel shaped like `like`."""
    t = torch.as_tensor(t, dtype=like.dtype, device=like.device).reshape(-1, 1, 1, 1)
    return t.expand(like.shape[0], 1, like.shape[2], like.shape[3])


class TinyIFNet(nn.Module):
    """`levels`: pyramid level of each block's input, coarse to fine;
    `chans`: each block's width; `nres`: residual convolutions per block;
    `feat`: feature channels per frame and level;
    `corr`: radius of the local correlation each block also reads (0 = none)."""

    def __init__(self, levels=(5, 4, 3, 2), chans=(24, 24, 16, 16), nres=2, feat=4, corr=0):
        super().__init__()
        self.levels = levels
        self.corr = corr
        nc = (2 * corr + 1) ** 2 if corr else 0
        self.encoder = Encoder(feat, max(levels))
        self.blocks = nn.ModuleList(
            [Block((2 * feat + 1 if i == 0 else 2 * feat + 6) + nc, c, nres) for i, c in enumerate(chans)]
        )

    def _corr(self, a, b):
        """Symmetric local correlation: mean over channels of a(x - d) * b(x + d), d in [-r, r]^2."""
        r = self.corr
        if not r:
            return []
        pa = F.pad(a, (r, r, r, r))
        pb = F.pad(b, (2 * r, 2 * r, 2 * r, 2 * r))
        h, w = a.shape[-2:]
        out = []
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                sa = pa[..., r - dy:r - dy + h, r - dx:r - dx + w]
                sb = pb[..., 2 * r + dy:2 * r + dy + h, 2 * r + dx:2 * r + dx + w]
                out.append((sa * sb).mean(1, keepdim=True))
        return out

    def forward(self, a, b, t=0.5, scale=1, static_copy=False, static_occlude=False):
        """`scale`: run the network on both frames reduced `scale` times by a
        box filter (a power of two, the engine's flow scale) and warp the
        full frames. `static_copy`: as the engine's `tiny_blend` does, copy
        `a` where the two frames do not differ (`STATIC_COPY`), from
        `static_weight` rounded to the 8 bits the engine stores it in;
        training leaves it off, the fixture turns it on to match the engine.
        `static_occlude` (only with `static_copy`): also weight each frame's
        warp by how far its source is from a static pixel, as the engine
        would with `STATIC_OCCLUDE`, which ships off."""
        if scale > 1:
            fa, fb = self.encoder(F.avg_pool2d(a, scale)), self.encoder(F.avg_pool2d(b, scale))
        else:
            fa, fb = self.encoder(a), self.encoder(b)
        flow = mask = prev = None
        for block, level in zip(self.blocks, self.levels):
            tt = _plane(t, fa[level])
            if flow is None:
                flow, mask = block(torch.cat([fa[level], fb[level], tt] + self._corr(fa[level], fb[level]), 1))
            else:
                k = 2 ** (prev - level)
                flow = F.interpolate(flow, scale_factor=k, mode="bilinear", align_corners=False) * k
                mask = F.interpolate(mask, scale_factor=k, mode="bilinear", align_corners=False)
                wa, wb = warp(fa[level], flow[:, :2]), warp(fb[level], flow[:, 2:])
                x = torch.cat([wa, wb, flow, mask, tt] + self._corr(wa, wb), 1)
                df, dm = block(x)
                flow, mask = flow + df, mask + dm
            prev = level
        k = 2 ** prev * scale  # the flow is in pixels of level `prev`
        flow = F.interpolate(flow, scale_factor=k, mode="bilinear", align_corners=False) * k
        m = torch.sigmoid(F.interpolate(mask, scale_factor=k, mode="bilinear", align_corners=False))
        wa, wb = warp(a, flow[:, :2]), warp(b, flow[:, 2:])
        out = m * wa + (1 - m) * wb
        if static_copy:
            still = torch.round(static_weight(a, b) * 255) / 255
            if static_occlude:
                ka = m * (1 - warp(still, flow[:, :2]))
                kb = (1 - m) * (1 - warp(still, flow[:, 2:]))
                k = ka + kb
                out = torch.where(k >= OCCLUDE_MIN, (wa * ka + wb * kb) / k.clamp_min(OCCLUDE_MIN), out)
            out = out + (a - out) * still
        return out, flow, m


# below this sum of the two warps' weights both sources are static, and the
# mask is kept (`OCCLUDE_MIN` in shaders/fgi/src/tiny.rs)
OCCLUDE_MIN = 1e-3


def static_weight(a, b, lo=2 / 255, hi=8 / 255):
    """How static each pixel is, 1 (copy `a`) to 0 (warp): the largest
    difference of `a` and `b` on any channel over its 3x3 neighbourhood
    (edges repeated), through `1 - smoothstep(lo, hi, d)`."""
    d = (a - b).abs().amax(1, keepdim=True)
    d = F.max_pool2d(F.pad(d, (1, 1, 1, 1), mode="replicate"), 3, 1)
    x = ((d - lo) / (hi - lo)).clamp(0, 1)
    return 1 - x * x * (3 - 2 * x)
