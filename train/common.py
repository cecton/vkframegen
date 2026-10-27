"""Shared pieces: the warp, the RIFE 4.6 teacher, padding, cost counting, PSNR.

Every script takes its working directory (recordings, datasets, teacher,
runs) from `--root`, or from the VKFG_TRAIN_ROOT environment variable.
"""

import argparse
import os
import types

import torch
import torch.nn as nn
import torch.nn.functional as F

DEV = "cuda"

# rows of a 1080p frame scored for PSNR: the recording has a performance
# overlay strip at the top, which the layer never sees in a game
ROWS = slice(48, 1072)

# The cases training and scoring draw from a 5-frame window (frames 0 to 4 of
# a 120 fps recording): (spacing, middle). The two real frames are window
# frames 0 and `spacing`, the generated one is frame `middle`, at time
# middle / spacing: spacing 2 is x2 at 60 fps, 3 is x3 at 40 fps (both
# generated frames), 4 is x4 at 30 fps (all three).
CASES = ((2, 1), (3, 1), (3, 2), (4, 1), (4, 2), (4, 3))


def root_arg(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument(
        "--root",
        default=os.environ.get("VKFG_TRAIN_ROOT"),
        required="VKFG_TRAIN_ROOT" not in os.environ,
        help="working directory for data, teacher and runs (default: $VKFG_TRAIN_ROOT)",
    )
    return parser


_grid = {}


def warp(img, flow):
    """Backward warp: sample `img` at (x + flow_x, y + flow_y), flow in pixels,
    bilinear, clamped to the edge. The engine does the same with a bilinear
    clamp-to-edge sampler (shaders/fgi/src/tiny.rs)."""
    n, _, h, w = img.shape
    k = (h, w, img.device, img.dtype)
    if k not in _grid:
        ys, xs = torch.meshgrid(
            torch.linspace(-1, 1, h, device=img.device),
            torch.linspace(-1, 1, w, device=img.device),
            indexing="ij",
        )
        _grid[k] = torch.stack([xs, ys], -1)[None].to(img.dtype)
    f = torch.stack([flow[:, 0] * (2 / (w - 1)), flow[:, 1] * (2 / (h - 1))], -1).to(img.dtype)
    return F.grid_sample(img, _grid[k] + f, mode="bilinear", padding_mode="border", align_corners=True)


def teacher(root):
    """RIFE 4.6 (Practical-RIFE, MIT), read from `{root}/rife46/` (IFNet_HDv3.py, flownet.pkl)."""
    src = open(f"{root}/rife46/IFNet_HDv3.py").read().replace("from model.warplayer import warp", "")
    module = types.ModuleType("ifnet")
    module.warp = warp
    exec(src, module.__dict__)
    net = module.IFNet()
    state = torch.load(f"{root}/rife46/flownet.pkl", map_location="cpu")
    net.load_state_dict({k.replace("module.", ""): v for k, v in state.items()}, strict=True)
    return net.to(DEV).eval()


def pad64(x):
    """Pad to a multiple of 64 by repeating the last row and column."""
    h, w = x.shape[-2:]
    return F.pad(x, (0, (-w) % 64, 0, (-h) % 64), mode="replicate"), (h, w)


@torch.no_grad()
def run_teacher(net, a, b, t=0.5):
    """a, b: N x 3 x H x W in [0, 1]; t: the time of the frame to generate,
    0 at `a`, 1 at `b`. Returns (that frame, flow N x 4 x H x W, mask)."""
    x, (h, w) = pad64(torch.cat([a, b], 1))
    flows, mask, merged = net(x, t, [8, 4, 2, 1])
    return merged[3][..., :h, :w], flows[3][..., :h, :w], mask[..., :h, :w]


def count_macs(model, *inputs):
    """Multiply-adds of the Conv2d / ConvTranspose2d layers in one forward pass."""
    total = [0]

    def hook(mod, inp, out):
        if isinstance(mod, nn.Conv2d):
            k = mod.kernel_size[0] * mod.kernel_size[1] * mod.in_channels // mod.groups
            total[0] += out.numel() // out.shape[0] * k
        elif isinstance(mod, nn.ConvTranspose2d):
            total[0] += (inp[0].numel() // inp[0].shape[0]) * mod.out_channels * mod.kernel_size[0] * mod.kernel_size[1]

    hooks = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d))]
    with torch.no_grad():
        model(*inputs)
    for h in hooks:
        h.remove()
    return total[0]


def psnr(x, g):
    return (10 * torch.log10(1 / F.mse_loss(x.clamp(0, 1).float(), g.float()))).item()
