"""Score RIFE 4.6 on the test triplets, and cache its motion fields and mask
for the training triplets as the student's distillation targets:
{root}/data/train_teacher.npy, N x 5 x 540 x 960 fp16 (four motion channels
in full-resolution pixels, then the mask probability, at half resolution).

usage: teacher.py [--root DIR]
"""

import argparse

import numpy as np
import torch
import torch.nn.functional as F

from common import DEV, ROWS, count_macs, psnr, root_arg, run_teacher, teacher


def main():
    args = root_arg(argparse.ArgumentParser()).parse_args()
    net = teacher(args.root)
    data = f"{args.root}/data"
    train = np.load(f"{data}/train.npy", mmap_mode="r")
    test = np.load(f"{data}/test.npy", mmap_mode="r")

    def frames(t):
        return torch.from_numpy(np.ascontiguousarray(t)).to(DEV).permute(0, 3, 1, 2).float().div(255)

    rife, blend = [], []
    for t in test:
        f = frames(t)
        a, g, b = f[0:1], f[1:2], f[2:3]
        mid, _, _ = run_teacher(net, a, b)
        rife.append(psnr(mid[..., ROWS, :], g[..., ROWS, :]))
        blend.append(psnr(((a + b) / 2)[..., ROWS, :], g[..., ROWS, :]))
    print(f"test ({len(test)}): RIFE 4.6 {np.mean(rife):.2f} dB, blend {np.mean(blend):.2f} dB")

    out = np.lib.format.open_memmap(f"{data}/train_teacher.npy", "w+", np.float16, (len(train), 5, 540, 960))
    for j, t in enumerate(train):
        f = frames(t)
        _, flow, mask = run_teacher(net, f[0:1], f[2:3])
        both = F.interpolate(torch.cat([flow, mask], 1), size=(540, 960), mode="bilinear", align_corners=False)
        out[j] = both[0].half().cpu().numpy()
    out.flush()
    print("cached teacher targets for", len(train), "train triplets")
    x = torch.rand(1, 6, 1088, 1920, device=DEV)
    print(f"RIFE 4.6 at 1080p: {count_macs(net, x, 0.5, [8, 4, 2, 1]) / 1e9:.1f} G multiply-adds")


if __name__ == "__main__":
    main()
