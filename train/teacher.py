"""Score RIFE 4.6 on the test windows, and cache its motion fields and mask
for the training windows as the student's distillation targets:
{root}/data/train_teacher.npy, N x len(CASES) x 5 x 540 x 960 fp16 (per
case of `common.CASES`: four motion channels in full-resolution pixels, then
the mask probability, at half resolution). The scores, per case, go to
data/teacher_scores.json.

usage: teacher.py [--root DIR]
"""

import argparse
import json

import numpy as np
import torch
import torch.nn.functional as F

from common import CASES, DEV, ROWS, count_macs, psnr, root_arg, run_teacher, teacher


def main():
    args = root_arg(argparse.ArgumentParser()).parse_args()
    net = teacher(args.root)
    data = f"{args.root}/data"
    train = np.load(f"{data}/train.npy", mmap_mode="r")
    test = np.load(f"{data}/test.npy", mmap_mode="r")

    def frames(w):
        return torch.from_numpy(np.ascontiguousarray(w)).to(DEV).permute(0, 3, 1, 2).float().div(255)

    scores = {}
    for spacing, middle in CASES:
        t = middle / spacing
        rife, blend = [], []
        for w in test:
            f = frames(w)
            a, g, b = f[0:1], f[middle:middle + 1], f[spacing:spacing + 1]
            mid, _, _ = run_teacher(net, a, b, t)
            rife.append(psnr(mid[..., ROWS, :], g[..., ROWS, :]))
            blend.append(psnr(((1 - t) * a + t * b)[..., ROWS, :], g[..., ROWS, :]))
        scores[f"{spacing}:{middle}"] = {"rife": float(np.mean(rife)), "blend": float(np.mean(blend))}
        print(f"test ({len(test)}), spacing {spacing}, t = {middle}/{spacing}: "
              f"RIFE 4.6 {np.mean(rife):.2f} dB, blend {np.mean(blend):.2f} dB", flush=True)
    with open(f"{data}/teacher_scores.json", "w") as f:
        json.dump(scores, f, indent=1)

    shape = (len(train), len(CASES), 5, 540, 960)
    out = np.lib.format.open_memmap(f"{data}/train_teacher.npy", "w+", np.float16, shape)
    for j, w in enumerate(train):
        f = frames(w)
        for c, (spacing, middle) in enumerate(CASES):
            _, flow, mask = run_teacher(net, f[0:1], f[spacing:spacing + 1], middle / spacing)
            both = F.interpolate(torch.cat([flow, mask], 1), size=(540, 960), mode="bilinear", align_corners=False)
            out[j, c] = both[0].half().cpu().numpy()
    out.flush()
    print("cached teacher targets for", len(train), "train windows")
    x = torch.rand(1, 6, 1088, 1920, device=DEV)
    print(f"RIFE 4.6 at 1080p: {count_macs(net, x, 0.5, [8, 4, 2, 1]) / 1e9:.1f} G multiply-adds")


if __name__ == "__main__":
    main()
