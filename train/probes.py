"""Diagnostics that say where a model loses to RIFE 4.6, at t = 1/2 of the
frames 0 and 2 of each test window.

usage: probes.py [--root DIR] [--every N] motion MODEL.pt
       probes.py [--root DIR] [--every N] oracle

motion: test windows sorted into quartiles by the 95th percentile of RIFE's
  motion; per quartile, the PSNR of the blend, the model and RIFE, and the
  model's mean |flow error| to RIFE's flow.
oracle: PSNR of frames generated from RIFE's own flow and mask after
  averaging them down to 1/2, 1/4 and 1/8 of the frame (the resolutions a
  model could output), and with the mask fixed at 0.5: what output
  resolution and the mask are worth to a perfect motion estimate.
"""

import argparse

import numpy as np
import torch
import torch.nn.functional as F

from common import DEV, ROWS, pad64, psnr, root_arg, run_teacher, teacher, warp
from compare import load


def windows(root, every):
    test = np.load(f"{root}/data/test.npy", mmap_mode="r")
    for i in range(0, len(test), every):
        f = torch.from_numpy(np.ascontiguousarray(test[i])).to(DEV).permute(0, 3, 1, 2).float().div(255)
        yield f[0:1], f[1:2, :, ROWS], f[2:3]


def motion(args):
    net, model = teacher(args.root), load(args.model)
    rows = []
    with torch.no_grad():
        for a, g, b in windows(args.root, args.every):
            x, _ = pad64(torch.cat([a, b], 1))
            y, flow, _ = model(x[:, :3], x[:, 3:], 0.5)
            y, flow = y[..., :1080, :1920], flow[..., :1080, :1920]
            yt, ft, _ = run_teacher(net, a, b, 0.5)
            mag = ft[:, :2].norm(dim=1)[..., ROWS, :].flatten()
            rows.append((float(mag.mean()), float(mag[::7].quantile(0.95)),
                         psnr(0.5 * a[..., ROWS, :] + 0.5 * b[..., ROWS, :], g),
                         psnr(y[..., ROWS, :], g), psnr(yt[..., ROWS, :], g),
                         float((flow - ft).abs().mean())))
    r = np.array(rows)
    print("quartile by p95 of RIFE's motion (px): mean p95 | blend model rife | model-blend rife-model | flow error")
    for k, ix in enumerate(np.array_split(np.argsort(r[:, 1]), 4)):
        if not len(ix):
            continue
        s = r[ix].mean(0)
        print(f"Q{k + 1} n={len(ix)} {s[0]:6.2f} {s[1]:6.2f} | {s[2]:.2f} {s[3]:.2f} {s[4]:.2f} "
              f"| {s[3] - s[2]:+.2f} {s[4] - s[3]:+.2f} | {s[5]:.2f}")
    s = r.mean(0)
    print(f"all {s[0]:.2f} {s[1]:.2f} | {s[2]:.2f} {s[3]:.2f} {s[4]:.2f} "
          f"| {s[3] - s[2]:+.2f} {s[4] - s[3]:+.2f} | {s[5]:.2f}")


def oracle(args):
    net = teacher(args.root)

    def low(x, k):
        return F.interpolate(F.avg_pool2d(x, k), scale_factor=k, mode="bilinear", align_corners=False)

    acc = {}
    with torch.no_grad():
        for a, g, b in windows(args.root, args.every):
            yt, ft, mt = run_teacher(net, a, b, 0.5)

            def gen(flow, mask):
                return mask * warp(a, flow[:, :2]) + (1 - mask) * warp(b, flow[:, 2:])

            res = {"rife": yt, "flow and mask, full size": gen(ft, mt)}
            for k in (2, 4, 8):
                res[f"flow and mask at 1/{k}"] = gen(low(ft, k), low(mt, k))
            res["flow full size, mask 0.5"] = gen(ft, torch.full_like(mt, 0.5))
            for name, y in res.items():
                acc.setdefault(name, []).append(psnr(y[..., ROWS, :], g))
    for name, v in acc.items():
        print(f"{name:28s} {np.mean(v):.2f}")


def main():
    parser = root_arg(argparse.ArgumentParser())
    parser.add_argument("--every", type=int, default=1)
    sub = parser.add_subparsers(dest="probe", required=True)
    sub.add_parser("motion").add_argument("model")
    sub.add_parser("oracle")
    args = parser.parse_args()
    {"motion": motion, "oracle": oracle}[args.probe](args)


if __name__ == "__main__":
    main()
