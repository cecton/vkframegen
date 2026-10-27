"""Train TinyIFNet on the dataset's triplets for a fixed wall-clock budget:
L1 to the real middle frame, plus distillation of RIFE 4.6's motion fields
and mask (teacher.py's cache). Writes {root}/runs/NAME/model.pt and
result.json (shape, cost, steps, test PSNR every 1000 steps), which
export.py reads.

Batches of 8 random 512x512 crops, flipped in time and horizontally at
random; AdamW, learning rate on a cosine from 3e-4 to 1e-5 over the budget.
The motion distillation weight fades from 0.01 to 0.001, so the teacher
guides the start and the real frame decides the end.

usage: train.py [--root DIR] NAME [--seconds S] [--levels ...] [--chans ...] [--nres N]
"""

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from common import DEV, ROWS, count_macs, pad64, psnr, root_arg
from student import TinyIFNet

B, S = 8, 512


def main():
    parser = root_arg(argparse.ArgumentParser())
    parser.add_argument("name")
    parser.add_argument("--seconds", type=float, default=1800)
    # the shape the shaders are written for (export.py checks it)
    parser.add_argument("--levels", type=int, nargs="+", default=[5, 4, 3, 2])
    parser.add_argument("--chans", type=int, nargs="+", default=[24, 24, 16, 16])
    parser.add_argument("--nres", type=int, default=2)
    args = parser.parse_args()
    out = f"{args.root}/runs/{args.name}"
    os.makedirs(out, exist_ok=True)
    torch.manual_seed(0)
    np.random.seed(0)
    data = f"{args.root}/data"
    train = np.load(f"{data}/train.npy", mmap_mode="r")
    test = np.load(f"{data}/test.npy", mmap_mode="r")
    targets = np.load(f"{data}/train_teacher.npy", mmap_mode="r")
    if len(targets) != len(train):
        raise SystemExit(f"{data}/train_teacher.npy has {len(targets)} triplets, train.npy {len(train)}: rerun teacher.py")

    model = TinyIFNet(args.levels, args.chans, args.nres).to(DEV)
    frame = torch.rand(1, 3, 1088, 1920, device=DEV)
    macs = count_macs(model, frame, frame)
    params = sum(p.numel() for p in model.parameters())
    print(f"{args.name}: {params} params, {macs / 1e9:.2f} G multiply-adds at 1080p", flush=True)

    def batch():
        js = np.random.randint(0, len(train), B)
        ys = np.random.randint(24, (1080 - S) // 2, B) * 2
        xs = np.random.randint(0, (1920 - S) // 2, B) * 2
        img = torch.from_numpy(np.stack([train[j, :, y:y + S, x:x + S] for j, y, x in zip(js, ys, xs)])).to(DEV)
        tch = torch.from_numpy(
            np.stack([targets[j, :, y // 2:(y + S) // 2, x // 2:(x + S) // 2] for j, y, x in zip(js, ys, xs)])
        ).to(DEV).float()
        img = img.permute(0, 1, 4, 2, 3).float().div(255)  # B x 3 frames x C x H x W
        a, g, b = img[:, 0], img[:, 1], img[:, 2]
        if np.random.rand() < 0.5:  # time reversal: swap ends, swap the two flows, invert the mask
            a, b = b, a
            tch = torch.cat([tch[:, 2:4], tch[:, 0:2], 1 - tch[:, 4:5]], 1)
        if np.random.rand() < 0.5:  # horizontal flip: negate the x flows
            sign = torch.tensor([-1, 1, -1, 1, 1.0], device=DEV)[None, :, None, None]
            a, g, b, tch = a.flip(-1), g.flip(-1), b.flip(-1), tch.flip(-1) * sign
        return a, g, b, tch

    @torch.no_grad()
    def evaluate():
        model.eval()
        scores = []
        for t in test:
            f = torch.from_numpy(np.ascontiguousarray(t)).to(DEV).permute(0, 3, 1, 2).float().div(255)
            x, _ = pad64(torch.cat([f[0:1], f[2:3]], 1))
            y = model(x[:, :3], x[:, 3:])[0][..., :1080, :1920]
            scores.append(psnr(y[..., ROWS, :], f[1:2, :, ROWS, :]))
        model.train()
        return float(np.mean(scores))

    opt = torch.optim.AdamW(model.parameters(), 3e-4, weight_decay=1e-4)
    t0, step, log = time.time(), 0, []
    while (el := time.time() - t0) < args.seconds:
        for group in opt.param_groups:
            group["lr"] = 1e-5 + (3e-4 - 1e-5) * 0.5 * (1 + np.cos(np.pi * min(1, el / args.seconds)))
        a, g, b, tch = batch()
        y, flow, m = model(a, b)
        lphoto = (y - g).abs().mean()
        lflow = (F.avg_pool2d(flow, 2) - tch[:, :4]).abs().mean()
        lmask = (F.avg_pool2d(m, 2) - tch[:, 4:5]).abs().mean()
        loss = lphoto + 0.01 * lflow * max(0.1, 1 - el / args.seconds) + 0.1 * lmask
        opt.zero_grad()
        loss.backward()
        opt.step()
        step += 1
        if step % 1000 == 0:
            e = evaluate()
            log.append((step, round(el), e))
            print(f"step {step} {el:.0f}s photo {lphoto.item():.4f} flow {lflow.item():.2f} eval {e:.2f} dB", flush=True)
            torch.save(model.state_dict(), f"{out}/model.pt")
    e = evaluate()
    torch.save(model.state_dict(), f"{out}/model.pt")
    result = {
        "levels": args.levels,
        "chans": args.chans,
        "nres": args.nres,
        "macs": macs,
        "steps": step,
        "seconds": args.seconds,
        "test_psnr": e,
        "log": log,
        "run": args.name,
    }
    with open(f"{out}/result.json", "w") as f:
        json.dump(result, f, indent=1)
    print(f"{args.name}: {step} steps, test {e:.2f} dB", flush=True)


if __name__ == "__main__":
    main()
