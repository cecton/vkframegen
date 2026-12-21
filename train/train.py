"""Train TinyIFNet on the dataset's windows for a fixed wall-clock budget:
L1 to the real frame between the two given ones, plus distillation of RIFE
4.6's motion fields and mask (teacher.py's cache). Writes
{root}/runs/NAME/model.pt and result.json (shape, cost, steps, learning rate,
init, test PSNR of the x2 case every 1000 steps, and of every case at the
end), which export.py reads.

Batches of 8 random 512x512 crops, each from one case of `common.CASES`
(the x2 case, spacing 2, with probability 0.4, the five others 0.12 each,
since x2 is the default), flipped in time (t becomes 1 - t) and
horizontally at random; AdamW, learning rate on a cosine from `--lr` (3e-4)
to 1e-5 over the budget. The motion distillation weight fades from 0.01 to
0.001, so the teacher guides the start and the real frame decides the end.

`--aug P` gives each crop, with probability P, one random photometric change
shared by its three frames (see `photometric`), so sharp footage also teaches
the network soft, low-contrast images. No pixel moves, so the teacher's
targets stay valid.

usage: train.py [--root DIR] NAME [--seconds S] [--lr LR] [--init MODEL.pt] [--levels ...] [--chans ...] [--nres N] [--feat F] [--corr R] [--mask-w W] [--aug P]
"""

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from common import CASES, DEV, ROWS, count_macs, pad64, psnr, root_arg
from student import TinyIFNet

B, S = 8, 512
CASE_P = np.array([0.4] + [0.12] * (len(CASES) - 1))
LUMA = torch.tensor([0.2126, 0.7152, 0.0722])[:, None, None]


def blur(x, sigma):
    r = int(np.ceil(3 * sigma))
    k = torch.exp(-torch.arange(-r, r + 1, device=x.device, dtype=x.dtype) ** 2 / (2 * sigma**2))
    k = (k / k.sum()).repeat(x.shape[1], 1)
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), k[:, None, None, :], groups=x.shape[1])
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="reflect"), k[:, None, :, None], groups=x.shape[1])


def photometric(x, p):
    """Applies, to each crop of `x` (B x frames x RGB x H x W) with probability
    `p`, one photometric change in place. The change is shared by the crop's
    frames: one that differed between frames would read as motion, which the
    teacher's targets do not contain."""
    if not p:  # draw nothing, so runs without it keep their random sequence
        return x
    for i in np.flatnonzero(np.random.rand(len(x)) < p):
        y = x[i]
        m = y.mean()
        y = m + np.random.uniform(0.4, 1) * (y - m)
        y = y.clamp(0, 1) ** np.random.uniform(0.7, 1.4)
        w = np.random.uniform(0, 0.5)
        y = (1 - w) * y + w * (y * LUMA.to(y)).sum(1, keepdim=True)
        if np.random.rand() < 0.5 and (sigma := np.random.uniform(0, 1.5)) > 0.05:
            y = blur(y, sigma)
        x[i] = y.clamp(0, 1)
    return x


def main():
    parser = root_arg(argparse.ArgumentParser())
    parser.add_argument("name")
    parser.add_argument("--seconds", type=float, default=3600)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--init", help="a state_dict to start from instead of random weights")
    # the shape the shaders are written for (export.py checks it)
    parser.add_argument("--levels", type=int, nargs="+", default=[5, 4, 3, 2])
    parser.add_argument("--chans", type=int, nargs="+", default=[24, 24, 16, 16])
    parser.add_argument("--nres", type=int, default=2)
    parser.add_argument("--feat", type=int, default=4)
    parser.add_argument("--corr", type=int, default=0)
    parser.add_argument("--mask-w", type=float, default=0.1)
    parser.add_argument("--aug", type=float, default=0, help="probability of a photometric change per crop")
    args = parser.parse_args()
    out = f"{args.root}/runs/{args.name}"
    os.makedirs(out, exist_ok=True)
    torch.manual_seed(0)
    np.random.seed(0)
    data = f"{args.root}/data"
    train = np.load(f"{data}/train.npy", mmap_mode="r")
    test = np.load(f"{data}/test.npy", mmap_mode="r")
    targets = np.load(f"{data}/train_teacher.npy", mmap_mode="r")
    if targets.shape[:2] != (len(train), len(CASES)):
        raise SystemExit(f"{data}/train_teacher.npy does not match train.npy and common.CASES: rerun teacher.py")
    done = f"{data}/train_teacher.done"
    if not os.path.exists(done) or int(open(done).read()) != len(train):
        raise SystemExit(f"{data}/train_teacher.npy is not complete (see {done}): rerun teacher.py")

    model = TinyIFNet(args.levels, args.chans, args.nres, args.feat, args.corr).to(DEV)
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location=DEV))
    frame = torch.rand(1, 3, 1088, 1920, device=DEV)
    macs_encoder = count_macs(model.encoder, frame)
    macs_pass = count_macs(model, frame, frame) - 2 * macs_encoder
    params = sum(p.numel() for p in model.parameters())
    print(f"{args.name}: {params} params; at 1080p, {macs_encoder / 1e9:.2f} G multiply-adds per real frame "
          f"(encoder), {macs_pass / 1e9:.2f} G per generated frame", flush=True)

    def batch():
        js = np.random.randint(0, len(train), B)
        cs = np.random.choice(len(CASES), B, p=CASE_P)
        ys = np.random.randint(24, (1080 - S) // 2, B) * 2
        xs = np.random.randint(0, (1920 - S) // 2, B) * 2
        frames = [(0, CASES[c][1], CASES[c][0]) for c in cs]  # a, generated, b
        img = torch.from_numpy(
            np.stack([train[j, list(f), y:y + S, x:x + S] for j, f, y, x in zip(js, frames, ys, xs)])
        ).to(DEV)
        tch = torch.from_numpy(
            np.stack([targets[j, c, :, y // 2:(y + S) // 2, x // 2:(x + S) // 2] for j, c, y, x in zip(js, cs, ys, xs)])
        ).to(DEV).float()
        t = torch.tensor([CASES[c][1] / CASES[c][0] for c in cs], device=DEV)
        img = photometric(img.permute(0, 1, 4, 2, 3).float().div(255), args.aug)  # B x 3 frames x C x H x W
        a, g, b = img[:, 0], img[:, 1], img[:, 2]
        if np.random.rand() < 0.5:  # time reversal: swap ends and flows, invert the mask and t
            a, b, t = b, a, 1 - t
            tch = torch.cat([tch[:, 2:4], tch[:, 0:2], 1 - tch[:, 4:5]], 1)
        if np.random.rand() < 0.5:  # horizontal flip: negate the x flows
            sign = torch.tensor([-1, 1, -1, 1, 1.0], device=DEV)[None, :, None, None]
            a, g, b, tch = a.flip(-1), g.flip(-1), b.flip(-1), tch.flip(-1) * sign
        return a, g, b, t, tch

    @torch.no_grad()
    def evaluate(case):
        spacing, middle = case
        model.eval()
        scores = []
        for w in test:
            f = torch.from_numpy(np.ascontiguousarray(w)).to(DEV).permute(0, 3, 1, 2).float().div(255)
            x, _ = pad64(torch.cat([f[0:1], f[spacing:spacing + 1]], 1))
            y = model(x[:, :3], x[:, 3:], middle / spacing)[0][..., :1080, :1920]
            scores.append(psnr(y[..., ROWS, :], f[middle:middle + 1, :, ROWS, :]))
        model.train()
        return float(np.mean(scores))

    opt = torch.optim.AdamW(model.parameters(), args.lr, weight_decay=1e-4)
    t0, step, log = time.time(), 0, []
    while (el := time.time() - t0) < args.seconds:
        for group in opt.param_groups:
            group["lr"] = 1e-5 + (args.lr - 1e-5) * 0.5 * (1 + np.cos(np.pi * min(1, el / args.seconds)))
        a, g, b, t, tch = batch()
        y, flow, m = model(a, b, t)
        lphoto = (y - g).abs().mean()
        lflow = (F.avg_pool2d(flow, 2) - tch[:, :4]).abs().mean()
        lmask = (F.avg_pool2d(m, 2) - tch[:, 4:5]).abs().mean()
        loss = lphoto + 0.01 * lflow * max(0.1, 1 - el / args.seconds) + args.mask_w * lmask
        opt.zero_grad()
        loss.backward()
        opt.step()
        step += 1
        if step % 1000 == 0:
            e = evaluate(CASES[0])
            log.append((step, round(el), e))
            print(f"step {step} {el:.0f}s photo {lphoto.item():.4f} flow {lflow.item():.2f} eval {e:.2f} dB", flush=True)
            torch.save(model.state_dict(), f"{out}/model.pt")
    torch.save(model.state_dict(), f"{out}/model.pt")
    by_case = {f"{s}:{m}": evaluate((s, m)) for s, m in CASES}
    e = by_case["2:1"]
    result = {
        "levels": args.levels,
        "chans": args.chans,
        "nres": args.nres,
        "feat": args.feat,
        "corr": args.corr,
        "mask_w": args.mask_w,
        "aug": args.aug,
        "macs_encoder": macs_encoder,
        "macs_pass": macs_pass,
        "steps": step,
        "seconds": args.seconds,
        "lr": args.lr,
        "init": args.init,
        "test_psnr": e,
        "test_psnr_by_case": by_case,
        "log": log,
        "run": args.name,
    }
    with open(f"{out}/result.json", "w") as f:
        json.dump(result, f, indent=1)
    print(f"{args.name}: {step} steps, test (x2) {e:.2f} dB, by case {by_case}", flush=True)


if __name__ == "__main__":
    main()
