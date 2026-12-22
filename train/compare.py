"""Score checkpoints and the blend baseline on the test windows, per case and
split by the recording each window came from.

usage: compare.py [--root DIR] [--every N] [--json OUT] MODEL.pt [MODEL.pt ...]

Each checkpoint is built with the shape in the result.json next to it (the
default shape without one). The windows are {root}/data/test.npy; --every N
scores every Nth. PSNR is on rows `common.ROWS`, in PyTorch, which the engine
reproduces within 0.04 dB (`cargo xtask eval`), so use this one for models
whose shaders do not exist yet. The engine's `tiny` also copies the static
pixels (`STATIC_COPY`); this script does not (`static_copy` off), so its `tiny`
scores match the engine's only with the copy off.
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from common import CASES, DEV, ROWS, pad64, psnr, root_arg
from student import TinyIFNet


def load(path):
    cfg_path = Path(path).parent / "result.json"
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    shape = {k: cfg[k] for k in ("levels", "chans", "nres", "feat", "corr") if k in cfg}
    model = TinyIFNet(**shape).to(DEV)
    model.load_state_dict(torch.load(path, map_location=DEV))
    return model.eval()


def label(path):
    p = Path(path)
    return p.parent.name if p.stem == "model" else p.stem


def sources(data, count):
    """Per test window, the name of its recording ('all' for a dataset without
    a recording list, such as one built before dataset.py took several)."""
    index = np.load(f"{data}/index.npy")
    if index.ndim == 1:
        return ["all"] * count
    names = [os.path.basename(p) for p in json.load(open(f"{data}/recordings.json"))]
    test = index[int(np.where(index[:, 0] == -1)[0][0]) + 1:, 0]
    return [names[i] for i in test]


def main():
    parser = root_arg(argparse.ArgumentParser())
    parser.add_argument("models", nargs="+")
    parser.add_argument("--every", type=int, default=1)
    parser.add_argument("--json")
    args = parser.parse_args()
    data = f"{args.root}/data"
    test = np.load(f"{data}/test.npy", mmap_mode="r")
    src = sources(data, len(test))
    labels = [label(p) for p in args.models]
    clashes = [p for p, name in zip(args.models, labels) if labels.count(name) > 1]
    if clashes:
        parser.error(f"checkpoints share a label: {clashes}")
    models = {name: load(p) for name, p in zip(labels, args.models)}
    scores = {}
    with torch.no_grad():
        for i in range(0, len(test), args.every):
            f = torch.from_numpy(np.ascontiguousarray(test[i])).to(DEV).permute(0, 3, 1, 2).float().div(255)
            for spacing, mid in CASES:
                t = mid / spacing
                x, _ = pad64(torch.cat([f[0:1], f[spacing:spacing + 1]], 1))
                gt = f[mid:mid + 1, :, ROWS, :]
                outs = {"blend": (1 - t) * f[0:1] + t * f[spacing:spacing + 1]}
                for name, m in models.items():
                    outs[name] = m(x[:, :3], x[:, 3:], t)[0][..., :1080, :1920]
                for name, y in outs.items():
                    value = psnr(y[..., ROWS, :], gt)
                    for group in dict.fromkeys((src[i], "all")):
                        scores.setdefault(group, {}).setdefault(name, {}).setdefault(f"{spacing}:{mid}", []).append(value)
    result = {g: {n: {c: float(np.mean(v)) for c, v in cases.items()} for n, cases in by.items()}
              for g, by in scores.items()}
    for group, by in result.items():
        count = len(next(iter(scores[group].values()))["2:1"])
        print(f"{group} ({count} windows)")
        print("  case " + "".join(f"{n:>12}" for n in by))
        for spacing, mid in CASES:
            c = f"{spacing}:{mid}"
            print(f"  {c:<5}" + "".join(f"{by[n][c]:12.2f}" for n in by))
    if args.json:
        Path(args.json).write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
