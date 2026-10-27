"""Write the engine's reference fixture for the `tiny` network:
tests/data/tiny/{prev,next,real,torch}.rgb, raw 8-bit RGB rows of one
384x256 crop of a held-out triplet, plus fixture.json.

`torch.rgb` is the PyTorch model's middle frame, rounded to 8 bits; the
`tiny_parity` test runs the engine's shaders on `prev`/`next` and compares.
The crop is a multiple of 64 on both sides, so every pyramid level halves
exactly and PyTorch and the shaders see the same sizes.

usage: fixture.py [--root DIR] [MODEL.pt]
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from common import DEV, pad64, psnr, root_arg
from student import TinyIFNet

W, H = 384, 256
OUT = Path(__file__).resolve().parent.parent / "tests/data/tiny"


def main():
    parser = root_arg(argparse.ArgumentParser())
    parser.add_argument("model", nargs="?", default=str(Path(__file__).parent / "models/tiny.pt"))
    args = parser.parse_args()
    test = np.load(f"{args.root}/data/test.npy", mmap_mode="r")
    model = TinyIFNet().to(DEV)
    model.load_state_dict(torch.load(args.model, map_location=DEV))
    model.eval()

    # the triplet where the model gains most over a plain blend (pad64: the
    # model wants sides that halve five times), then the crop of it (below
    # the recorder's overlay strip) whose two frames differ most
    def frames(j):
        return torch.from_numpy(np.ascontiguousarray(test[j])).to(DEV).permute(0, 3, 1, 2).float() / 255

    gains = []
    for j in range(len(test)):
        f = frames(j)
        x, _ = pad64(torch.cat([f[0:1], f[2:3]], 1))
        with torch.no_grad():
            mid = model(x[:, :3], x[:, 3:])[0][..., :1080, :]
        gains.append(psnr(mid, f[1:2]) - psnr((f[0:1] + f[2:3]) / 2, f[1:2]))
    j = int(np.argmax(gains))
    a, b = test[j, 0].astype(np.int16), test[j, 2].astype(np.int16)
    _, y, x = max(
        (np.abs(a[y:y + H, x:x + W] - b[y:y + H, x:x + W]).mean(), y, x)
        for y in range(64, 1080 - H, 64)
        for x in range(0, 1920 - W, 64)
    )
    crop = np.ascontiguousarray(test[j, :, y:y + H, x:x + W])

    t = torch.from_numpy(crop).to(DEV).permute(0, 3, 1, 2).float() / 255
    with torch.no_grad():
        mid = model(t[0:1], t[2:3])[0][0].clamp(0, 1)
    torch_u8 = (mid.permute(1, 2, 0).cpu().numpy() * 255 + 0.5).astype(np.uint8)

    OUT.mkdir(parents=True, exist_ok=True)
    for name, img in (("prev", crop[0]), ("real", crop[1]), ("next", crop[2]), ("torch", torch_u8)):
        (OUT / f"{name}.rgb").write_bytes(img.tobytes())
    real = t[1]
    meta = {
        "width": W,
        "height": H,
        "source": f"test triplet {j}, rows {y}-{y + H}, columns {x}-{x + W}",
        "psnr_torch": round(psnr(mid, real), 3),
        "psnr_blend": round(psnr((t[0] + t[2]) / 2, real), 3),
    }
    (OUT / "fixture.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(meta)


if __name__ == "__main__":
    main()
