"""Write the engine's reference fixture for the `tiny` network:
tests/data/tiny/*.rgb, raw 8-bit RGB rows of one 384x256 crop of a held-out
window, plus fixture.json.

`prev` and `next` are window frames 0 and 4, `real_1` to `real_3` the
frames between them, which x4 generates at times 1/4, 1/2 and 3/4.
`torch_i` is the PyTorch model's frame at time i/4 from `prev` to `next`,
`torch_rev_i` its frame at time i/4 from `next` back to `prev`, both rounded
to 8 bits; `torch_fs2_i` and `torch_fs2_rev_i` the same at flow scale 0.5
(the network on both frames reduced twice, its flow upsampled x8 to warp the
full frames). Every PyTorch frame copies the static pixels as the engine
does (`static_copy`), without the occlusion weighting the engine ships off. The
`tiny_parity` test runs the engine's shaders on the same frames, in both
directions, and compares. The crop is a multiple of 128 on both sides, so
every pyramid level halves exactly at both flow scales and PyTorch and the
shaders see the same sizes.

fixture.json names the recording and start frame of the window, since the
README's credits for these frames rest on it.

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


def recording(data, j):
    """A dataset built before dataset.py took several recordings has a flat
    index of start frames with no recording number, so its recordings.json
    has to be written by hand, with its one recording."""
    index = np.load(f"{data}/index.npy")
    names = [Path(p).name for p in json.loads(Path(f"{data}/recordings.json").read_text())]
    if index.ndim == 1:
        return names[0], int(index[int(np.where(index == -1)[0][0]) + 1 + j])
    r, start = index[int(np.where(index[:, 0] == -1)[0][0]) + 1 + j]
    return names[r], int(start)


def main():
    parser = root_arg(argparse.ArgumentParser())
    parser.add_argument("model", nargs="?", default=str(Path(__file__).parent / "models/tiny.pt"))
    args = parser.parse_args()
    data = f"{args.root}/data"
    test = np.load(f"{data}/test.npy", mmap_mode="r")
    cfg = json.loads(Path(args.model).with_name("result.json").read_text())
    model = TinyIFNet(cfg["levels"], cfg["chans"], cfg["nres"], cfg["feat"], cfg.get("corr", 0)).to(DEV)
    model.load_state_dict(torch.load(args.model, map_location=DEV))
    model.eval()

    def frames(j):
        return torch.from_numpy(np.ascontiguousarray(test[j])).to(DEV).permute(0, 3, 1, 2).float() / 255

    # the window where the model gains most over a plain blend at t = 1/2
    # (pad64: the model wants sides that halve five times), then the crop of
    # it (below the recorder's overlay strip) whose two ends differ most
    gains = []
    for j in range(len(test)):
        f = frames(j)
        x, _ = pad64(torch.cat([f[0:1], f[4:5]], 1))
        with torch.no_grad():
            mid = model(x[:, :3], x[:, 3:], 0.5)[0][..., :1080, :]
        gains.append(psnr(mid, f[2:3]) - psnr((f[0:1] + f[4:5]) / 2, f[2:3]))
    j = int(np.argmax(gains))
    a, b = test[j, 0].astype(np.int16), test[j, 4].astype(np.int16)
    _, y, x = max(
        (np.abs(a[y:y + H, x:x + W] - b[y:y + H, x:x + W]).mean(), y, x)
        for y in range(64, 1080 - H, 64)
        for x in range(0, 1920 - W, 64)
    )
    crop = np.ascontiguousarray(test[j, :, y:y + H, x:x + W])
    t = torch.from_numpy(crop).to(DEV).permute(0, 3, 1, 2).float() / 255

    def u8(img):
        return (img.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255 + 0.5).astype(np.uint8)

    rec, start = recording(data, j)
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("*.rgb"):
        old.unlink()
    images = {"prev": crop[0], "next": crop[4]}
    meta = {
        "width": W,
        "height": H,
        "source": f"test window {j}, rows {y}-{y + H}, columns {x}-{x + W}",
        "recording": rec,
        "frame": start,
    }
    for i in (1, 2, 3):
        images[f"real_{i}"] = crop[i]
        for scale, tag in ((1, ""), (2, "fs2_")):
            with torch.no_grad():
                fwd = model(t[0:1], t[4:5], i / 4, scale, static_copy=True)[0][0]
                rev = model(t[4:5], t[0:1], i / 4, scale, static_copy=True)[0][0]
            images[f"torch_{tag}{i}"] = u8(fwd)
            images[f"torch_{tag}rev_{i}"] = u8(rev)
            meta[f"psnr_torch_{tag}{i}"] = round(psnr(fwd, t[i]), 3)
            meta[f"psnr_torch_{tag}rev_{i}"] = round(psnr(rev, t[4 - i]), 3)
        meta[f"psnr_blend_{i}"] = round(psnr((1 - i / 4) * t[0] + i / 4 * t[4], t[i]), 3)
    for name, img in images.items():
        (OUT / f"{name}.rgb").write_bytes(img.tobytes())
    (OUT / "fixture.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(meta)


if __name__ == "__main__":
    main()
