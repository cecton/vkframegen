"""Cut training and test windows of five frames (k to k+4) out of a 1080p
120 fps gameplay recording: {root}/data/{train,test}.npy, N x 5 x 1080 x 1920
x 3 uint8, plus index.npy (start frame of each window: train, -1, test).
Training and scoring draw frame pairs and the frames between them from each
window (`common.CASES`).

First pass: every frame's mean |difference| to the frame before, on a
320x180 gray preview (cached in data/, per recording). A window is kept
only if all four of its steps move (> 0.5 on the 0-255 scale), which drops
the frames a hitch repeated, menus and still screens; after one is kept, the
next is taken at least 1.5 s later, so the windows show different moments.
Training windows come from one time range, test windows from a later one, so
no test frame is near a training frame.

usage: dataset.py [--root DIR] RECORDING [--train START END] [--test START END]
"""

import argparse
import hashlib
import os
import subprocess

import numpy as np

from common import root_arg

W, H, FPS = 1920, 1080, 120
SPAN = 5
PW, PH = 320, 180
MIN_DIFF = 0.5
GAP = int(1.5 * FPS)


def frames(path, *filters):
    """The decoded frames of `path` as raw bytes on a pipe (gray previews
    when `filters` scale them, RGB otherwise)."""
    vf = ["-vf", ",".join(filters)] if filters else ["-pix_fmt", "rgb24"]
    return subprocess.Popen(
        ["ffmpeg", "-v", "error", "-i", path, *vf, "-f", "rawvideo", "-"], stdout=subprocess.PIPE
    )


def preview_diffs(path):
    """Per frame, mean |gray preview - previous one| (-1 for the first)."""
    p = frames(path, f"scale={PW}:{PH}:flags=area", "format=gray")
    n, prev, out = PW * PH, None, []
    while b := p.stdout.read(n * 256):
        for f in np.frombuffer(b, np.uint8).reshape(-1, PH, PW).astype(np.int16):
            out.append(-1.0 if prev is None else float(np.abs(f - prev).mean()))
            prev = f
    if p.wait() != 0 or not out:
        raise SystemExit(f"ffmpeg could not decode {path} (exit status {p.returncode})")
    return np.array(out)


def check_size(path):
    """Stop unless `path`'s first video stream is W x H: the frames are read
    at that size, so any other size would be cut into misaligned windows."""
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
         "-of", "csv=p=0", path],
        capture_output=True, text=True,
    )
    if probe.returncode != 0 or not probe.stdout.strip():
        raise SystemExit(f"ffprobe could not read a video stream from {path}")
    if probe.stdout.strip() != f"{W},{H}":
        raise SystemExit(f"{path} is {probe.stdout.strip().replace(',', 'x')}, not {W}x{H}")


def preview_cache(data, recording):
    """The cache of `recording`'s preview diffs: named after its path, size and
    mtime, so another recording never reuses it."""
    st = os.stat(recording)
    key = f"{os.path.abspath(recording)}\0{st.st_size}\0{st.st_mtime_ns}".encode()
    return f"{data}/preview_diffs-{hashlib.sha256(key).hexdigest()[:16]}.npy"


def pick(diffs, t0, t1):
    out, k = [], int(t0 * FPS)
    while k < int(t1 * FPS):
        if all(diffs[k + o] > MIN_DIFF for o in range(1, SPAN)):
            out.append(k)
            k += GAP
        else:
            k += 1
    return out


def main():
    parser = root_arg(argparse.ArgumentParser())
    parser.add_argument("recording")
    parser.add_argument("--train", nargs=2, type=float, default=(30, 590), metavar=("START", "END"))
    parser.add_argument("--test", nargs=2, type=float, default=(600, 700), metavar=("START", "END"))
    args = parser.parse_args()
    for name, (t0, t1) in (("train", args.train), ("test", args.test)):
        if not 0 <= t0 < t1:
            parser.error(f"--{name} needs 0 <= START < END")
    if args.train[0] < args.test[1] and args.test[0] < args.train[1]:
        parser.error("the train and test time ranges overlap")
    check_size(args.recording)
    data = f"{args.root}/data"
    os.makedirs(data, exist_ok=True)

    cache = preview_cache(data, args.recording)
    if not os.path.exists(cache):
        np.save(cache, preview_diffs(args.recording))
    diffs = np.load(cache)
    if int(max(args.train[1], args.test[1]) * FPS) + SPAN - 1 >= len(diffs):
        raise SystemExit(f"{args.recording} has {len(diffs)} frames, too few for the time ranges")
    split = {"train": pick(diffs, *args.train), "test": pick(diffs, *args.test)}
    print(len(split["train"]), "train windows,", len(split["test"]), "test windows")
    if not split["train"] or not split["test"]:
        raise SystemExit("no moving windows in one of the time ranges")

    want = {k + o: (name, j, o) for name, ks in split.items() for j, k in enumerate(ks) for o in range(SPAN)}
    if len(want) != SPAN * (len(split["train"]) + len(split["test"])):
        raise SystemExit("a train and a test window share frames")
    arrays = {
        name: np.lib.format.open_memmap(f"{data}/{name}.npy", "w+", np.uint8, (len(ks), SPAN, H, W, 3))
        for name, ks in split.items()
    }
    p = frames(args.recording)
    n, last, i = H * W * 3, max(want), 0
    while i <= last:
        b = p.stdout.read(n)
        if len(b) < n:
            break
        if i in want:
            name, j, o = want[i]
            arrays[name][j, o] = np.frombuffer(b, np.uint8).reshape(H, W, 3)
        i += 1
    p.kill()
    if i <= last:
        raise SystemExit(f"{args.recording} ended at frame {i}, before frame {last}")
    for a in arrays.values():
        a.flush()
    np.save(f"{data}/index.npy", np.array(split["train"] + [-1] + split["test"]))
    print("decoded up to frame", i)


if __name__ == "__main__":
    main()
