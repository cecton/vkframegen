"""Cut training and test windows of five frames (k to k+4) out of 1080p
120 fps gameplay recordings: {root}/data/{train,test}.npy, N x 5 x 1080 x 1920
x 3 uint8, plus index.npy (recording number and start frame of each window:
train, (-1, -1), test) and recordings.json (the recording paths the numbers
refer to). Training and scoring draw frame pairs and the frames between them
from each window (`common.CASES`).

First pass: every frame's mean |difference| to the frame before, on a
320x180 gray preview (cached in data/, per recording). A window is kept
only if all four of its steps move (> 0.5 on the 0-255 scale), which drops
the frames a hitch repeated, menus and still screens; after one is kept, the
next is taken at least 1.5 s later, so the windows show different moments.
Each --train and --test is a recording, optionally with the time range to
take windows from (`PATH:START-END`, in seconds; the whole recording
otherwise), and may be repeated. Hold out whole recordings as the test set to
score a game or a session the model never saw; to test on the same recording,
give its test range apart from its training one, so that no test window shares
a frame with a training one. --train-windows and --test-windows keep that many windows in
all, spaced evenly among the moving windows and shared out between the recordings in
proportion to the moving windows each one has.

usage: dataset.py [--root DIR] [--train-windows N] [--test-windows N]
                  --train PATH[:START-END] ... --test PATH[:START-END] ...
"""

import argparse
import hashlib
import json
import os
import re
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


def spec(text):
    """(path, start, end) of a `PATH[:START-END]` argument; end is None for a whole recording."""
    m = re.fullmatch(r"(.*):(\d+(?:\.\d+)?)-(\d+(?:\.\d+)?)", text)
    if not m:
        return text, 0.0, None
    return m[1], float(m[2]), float(m[3])


def spread(cands, count):
    """`count` of `cands`, evenly spaced."""
    if count >= len(cands):
        return list(cands)
    return [cands[i] for i in np.unique(np.linspace(0, len(cands) - 1, count).round().astype(int))]


def candidates(data, specs, parser, label):
    """Per spec, (recording, the moving windows' start frames) for its range."""
    out = []
    for path, t0, t1 in specs:
        if not os.path.exists(path):
            parser.error(f"{path} does not exist")
        check_size(path)
        cache = preview_cache(data, path)
        if not os.path.exists(cache):
            np.save(cache, preview_diffs(path))
        diffs = np.load(cache)
        if t1 is None:
            t1 = (len(diffs) - SPAN) / FPS
        if not 0 <= t0 < t1:
            parser.error(f"--{label} {path}: needs 0 <= START < END")
        if int(t1 * FPS) + SPAN - 1 >= len(diffs):
            raise SystemExit(f"{path} has {len(diffs)} frames, too few for the time range up to {t1} s")
        out.append((os.path.abspath(path), t0, t1, pick(diffs, t0, t1)))
    return out


def share_out(cands, count):
    """Per candidate list, the windows kept so that `count` remain in all, in
    proportion to the lengths of the lists (largest remainders get the rest)."""
    total = sum(len(c) for c in cands)
    if count is None or count >= total:
        return [list(c) for c in cands]
    quota = [count * len(c) / total for c in cands]
    base = [int(q) for q in quota]
    for i in sorted(range(len(cands)), key=lambda i: quota[i] - base[i], reverse=True)[: count - sum(base)]:
        base[i] += 1
    return [spread(c, n) for c, n in zip(cands, base)]


def main():
    parser = root_arg(argparse.ArgumentParser())
    parser.add_argument("--train", action="append", required=True, type=spec, metavar="PATH[:START-END]")
    parser.add_argument("--test", action="append", required=True, type=spec, metavar="PATH[:START-END]")
    parser.add_argument("--train-windows", type=int, metavar="N")
    parser.add_argument("--test-windows", type=int, metavar="N")
    args = parser.parse_args()
    for name, count in (("train", args.train_windows), ("test", args.test_windows)):
        if count is not None and count < 1:
            parser.error(f"--{name}-windows needs at least 1")
    data = f"{args.root}/data"
    os.makedirs(data, exist_ok=True)

    found = {"train": candidates(data, args.train, parser, "train"), "test": candidates(data, args.test, parser, "test")}
    for name in found:
        for path, t0, t1, ks in found[name]:
            if not ks:
                raise SystemExit(f"no moving windows in {path} from {t0} to {t1} s ({name})")
    ranges = [(p, t0, t1) for name in found for p, t0, t1, _ in found[name]]
    for i, (p, a0, a1) in enumerate(ranges):
        for q, b0, b1 in ranges[:i]:
            if p == q and a0 < b1 and b0 < a1:
                parser.error(f"two time ranges of {p} overlap")

    split = {}
    for name, count in (("train", args.train_windows), ("test", args.test_windows)):
        kept = share_out([ks for *_, ks in found[name]], count)
        split[name] = [(p, k) for (p, *_), ks in zip(found[name], kept) for k in ks]
        print(len(split[name]), name, "windows")
    recordings = sorted({p for ws in split.values() for p, _ in ws})
    split = {name: [(recordings.index(p), k) for p, k in ws] for name, ws in split.items()}

    want = [{} for _ in recordings]
    for name, ws in split.items():
        for j, (r, k) in enumerate(ws):
            for o in range(SPAN):
                if k + o in want[r]:
                    raise SystemExit(f"two windows of {recordings[r]} share frames")
                want[r][k + o] = (name, j, o)
    # teacher.py would otherwise resume the targets and scores of the old windows
    for stale in ("train_teacher.done", "teacher_scores.json"):
        if os.path.exists(f"{data}/{stale}"):
            os.remove(f"{data}/{stale}")
    arrays = {
        name: np.lib.format.open_memmap(f"{data}/{name}.npy", "w+", np.uint8, (len(ws), SPAN, H, W, 3))
        for name, ws in split.items()
    }
    for r, path in enumerate(recordings):
        p = frames(path)
        n, last, i = H * W * 3, max(want[r]), 0
        while i <= last:
            b = p.stdout.read(n)
            if len(b) < n:
                break
            if i in want[r]:
                name, j, o = want[r][i]
                arrays[name][j, o] = np.frombuffer(b, np.uint8).reshape(H, W, 3)
            i += 1
        p.kill()
        if i <= last:
            raise SystemExit(f"{path} ended at frame {i}, before frame {last}")
        print(path, "decoded up to frame", i, flush=True)
    for a in arrays.values():
        a.flush()
    np.save(f"{data}/index.npy", np.array(split["train"] + [(-1, -1)] + split["test"]))
    with open(f"{data}/recordings.json", "w") as f:
        json.dump(recordings, f, indent=1)


if __name__ == "__main__":
    main()
