# Training the `tiny` network

The layer's own frame-generation model, `VKFRAMEGEN_MODEL=tiny`. This
directory holds everything needed to train it again: the model, the scripts
from a gameplay recording to the weights the shaders embed, and the shipped
checkpoint.

## The model

TinyIFNet (`student.py`) has RIFE's coarse-to-fine structure, shrunk to the
layer's budget, with three additions taken from how the LSFG shaders are wired:

- **A per-frame feature encoder.** Each frame is averaged to half size, then
  turned into a pyramid of eight learned feature channels at 1/4, 1/8, 1/16
  and 1/32 of its size (a stride-2 and a residual convolution per level). The
  engine encodes each real frame once, when it arrives, and keeps the last two
  frames' features, so a frame is encoded once although two frame pairs use
  it.
- **A timestep input.** The network generates the frame at any time `t`
  between the previous frame (`t = 0`) and the next one (`t = 1`), so it
  serves every multiplier: x2 at 1/2, x3 at 1/3 and 2/3, x4 at 1/4, 1/2 and
  3/4.
- **A local correlation.** Each block also reads, for every offset `d` of a
  3×3 neighbourhood, the mean over channels of `a(x - d) * b(x + d)` of the
  two frames' (warped) features: how flow networks find motion, which plain
  convolutions on stacked features estimate poorly (see Experiments).

Four blocks then estimate, from 1/32 to 1/4 of the frame, two motion fields
(where each pixel of the generated frame comes from in the previous frame, and
in the next one) and a blend mask, each block reading both frames' features
warped by the estimate of the block before, that estimate, and `t`. The
generated frame is both frames warped by their motion field and blended by the
mask; in the engine the pixels that are static in the two frames are then
copied from the first input frame (below). The blocks depend on `t`, so they run once per generated
frame; the only full-resolution work is the encoder's first average, the static
map (once per real frame) and that final warp, blend and copy.

`shaders/fgi/src/tiny.rs` runs the same network as compute shaders, and
`tests/tiny_parity.rs` checks the engine against PyTorch.

## Model card

|               |                                                                                                                                                                                                                                                                                                                                                                                                                               |
| ------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Parameters    | 62,356                                                                                                                                                                                                                                                                                                                                                                                                                        |
| Cost at 1080p | 0.15 G multiply-adds per real frame (the encoder), 0.47 G per generated frame (convolutions only)                                                                                                                                                                                                                                                                                                                             |
| Engine time   | GPU time per real frame on an idle RX 6900 XT, generated frames included (`cargo xtask eval --lsfg`): x2 328 µs, x3 581 µs, x4 849 µs, with the static copy (325, 578, 845 µs with `STATIC_COPY` off; `tiny_still` runs either way); at flow scale 0.5 255, 436, 635 µs (255, 434, 630 µs without). LSFG in the same run: 406, 716, 1012 µs; at flow scale 0.5: 292, 533, 765 µs. The previous shape took 348, 664 and 992 µs |
| VRAM at 1080p | 33.6 MiB for its own images, 10.7 MiB at flow scale 0.5 (LSFG: 36.7 MiB, 9.6 MiB at flow scale 0.5), plus the frame copies every model keeps: two input frames and one output frame per generated frame, about 16 MiB each (8 MiB with `VKFRAMEGEN_HDR=1`)                                                                                                                                                                    |
| Output        | the frame at any time between two real frames (every multiplier)                                                                                                                                                                                                                                                                                                                                                              |
| Training data | 340 windows of five consecutive frames from two 1080p 120 fps recordings (the v4 dataset): 177 from Helldivers 2 (minutes 0.5 to 9.8) and 163 from Subnautica 2 (minutes 0 to 14.7)                                                                                                                                                                                                                                           |
| Teacher       | RIFE 4.6 (Practical-RIFE, MIT): its motion fields and mask guide training                                                                                                                                                                                                                                                                                                                                                     |
| Training      | 6 hours on the RX 6900 XT, 486,381 steps, `--feat 8 --corr 1 --mask-w 0` (`models/result.json` has the log)                                                                                                                                                                                                                                                                                                                   |

Each window gives six training cases (`common.CASES`): the frames 2 apart with
the one between (x2 at 60 fps), 3 apart with the two between (x3 at 40 fps),
and 4 apart with the three between (x4 at 30 fps). Training draws the x2 case
40% of the time, as x2 is the default.

Quality on 57 held-out windows of the Helldivers 2 recording (minutes 10 to 11.7),
PSNR in dB to the real frame, rows 48 to 1072 (the recording's performance
overlay strip is left out). `tiny` and the LSFG shaders are scored through the
engine at 1080p by `cargo xtask eval --lsfg`, RIFE 4.6 in PyTorch by `teacher.py`. The
`tiny` columns of this table were scored before the static copy (below) was
added, so they are without it; the 150-window table in [`README.md`](../README.md)
is with it:

| case        | repeat previous | blend | `tiny` | `tiny`, flow scale 0.5 | LSFG  | LSFG, flow scale 0.5 | RIFE 4.6 |
| ----------- | --------------- | ----- | ------ | ---------------------- | ----- | -------------------- | -------- |
| x2, t = 1/2 | 24.49           | 26.67 | 29.99  | 28.86                  | 30.14 | 29.22                | 30.64    |
| x3, t = 1/3 | 24.49           | 25.78 | 28.49  | 27.53                  | 28.85 | 28.15                | 28.94    |
| x3, t = 2/3 | 22.70           | 25.95 | 28.86  | 27.88                  | 29.10 | 28.33                | 29.16    |
| x4, t = 1/4 | 24.49           | 25.45 | 27.71  | 26.89                  | 28.02 | 27.59                | 27.82    |
| x4, t = 1/2 | 22.70           | 24.84 | 27.19  | 26.47                  | 27.38 | 26.82                | 27.61    |
| x4, t = 3/4 | 21.82           | 25.88 | 28.09  | 27.38                  | 28.40 | 27.89                | 28.34    |

The blend is `(1 - t)` of the previous frame plus `t` of the next. RIFE 4.6
does about 190 times the multiply-adds of a generated frame (87.6 G against
0.47 G at 1080p) and takes ~16 ms per frame in ncnn's Vulkan path. The
engine's `tiny`, without the static copy, scores within 0.04 dB of the PyTorch
model in every case on v3's 150 windows, so the PyTorch numbers of training
(`models/result.json`) hold at 1080p for that version.

**LSFG is still ahead on quality**, by 0.15 dB at x2 and 0.19 to 0.36 dB at
x3 and x4, at full flow scale; `tiny` is within 0.11 dB of RIFE 4.6 at x4's
t = 1/4 and 0.65 dB at x2. On these windows it beats LSFG at flow scale 0.5 in
every case (by 0.12 to 0.77 dB), for 12% more GPU time at x2 (with the static
copy; LSFG at flow scale 0.5 takes 8% and 10% less than `tiny` at full scale
at x3 and x4). Against LSFG at full flow scale `tiny` takes 16 to 19% less GPU
time (with the copy). What it offers over LSFG at full flow scale is that it is
faster, needs no `Lossless.dll` and that its training is open.
The scores are of one game, Helldivers 2, which `tiny` was trained on and LSFG was not.

At flow scale 0.5 the engine runs the same network on both frames reduced
twice by a box filter and upsamples its motion ×8 to warp the full frames
(`TinyIFNet.forward`'s `scale`; only 1, 0.5 and 0.25 keep the exact pyramid
it was trained on, so the engine takes the nearest). On these windows that
costs 1.13 dB at x2 and 0.71 to 0.98 dB at x3 and x4, 0.35 to 0.7 dB below
LSFG at flow scale 0.5, for 22 to 25% less GPU time than `tiny` at full scale (with the static copy
below, on the 150 windows of [`README.md`](../README.md): 0.45 to 0.55 dB, 22 to 25% less). It
was trained at 1080p only: at 1440p or 4K, where motion spans more pixels,
the reduced frame is closer to what it was trained on, but no recording at
those sizes has been scored yet.

A static HUD blurs because the motion field is too coarse for a line a few
pixels wide, which takes the background's motion. `tiny_blend` therefore
copies the pixel of the previous frame where the two real frames differ by
at most 2/255 on every channel over its 3×3 neighbourhood, fading to the
warped pixel at 8/255 (`STATIC_COPY` in `tiny.rs`; `static_copy=True` in
`TinyIFNet.forward`, off in training and on in `fixture.py`). It needs no
retraining. On 150 held-out windows at x2, over the pixels that stay static
through the five frames (33.5% of the scored ones, still scenery included),
it raises `tiny` from 43.33 to 49.99 dB (LSFG 47.84) and, at flow scale
0.5, from 39.56 to 48.28 dB (LSFG at 0.5: 44.62); the whole frame gains 0.15
and 0.45 dB. Turning it off saves 0 to 5 µs per real frame, because the
static map (`tiny_still`) is computed once per real frame either way. It does not help
semi-transparent or animated HUD elements, whose pixels change between
frames. The thresholds were not checked on the `VKFRAMEGEN_HDR=1` path, where
frames are floating point. `compare.py`, `probes.py` and `train.py` still
score with the copy off.

The background next to a static HUD still picks up its colour, where a warp
samples a HUD pixel. `STATIC_OCCLUDE` (`static_occlude` in
`TinyIFNet.forward`) was tried for this and is off: it weights each frame's
warp by one minus the static map at its source, on the grounds that with
linear motion the other frame's source is usually on the background. On the
same 150 windows it lowers every score: with it on,
`tiny` loses 0.02 to 0.03 dB over the whole frame (0.03 to 0.05 at flow scale
0.5), 0.08 to 0.12 dB on the ring of moving pixels within 8 pixels of a
static one (`cargo xtask eval`'s third table; 0.08 to 0.14 at 0.5), and 0.20
to 0.46 dB on the static pixels (0.30 to 0.63 at 0.5), for 3 to 12 µs per
real frame at x2 to x4. The static map marks still scenery as well as HUD (a third
of the scored pixels), and a moving object's background often lies in such
still scenery: where a moving object uncovers that background, the still
source is the correct one, and turning away from it pushes the moving object
into it.

The previous `tiny`, without encoder or timestep (x2 only, 30 minutes of
training on triplets), scored 28.73 dB at x2 and 26.24 dB at x4's t = 1/2 on
these windows: the encoder brings no measurable quality at x2 on this data;
the timestep brings the other multipliers.

Known limits:

- Two games, one recording each (Helldivers 2 and Subnautica 2). The table
  above is of later moments of the Helldivers 2 recording; the 150 windows of
  [`README.md`](../README.md) add another Helldivers 2 session and a game it
  never saw (Species: Unknown).
- Still improving when training stopped: a longer run would likely score
  higher.
- Trained at sizes that are multiples of 64. At other sizes the engine rounds
  the pyramid up and pads with zeros at the bottom and right edges, where
  PyTorch pads by repeating the last row and column. At 1080p only the bottom
  edge is padded (1920 is a multiple of 64, 1080 is not). The parity test only
  covers a 384×256 crop, but `cargo xtask eval` shows the difference does not
  matter on 1080p frames.

## Setup

A Python 3.14 virtual environment with the ROCm build of PyTorch, outside the
repository (run the `pip` line from the repository root):

```sh
python3.14 -m venv ~/vkfg-train-venv    # any path; a venv hard-codes it, so move it by recreating it
~/vkfg-train-venv/bin/pip install --no-deps \
    --extra-index-url https://download.pytorch.org/whl/rocm7.14 -r train/requirements.txt
```

`requirements.txt` pins the device library of the RX 6800/6900 family
(`rocm-sdk-device-gfx1030`). Installing PyTorch's ROCm build with its default
dependencies pulls the libraries of every GPU family, several GB each. On
other AMD GPUs, pin that GPU's `rocm-sdk-device-gfx*` package instead. The
scripts use the `cuda` device, which PyTorch's CUDA build also provides on
NVIDIA cards, but only the ROCm setup has been tried. The dataset step also
needs `ffmpeg` and `ffprobe` on the `PATH`.

The dataset, teacher, training, fixture, `compare.py` and `probes.py` scripts
take their working directory from `--root DIR` or `VKFG_TRAIN_ROOT`. Data,
teacher and runs live there, not in the repository: the shipped model's data
takes about 23 GB.

## Teacher

RIFE 4.6 from the Practical-RIFE project (MIT licence), as packaged by the
Bash2X/RIFE-Models mirror. Each root the scripts use needs its own `rife46/`,
since `common.teacher` reads `{root}/rife46`: `$VKFG_TRAIN_ROOT` for the
Pipeline, and `v2`, `v3` and `v4` for the experiments. The commands download it into
`$VKFG_TRAIN_ROOT` and link it into the experiment roots (or copy it):

```sh
mkdir -p "$VKFG_TRAIN_ROOT/rife46" && cd "$VKFG_TRAIN_ROOT/rife46"
curl -L -o RIFE_v4.6.zip https://huggingface.co/Bash2X/RIFE-Models/resolve/main/RIFE_v4.6.zip
sha256sum RIFE_v4.6.zip   # 9ca89704081b666c781c597a76e958f3b64ce2bc6129e9b6e53ec2e55bbbfe41
unzip RIFE_v4.6.zip       # IFNet_HDv3.py and flownet.pkl, which common.teacher loads
mkdir -p "$VKFG_TRAIN_ROOT/v2" "$VKFG_TRAIN_ROOT/v3" "$VKFG_TRAIN_ROOT/v4"
ln -s "$VKFG_TRAIN_ROOT/rife46" "$VKFG_TRAIN_ROOT/v2/rife46"
ln -s "$VKFG_TRAIN_ROOT/rife46" "$VKFG_TRAIN_ROOT/v3/rife46"
ln -s "$VKFG_TRAIN_ROOT/rife46" "$VKFG_TRAIN_ROOT/v4/rife46"
```

## Recording

A gameplay recording at 1080p and 120 fps: the real frames between two others
are what the model learns to produce, so a 120 fps recording gives training
cases for 60, 40 and 30 fps games. What matters:

- The game must actually render at 120 fps. A frame the game did not render in
  time is a duplicate in the recording, and teaches the model that a frame
  between two others equals a neighbour. `dataset.py` skips windows with a
  repeated frame,
  but a steady 120 fps keeps more of them.
- Varied games: v3 showed that more sessions of one game do not help (its
  five extra Helldivers 2 sessions scored lower from scratch and tied as a
  fine-tune; see "Experiments"). The value of other games is still being
  measured: the 6-hour mix (`r0long`, v4) gained 0.46 to 0.80 dB on Subnautica
  2 and kept Helldivers 2, but at the same 3-hour budget the mix lost 0.17 dB
  on Species: Unknown at x2 (`r0` against the shipped model).
- Near-lossless encoding: the model learns the encoder's artefacts too.
- No performance overlay, which the layer never sees in a game. The Helldivers 2
  recording has one in its top 48 rows, so the scores leave those rows out
  (`common.ROWS`) and the training crops start below them.

The Helldivers 2 recording of the shipped model is `Video_2026-10-21_13-32-59.mp4`:
a Steam recording under Gamescope, 13 min 16 s, H.264 at 80 Mbit/s. Its
Subnautica 2 recording is `Video_2026-12-20_19-28-50.mp4`: 1080p at 120 fps,
20 min 12 s; the v4 dataset trains on its first 14.7 minutes and tests on the
last five. Neither is in the repository.

## Pipeline

This recipe builds the default root, `$VKFG_TRAIN_ROOT`, which every script
that takes `--root` uses when it is not given. The experiments below have their own roots
(`$VKFG_TRAIN_ROOT/v2`, `v3`, `v4`).

```sh
cd train
export VKFG_TRAIN_ROOT=~/Recordings/vkfg
export TMPDIR=~/Recordings/tmp    # a disk with room: ffmpeg, MIOpen and PyTorch write there
python dataset.py --train REC.mp4 --train REC2.mp4:30-590 --test REC3.mp4 \
    --train-windows 1500 --test-windows 150   # data/{train,test,index}.npy
python teacher.py                 # data/train_teacher.npy, RIFE 4.6's targets per case; rerun it to resume after an interruption (delete the .npy and .done to start over)
python train.py NAME              # runs/NAME/{model.pt,result.json}, 60 min by default
cp "$VKFG_TRAIN_ROOT/runs/NAME/model.pt" models/tiny.pt
cp "$VKFG_TRAIN_ROOT/runs/NAME/result.json" models/result.json
python export.py models/tiny.pt   # shaders/fgi/src/tiny_weights.rs
python fixture.py --root "$VKFG_TRAIN_ROOT/v2"   # tests/data/tiny/, from v2's Helldivers 2 window: v2 is built in "Datasets of the experiments"
cd .. && cargo xtask shaders --lsfg && cargo test --release --lib \
    && VKFRAMEGEN_REQUIRE_GPU=1 cargo test --release --test tiny_parity
cargo xtask eval --lsfg --out eval.json   # quality and speed of the models, through the engine
```

- `dataset.py` takes any number of `--train` and `--test` recordings, each
  with an optional time range (`PATH:START-END`, in seconds; the whole
  recording otherwise). A window is kept only when all four of its steps
  move, and the next one is taken at least 1.5 s later. `--train-windows`
  and `--test-windows` keep that many windows in all, evenly spaced among the moving windows
  and shared between the recordings in proportion to their moving windows.
  Hold out whole recordings (another session, another game) as the test set
  to measure generalisation; to test on the same recording, give its test
  range apart from its training one. `index.npy` and `recordings.json` say
  which recording each window came from. A decode pass reads a recording
  from its start to its last wanted frame, which takes about as long as
  playing it at several times real speed.
- `train.py` trains for `--seconds` of wall-clock time, so a faster GPU makes
  more steps in the same budget. `--init MODEL.pt` starts from a saved
  `state_dict` instead of random weights, to fine-tune it; then pass a lower
  `--lr` than the default 3e-4, the starting learning rate. `--levels`,
  `--chans`, `--nres`, `--feat` and `--corr` change the network's shape, but
  the shaders are written for `--feat 8 --corr 1` with the default levels,
  `--chans` and `--nres`, and `export.py` refuses any other (it reads the
  shape from the checkpoint, not from a `result.json`). `--corr R` gives each block the local correlation of
  its two frames' features over a (2R+1)² neighbourhood, the channel mean of
  `a(x - d) * b(x + d)`; `--mask-w` (default 0.1) weighs the term that pulls
  the mask towards RIFE's. `--aug P` (default 0) gives each crop, with
  probability P, one random photometric change shared by its three frames:
  contrast lowered to 0.4 to 1 times around the crop's mean, a gamma of 0.7 to
  1.4, up to half of the colour replaced by luma, and half the time a Gaussian
  blur of sigma 0 to 1.5 px. It makes sharp footage look like soft,
  low-contrast footage; no pixel moves, so the teacher's targets stay valid.
- `compare.py MODEL.pt ...` scores checkpoints and the blend on
  `data/test.npy`, per case and split by recording, in PyTorch: the way to
  rank models whose shaders do not exist. `probes.py motion MODEL.pt` and
  `probes.py oracle` are the two diagnostics of "Experiments".
- Rerun `export.py` and `fixture.py --root "$VKFG_TRAIN_ROOT/v2"` together (the frames are credited to v2's recording): the fixture's expected frames
  are the PyTorch model's output.

### Datasets of the experiments

```sh
REC=~/Recordings                  # the recordings' directory
# each experiment has its own root, $VKFG_TRAIN_ROOT/v2, /v3 or /v4: the data goes
# under it, and every later script of that experiment takes the same --root
# v2, the previously shipped model's: one recording, two time ranges (345 / 57 windows)
python dataset.py --root "$VKFG_TRAIN_ROOT/v2" --train $REC/Video_2026-10-21_13-32-59.mp4:30-590 --test $REC/Video_2026-10-21_13-32-59.mp4:600-700
python teacher.py --root "$VKFG_TRAIN_ROOT/v2"
# v3: six Helldivers 2 sessions to train, held out: the 23 Nov session and a
# Species: Unknown one
python dataset.py --root "$VKFG_TRAIN_ROOT/v3" --train-windows 1500 --test-windows 150 \
    --train $REC/Video_2026-10-21_13-32-59.mp4 --train $REC/Video_2026-10-31_13-43-53_cut.mp4 \
    --train $REC/Video_2026-11-01_16-05-31_cut.mp4 --train $REC/Video_2026-11-01_17-58-30.mp4 \
    --train $REC/Video_2026-11-05_15-11-27.mp4 --train $REC/Video_2026-11-05_15-49-50.mp4 \
    --test $REC/Video_2026-11-23_15-18-04_cut.mp4 --test $REC/Video_2026-11-09_16-11-28.mp4:600-3200
python teacher.py --root "$VKFG_TRAIN_ROOT/v3"
# v4, the shipped model's: v2's Helldivers 2 range and Subnautica 2 (177 / 163 train windows), held
# out: the last five minutes of the Subnautica 2 recording (110 windows)
python dataset.py --root "$VKFG_TRAIN_ROOT/v4" --train-windows 340 --test-windows 150 \
    --train $REC/Video_2026-10-21_13-32-59.mp4:30-590 --train $REC/Video_2026-12-20_19-28-50.mp4:0-880 \
    --test $REC/Video_2026-12-20_19-28-50.mp4:900-1212
python teacher.py --root "$VKFG_TRAIN_ROOT/v4"
```

v2 takes 22 GB, v4 23 GB, v3 about 98 GB with its teacher targets. v3 is bigger
than the page cache, so training read the disk and made 3.5 steps/s instead of
25: train on v2 unless the data is what is being tested.

Training uses the whole GPU for its duration: do not run a game or a GPU test
alongside it.

## Experiments

Scores are the PSNR in dB at x2 (t = 1/2) unless said otherwise, rows 48 to
1072.

- **More data from scratch did not help.** v3 (1500 windows of six
  recordings, 6 h, 78,511 steps) scored 31.14 dB on its test set (150 windows:
  Species: Unknown, a game it never saw, and the 23 Nov Helldivers 2
  session), the previously shipped `tiny` (345 windows of one recording) 31.84, the blend
  30.10. v3 also lost on its own training recordings, so it underfits: the
  network learns more slowly from mixed recordings, and its time budget went
  to reading the disk.
- **Fine-tuning from the previously shipped weights on v3 ties** (`--init` at `--lr 1e-4`,
  90 min): 31.87 dB, within 0.1 dB of that model in every case. This
  46,936-parameter network does not gain from more data; what helps it is a
  better motion input (below).
- **What limits it.** `probes.py oracle` on v2's test set: RIFE's own flow and
  mask give 30.64 dB at full size and at 1/4 (what `tiny` outputs), 30.46 at
  1/8, and 30.99 with the mask fixed at 0.5. So the output resolution is not
  the limit, and distilling RIFE's mask pulls `tiny` towards something worse
  than a fixed 0.5 mask. `probes.py motion` shows `tiny` 2.06 dB below RIFE on
  the near-static quartile (31.83 against 33.89 dB, flow error 0.33 px) and
  1.52 dB below on the fastest one (24.73 against 26.25, flow error 6.18 px):
  the gap is larger on static content, while the flow error grows with motion.
  `tiny` estimates motion imprecisely, having to guess it from 4 feature
  channels with plain convolutions.
- **Correlation helps.** Giving each block the local correlation of its two
  frames' features is how flow networks find motion. 60 minutes each on v2
  (the control makes 73k steps against the previously shipped model's 93k, so compare the
  rows with the control, not with the README):

  | v2 test set             | params | G MACs per real / generated frame | x2    | x3 1/3 | x3 2/3 | x4 1/4 | x4 1/2 | x4 3/4 |
  | ----------------------- | ------ | --------------------------------- | ----- | ------ | ------ | ------ | ------ | ------ |
  | control (shipped shape) | 46,936 | 0.05 / 0.36                       | 28.29 | 26.84  | 27.27  | 26.21  | 25.97  | 26.69  |
  | `--feat 8 --corr 1`     | 62,356 | 0.15 / 0.47                       | 28.97 | 27.39  | 27.81  | 26.62  | 26.35  | 27.14  |
  | same, `--mask-w 0`      | 62,356 | 0.15 / 0.47                       | 29.08 | 27.70  | 27.92  | 26.93  | 26.51  | 27.13  |
  | previously shipped      |        |                                   | 28.76 | 27.20  | 27.64  | 26.55  | 26.28  | 27.02  |

  `--feat 8` alone or `--corr 1` alone gave nothing; together they leave the
  blend plateau sooner: x2 test score at step 10k is 27.05 dB with the mask
  distillation and 27.56 without it, against 26.80 for the control. On v3's test set
  (75 of its 150 windows, every other one; not comparable with the 150-window
  figures above), x2 and x4's t = 1/2, previously shipped / control /
  `--feat 8 --corr 1 --mask-w 0`:

  | v3 test set          | x2                        | x4 1/2                    |
  | -------------------- | ------------------------- | ------------------------- |
  | Species: Unknown     | 31.88 / 31.61 / **32.02** | 28.48 / 28.30 / **28.72** |
  | Helldivers 2, 23 Nov | 30.98 / 30.78 / **31.37** | 28.07 / 27.95 / **28.38** |

  The cost is about 30% more multiply-adds per generated frame, and three times
  as many per real frame (0.05 to 0.15 G, from `--feat 8`'s encoder), plus a
  few MB of encoder features at 1080p. The G figures count convolutions only
  (`common.count_macs`), not the correlation's products. The shaders turned
  out slower than that suggests at first: through the engine the new shape
  took about 1.7 times the GPU time of the previous one, because the compiler
  kept the tap and input-group loops (weights read from indexed memory) and
  each output group ran in its own thread, fetching the same inputs again.
  Unrolling those loops, and computing every output group in one thread at
  levels 2 to 4, made it faster than the previous shape (see the model card).
- **The 3-hour `--feat 8 --corr 1 --mask-w 0` run on v2** (201,488 steps,
  29.91 dB at x2 on v2's test set) shipped next, and is "shipped" in the
  Subnautica 2 entry below; the weights it replaced (4 feature channels, no
  correlation, 28.76 dB there) are "shipped" in the rows above. Both are in
  the git history.
- **Subnautica 2: retraining on a mix gains there and loses on Helldivers 2,
  so the 3-hour run did not ship.** The shipped `tiny` gains least over the
  blend on Subnautica 2's soft, low-contrast underwater footage.
  Measured on 40 test windows per test set, between frames 0 and 2: Subnautica 2 has half the edge strength of v3's test
  set (mean luma gradient 2.41 against 4.55) and changes less between frames
  (mean |difference| 4.86 against 5.94). It is not faster. Weak features,
  not long motion, are what fail. Two runs on v4, both
  `--feat 8 --corr 1 --mask-w 0`: `r1` fine-tunes the shipped weights
  (`--init models/tiny.pt --lr 1e-4 --seconds 5400`; a GPU page fault killed
  it at 4269 s, so its scores are from the step-96,000 checkpoint, the curve
  flat at 33.2 dB by then), and `r0` trains from scratch (`--seconds 10800`,
  225,601 steps). `compare.py`, x2 / x4 t = 1/2, shipped / `r1` / `r0`:

  | test set                      | x2                        | x4 1/2                    |
  | ----------------------------- | ------------------------- | ------------------------- |
  | Subnautica 2 (v4, 110)        | 32.86 / 33.21 / **33.32** | 30.08 / 30.32 / **30.35** |
  | Helldivers 2, 23 Nov (v3, 74) | **32.13** / 31.91 / 31.97 | **29.33** / 29.05 / 29.10 |
  | Species: Unknown (v3, 76)     | **33.47** / 33.45 / 33.30 | **30.55** / 30.50 / 30.42 |

  Both gain 0.1 to 0.5 dB on Subnautica 2 in every case and lose 0.15 to 0.36
  dB on the 23 Nov Helldivers 2 session in every case, past the 0.1 dB a new
  model may lose on v3 to ship. The shortfall was steps: `r0` saw Helldivers 2
  in about half of its 225k steps, against all 201k of the shipped model's,
  and doubling its time recovers Helldivers 2 (`r0long`, below). Whether
  capacity also limits it is untested: no wider network has been trained.
  Through the engine on the Subnautica 2 eval root (`sn2`, 110
  windows, the v4 test set's `data/test.npy` again, x2, with the static
  copy), shipped / `r0` / LSFG: whole frame
  33.18 / 33.49 / 33.97 dB, static pixels (38% of the scored ones) 49.51 /
  49.61 / 46.07, ring around them (26%) 33.69 / 33.86 / 35.06. The ring is
  where `tiny` loses most to LSFG, and barely beats the blend (33.58).
- **Six hours on v4 ships; augmentation does not help.** Two runs of
  `--seconds 21600`, `--feat 8 --corr 1 --mask-w 0`, from scratch: `r0long`
  (486,381 steps, about 250k of them on Helldivers 2) and `aug`, the same
  with `--aug 0.5` (465,000 steps). `compare.py`, x2 / x4 t = 1/2, the
  previously shipped model / `r0` / `r0long` / `aug`:

  | test set                      | x2                                | x4 1/2                            |
  | ----------------------------- | --------------------------------- | --------------------------------- |
  | Subnautica 2 (v4, 110)        | 32.86 / 33.32 / **33.66** / 33.47 | 30.08 / 30.35 / **30.60** / 30.57 |
  | Helldivers 2, 23 Nov (v3, 74) | 32.13 / 31.97 / **32.35** / 32.07 | 29.33 / 29.10 / **29.46** / 29.21 |
  | Species: Unknown (v3, 76)     | 33.47 / 33.30 / **33.51** / 33.48 | 30.55 / 30.42 / **30.77** / 30.53 |

  `r0long` beats the previously shipped model in every case of both test
  sets (by 0.46 to 0.80 dB on Subnautica 2, 0.04 to 0.22 dB on the 23 Nov
  session, 0.04 to 0.26 dB on Species: Unknown), so it shipped. Its curve
  still rose at the end (33.56 dB at step 400k, 33.66 at 486k). `aug` trails
  it everywhere and loses up to 0.19 dB to the previously shipped model on the
  23 Nov session (x4 t = 1/4): at the same budget, making sharp footage look
  soft costs more than it teaches. Through the engine at x2, with the copy,
  `r0long` against the previously shipped model: on `sn2` 33.70 dB whole frame
  (+0.52 over the 33.18 above), 50.44 static, 34.38 ring (LSFG 35.06); on v3's
  150 windows 33.05 (+0.01), 49.99 static (+0.14), 35.04 ring (-0.02).
- **Shipped:** `models/tiny.pt` is `r0long`. **Reproduce it:** with the v4
  dataset and teacher built (see
  [Datasets of the experiments](#datasets-of-the-experiments)):

  ```sh
  python train.py r0long --root "$VKFG_TRAIN_ROOT/v4" --feat 8 --corr 1 --mask-w 0 --seconds 21600
  ```

  A run on another GPU or with another step count will not match it exactly.
- **Not tried:** `--corr 2`, and a sixth pyramid level for fast motion (it
  needs padding to 128, `common.pad64` pads to 64).

## New machine

1. Clone the repository and create the venv (Setup), at any path.
2. Copy the recordings (`rsync`): nothing can be rebuilt without them.
3. To skip the slow steps, also copy `$VKFG_TRAIN_ROOT/v4/data` (23 GB, the
   shipped model's) and
   `$VKFG_TRAIN_ROOT/rife46/` and link it into `v2`, `v3` and `v4` as in "Teacher",
   or download RIFE with the commands of "Teacher" (which also links it). Otherwise run `dataset.py` (see
   the command lines above) and `teacher.py`, which takes hours. A copied cache without `data/train_teacher.done` needs
   that file to contain the number of train windows (340 for v4, 345 for v2).
4. `Lossless.dll` comes from the Steam install of that machine: it is only
   needed for the `lsfg` model and `cargo xtask eval --lsfg`.
5. From `train/`, with `TMPDIR` pointing at a disk with room, `train.py --root
   "$VKFG_TRAIN_ROOT/v4" NAME --feat 8 --corr 1 --mask-w 0 --seconds 21600`
   repeats the shipped run, and `compare.py --root
   "$VKFG_TRAIN_ROOT/v4" "$VKFG_TRAIN_ROOT/v4/runs/NAME/model.pt" models/tiny.pt`
   ranks it against `models/tiny.pt` (also score it on `v3`). A longer run
   is expected to score higher: the curve was still rising when it stopped.
