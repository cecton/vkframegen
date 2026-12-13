# Training the `tiny` network

The layer's own frame-generation model, `VKFRAMEGEN_MODEL=tiny`. This
directory holds everything needed to train it again: the model, the scripts
from a gameplay recording to the weights the shaders embed, and the shipped
checkpoint.

## The model

TinyIFNet (`student.py`) has RIFE's coarse-to-fine structure, shrunk to the
layer's budget, with two additions taken from how the LSFG shaders are wired:

- **A per-frame feature encoder.** Each frame is averaged to half size, then
  turned into a pyramid of four learned feature channels at 1/4, 1/8, 1/16
  and 1/32 of its size (a stride-2 and a residual convolution per level). The
  engine encodes each real frame once, when it arrives, and keeps the last two
  frames' features, so a frame is encoded once although two frame pairs use
  it.
- **A timestep input.** The network generates the frame at any time `t`
  between the previous frame (`t = 0`) and the next one (`t = 1`), so it
  serves every multiplier: x2 at 1/2, x3 at 1/3 and 2/3, x4 at 1/4, 1/2 and
  3/4.

Four blocks then estimate, from 1/32 to 1/4 of the frame, two motion fields
(where each pixel of the generated frame comes from in the previous frame, and
in the next one) and a blend mask, each block reading both frames' features
warped by the estimate of the block before, that estimate, and `t`. The
generated frame is both frames warped by their motion field and blended by the
mask. The blocks depend on `t`, so they run once per generated frame; the only
full-resolution work is the encoder's first average and that final warp and
blend.

`shaders/fgi/src/tiny.rs` runs the same network as compute shaders, and
`tests/tiny_parity.rs` checks the engine against PyTorch.

## Model card

|               |                                                                                                                                                                                          |
| ------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Parameters    | 46,936                                                                                                                                                                                   |
| Cost at 1080p | 0.045 G multiply-adds per real frame (the encoder), 0.36 G per generated frame                                                                                                           |
| Engine time   | GPU time per real frame on an RX 6900 XT, generated frames included (`cargo xtask eval`): x2 348 µs, x3 664 µs, x4 992 µs (LSFG: 404, 711, 1004 µs; at flow scale 0.5: 290, 533, 760 µs) |
| Output        | the frame at any time between two real frames (every multiplier)                                                                                                                         |
| Training data | 345 windows of five consecutive frames from one 1080p 120 fps Helldivers 2 recording (minutes 0.5 to 9.8)                                                                                |
| Teacher       | RIFE 4.6 (Practical-RIFE, MIT): its motion fields and mask guide training                                                                                                                |
| Training      | 60 minutes on the RX 6900 XT, 92,679 steps (`models/result.json` has the log)                                                                                                            |

Each window gives six training cases (`common.CASES`): the frames 2 apart with
the one between (x2 at 60 fps), 3 apart with the two between (x3 at 40 fps),
and 4 apart with the three between (x4 at 30 fps). Training draws the x2 case
40% of the time, as x2 is the default.

Quality on 57 held-out windows of the same recording (minutes 10 to 11.7),
PSNR in dB to the real frame, rows 48 to 1072 (the recording's performance
overlay strip is left out). `tiny` and the LSFG shaders are scored through the
engine at 1080p by `cargo xtask eval`, RIFE 4.6 in PyTorch by `teacher.py`:

| case        | repeat previous | blend | `tiny` | LSFG  | LSFG, flow scale 0.5 | RIFE 4.6 |
| ----------- | --------------- | ----- | ------ | ----- | -------------------- | -------- |
| x2, t = 1/2 | 24.49           | 26.67 | 28.77  | 30.14 | 29.22                | 30.64    |
| x3, t = 1/3 | 24.49           | 25.78 | 27.20  | 28.85 | 28.15                | 28.94    |
| x3, t = 2/3 | 22.70           | 25.95 | 27.64  | 29.10 | 28.33                | 29.16    |
| x4, t = 1/4 | 24.49           | 25.45 | 26.55  | 28.02 | 27.59                | 27.82    |
| x4, t = 1/2 | 22.70           | 24.84 | 26.28  | 27.38 | 26.82                | 27.61    |
| x4, t = 3/4 | 21.82           | 25.88 | 27.02  | 28.40 | 27.89                | 28.34    |

The blend is `(1 - t)` of the previous frame plus `t` of the next. RIFE 4.6
does about 240 times the multiply-adds of a generated frame (87.6 G against
0.36 G at 1080p) and takes ~16 ms per frame in ncnn's Vulkan path. The
engine's `tiny` scores within 0.01 dB of the PyTorch model in every case, so
the PyTorch numbers of training (`models/result.json`) hold at 1080p.

**LSFG is clearly ahead on quality**: 1.1 to 1.7 dB above `tiny` at full flow
scale, and within 0.5 dB of RIFE 4.6 at x2 and within 0.25 dB at x3 and x4
(ahead of it at x4's t = 1/4 and 3/4). `tiny` is a little faster than LSFG at
full flow scale, but LSFG at flow scale 0.5 is both faster than `tiny` and
0.45 to 1.05 dB better. So on this recording `tiny` is not a better choice
than LSFG; what it offers is that it needs no `Lossless.dll` and that its
training is open. The scores are of one game, the one `tiny` was trained on
and LSFG was not.

The previous `tiny`, without encoder or timestep (x2 only, 30 minutes of
training on triplets), scored 28.73 dB at x2 and 26.24 dB at x4's t = 1/2 on
these windows: the encoder brings no measurable quality at x2 on this data;
the timestep brings the other multipliers.

Known limits:

- One game, one recording. The test windows are later moments of that same
  recording, so the scores say nothing about other games yet.
- Still improving when training stopped: a longer run would likely score
  higher.
- Trained at sizes that are multiples of 64. At other sizes (1080p) the engine
  rounds the pyramid up and pads with zeros at the bottom edge, where PyTorch
  pads by repeating the last row. The parity test only covers a 384×256 crop,
  but `cargo xtask eval` shows the difference does not matter on 1080p frames.

## Setup

A Python 3.14 virtual environment with the ROCm build of PyTorch, outside the
repository:

```sh
python3.14 -m venv ~/.cache/vkfg-train/venv
~/.cache/vkfg-train/venv/bin/pip install --no-deps \
    --extra-index-url https://download.pytorch.org/whl/rocm7.14 -r train/requirements.txt
```

`requirements.txt` pins the device library of the RX 6800/6900 family
(`rocm-sdk-device-gfx1030`). Installing PyTorch's ROCm build with its default
dependencies pulls the libraries of every GPU family, several GB each. On
other AMD GPUs, pin that GPU's `rocm-sdk-device-gfx*` package instead. The
scripts use the `cuda` device, which PyTorch's CUDA build also provides on
NVIDIA cards, but only the ROCm setup has been tried. The dataset step also
needs `ffmpeg` and `ffprobe` on the `PATH`.

The dataset, teacher, training and fixture scripts take their working
directory from `--root DIR` or `VKFG_TRAIN_ROOT`. Data, teacher and runs live
there, not in the repository: the shipped model's data takes about 22 GB.

## Teacher

RIFE 4.6 from the Practical-RIFE project (MIT licence), as packaged by the
Bash2X/RIFE-Models mirror:

```sh
mkdir -p "$VKFG_TRAIN_ROOT/rife46" && cd "$VKFG_TRAIN_ROOT/rife46"
curl -L -o RIFE_v4.6.zip https://huggingface.co/Bash2X/RIFE-Models/resolve/main/RIFE_v4.6.zip
sha256sum RIFE_v4.6.zip   # 9ca89704081b666c781c597a76e958f3b64ce2bc6129e9b6e53ec2e55bbbfe41
unzip RIFE_v4.6.zip       # IFNet_HDv3.py and flownet.pkl, which common.teacher loads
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
- Near-lossless encoding: the model learns the encoder's artefacts too.
- No performance overlay, which the layer never sees in a game. The shipped
  model's recording has one in its top 48 rows, so the scores leave those rows
  out (`common.ROWS`) and the training crops start below them.

The shipped model's recording is `Video_2026-10-21_13-32-59.mp4`: a Steam
recording under Gamescope, 13 min 16 s, H.264 at 80 Mbit/s. It is not in the
repository.

## Pipeline

```sh
cd train
export VKFG_TRAIN_ROOT=~/Recordings/vkfg
export TMPDIR=...                 # a disk with room: ffmpeg, MIOpen and PyTorch write there
python dataset.py --train REC.mp4 --train REC2.mp4:30-590 --test REC3.mp4 \
    --train-windows 1500 --test-windows 150   # data/{train,test,index}.npy
python teacher.py                 # data/train_teacher.npy, RIFE 4.6's targets per case; rerun it to resume after an interruption (delete the .npy and .done to start over)
python train.py NAME              # runs/NAME/{model.pt,result.json}, 60 min by default
cp "$VKFG_TRAIN_ROOT/runs/NAME/model.pt" models/tiny.pt
cp "$VKFG_TRAIN_ROOT/runs/NAME/result.json" models/result.json
python export.py models/tiny.pt   # shaders/fgi/src/tiny_weights.rs
python fixture.py                 # tests/data/tiny/
cd .. && cargo xtask shaders && cargo test --release --lib \
    && VKFRAMEGEN_REQUIRE_GPU=1 cargo test --release --test tiny_parity
cargo xtask eval --out eval.json   # quality and speed of the models, through the engine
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
  `--chans`, `--nres` and `--feat` change the network's shape, but the
  shaders are written for the default one, and `export.py` refuses any other.
- Rerun `export.py` and `fixture.py` together: the fixture's expected frames
  are the PyTorch model's output.

Training uses the whole GPU for its duration: do not run a game or a GPU test
alongside it.
