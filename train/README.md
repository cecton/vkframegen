# Training the `tiny` network

The layer's own frame-generation model, `VKFRAMEGEN_MODEL=tiny`. This
directory holds everything needed to train it again: the model, the scripts
from a gameplay recording to the weights the shaders embed, and the shipped
checkpoint.

## The model

TinyIFNet (`student.py`) has RIFE's coarse-to-fine structure, shrunk to the
layer's budget. Both frames are averaged down a pyramid to 1/32 of their size;
four blocks then estimate, from 1/32 to 1/4 of the frame, two motion fields
(where each pixel of the middle frame comes from in the previous frame, and in
the next one) and a blend mask, each block refining the estimate of the one
before. The middle frame is both frames warped by their motion field and
blended by the mask. The only full-resolution work is the first pyramid level
and that final warp and blend.

`shaders/fgi/src/tiny.rs` runs the same network as compute shaders, and
`tests/tiny_parity.rs` checks the engine against PyTorch.

## Model card

| | |
|---|---|
| Parameters | 43,612 |
| Cost | 0.34 G multiply-adds per 1080p frame |
| Engine time | ~377 µs per generated 1080p frame on an RX 6900 XT (LSFG: ~426 µs) |
| Output | the middle frame of two real frames (x2 only) |
| Training data | 353 frame triplets from one 1080p 120 fps Helldivers 2 recording (minutes 0.5 to 9.8) |
| Teacher | RIFE 4.6 (Practical-RIFE, MIT): its motion fields and mask guide training |
| Training | 30 minutes on the RX 6900 XT, 111,283 steps (`models/result.json` has the log) |

Quality on 60 held-out triplets of the same recording (minutes 10 to 11.7),
PSNR to the real middle frame, rows 48 to 1072 (the recording's performance
overlay strip is left out):

| | PSNR |
|---|---|
| blend of the two frames | 26.94 dB |
| `tiny` | 28.59 dB |
| RIFE 4.6 (256 times the multiply-adds, ~16 ms per frame in ncnn's Vulkan path) | 30.54 dB |

Known limits:

- One game, one recording. The test triplets are later moments of that same
  recording, so the scores say nothing about other games yet.
- Still improving when training stopped: a longer run would likely score
  higher.
- Trained at sizes that are multiples of 64. At other sizes (1080p) the engine
  rounds the pyramid up and pads with zeros at the bottom edge, where PyTorch
  pads by repeating the last row. The parity test only covers a 384×256 crop.
  In-game 1080p use looked right.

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
there, not in the repository: the shipped model's data takes about 9 GB.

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

A gameplay recording at 1080p and 120 fps: the real frame between two others
is what the model learns to produce, so a 120 fps recording gives 60→120
training triplets. What matters:

- The game must actually render at 120 fps. A frame the game did not render in
  time is a duplicate in the recording, and teaches the model that the middle
  frame equals a neighbour. `dataset.py` skips triplets with a repeated frame,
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
python dataset.py RECORDING.mp4   # data/{train,test}.npy, ~5 min
python teacher.py                 # data/train_teacher.npy, RIFE 4.6's targets
python train.py NAME              # runs/NAME/{model.pt,result.json}, 30 min by default
cp "$VKFG_TRAIN_ROOT/runs/NAME/model.pt" models/tiny.pt
cp "$VKFG_TRAIN_ROOT/runs/NAME/result.json" models/result.json
python export.py models/tiny.pt   # shaders/fgi/src/tiny_weights.rs
python fixture.py                 # tests/data/tiny/
cd .. && cargo xtask shaders && cargo test --release --lib \
    && VKFRAMEGEN_REQUIRE_GPU=1 cargo test --release --test tiny_parity
```

- `dataset.py` takes training triplets from 30 to 590 s and test triplets
  from 600 to 700 s by default (`--train`, `--test`). A triplet is kept only
  when both of its steps move, and the next one is taken at least 1.5 s later.
  From the shipped model's recording it rebuilds that model's dataset exactly,
  frame for frame.
- `train.py` trains for `--seconds` of wall-clock time, so a faster GPU makes
  more steps in the same budget. `--levels`, `--chans` and `--nres` change
  the network's shape, but the shaders are written for the default one, and
  `export.py` refuses any other.
- Rerun `export.py` and `fixture.py` together: the fixture's expected frame
  is the PyTorch model's output.

Training uses the whole GPU for its duration: do not run a game or a GPU test
alongside it.
