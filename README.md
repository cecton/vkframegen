# vkframegen

A Vulkan explicit instance layer that adds frame generation to any Vulkan
game on Linux: x2 by default, x3 or x4 on request, with present pacing that
keeps latency low. It draws no overlay and does no scaling.

Repository: <https://github.com/cecton/vkframegen>.

## Models

The layer has two frame-generation models, chosen with `VKFRAMEGEN_MODEL`:

- **`tiny`** (default): the project's own network (TinyIFNet, 62,356 parameters), trained
  here by distilling RIFE 4.6. Its weights are compiled into the shaders. It
  follows RIFE's coarse-to-fine design, shrunk to run in well under a millisecond:
  an 8-channel feature pyramid per real frame, and four blocks that read a
  3×3 local correlation of the two frames' features and estimate two motion
  fields and a blend mask for any timestep. Training code, the model card and
  the experiments are in [`train/README.md`](train/README.md).
- **`lsfg`** (opt-in, Cargo feature `lsfg`): the performance-mode shaders of
  Lossless Scaling, translated to Rust compute shaders from your own
  `Lossless.dll` by the `cargo xtask` steps of [`INSTALL.md`](INSTALL.md), not
  by `cargo build`. Nothing derived from the DLL is committed, so
  `cargo build --features lsfg` cannot be made without it. A build without the
  feature rejects `VKFRAMEGEN_MODEL=lsfg` and the layer stays disabled.

### Quality and speed

PSNR in dB to the recorded frame, on 150 held-out windows of 1080p 120 fps
footage that `tiny` was not trained on (the Helldivers 2 session of 23
November and the game Species: Unknown), and GPU time per real frame, generated
frames included, on an idle RX 6900 XT (`cargo xtask eval --lsfg`):

| case        | blend | `tiny` | `tiny`, flow scale 0.5 | LSFG  | LSFG, flow scale 0.5 |
| ----------- | ----- | ------ | ---------------------- | ----- | -------------------- |
| x2, t = 1/2 | 30.10 | 33.05  | 32.50                  | 33.56 | 32.79                |
| x3, t = 1/3 | 29.21 | 31.63  | 31.16                  | 32.14 | 31.63                |
| x3, t = 2/3 | 29.12 | 31.68  | 31.23                  | 32.26 | 31.72                |
| x4, t = 1/4 | 28.88 | 30.86  | 30.37                  | 31.37 | 30.99                |
| x4, t = 1/2 | 27.79 | 30.22  | 29.75                  | 30.53 | 30.13                |
| x4, t = 3/4 | 28.50 | 30.83  | 30.36                  | 31.33 | 30.94                |

| GPU time per real frame | x2     | x3     | x4      |
| ----------------------- | ------ | ------ | ------- |
| `tiny`                  | 328 µs | 581 µs | 849 µs  |
| `tiny`, flow scale 0.5  | 255 µs | 436 µs | 635 µs  |
| LSFG                    | 406 µs | 716 µs | 1012 µs |
| LSFG, flow scale 0.5    | 292 µs | 533 µs | 765 µs  |

`tiny` is 0.5 dB behind LSFG at x2 and takes 16 to 19% less GPU time.
At flow scale 0.5 (`VKFRAMEGEN_FLOW_SCALE=0.5`) it runs its whole network on
the frame reduced twice: it takes 22 to 25% less GPU time again and loses 0.45
to 0.55 dB, which puts it 0.3 to 0.6 dB behind LSFG at flow scale 0.5, for 13 to
18% less time. `tiny` only runs at flow scale 1, 0.5 or 0.25 and takes the
nearest. These scores are of 1080p footage; at 1440p and 4K, where the same
motion spans more pixels than `tiny` was trained on, 0.5 may cost less or
even help, but that is untested.

The motion field of `tiny` is too coarse for a HUD line a few pixels wide,
which takes the motion of the background behind it and comes out blurred. So
the last pass copies the pixels that are the same in both real frames (the
largest difference over a 3×3 neighbourhood, fading from 2/255 to 8/255)
instead of warping them. PSNR in dB over the pixels that stay static through
the five frames of a window (no channel moves by more than 2 steps; 33.5% of
the scored pixels, still scenery as well as HUD), `tiny` with and without the
copy:

| case        | blend | `tiny` | `tiny`, no copy | `tiny`, flow scale 0.5 | `tiny`, flow scale 0.5, no copy | LSFG  | LSFG, flow scale 0.5 |
| ----------- | ----- | ------ | --------------- | ---------------------- | ------------------------------- | ----- | -------------------- |
| x2, t = 1/2 | 55.94 | 49.99  | 43.33           | 48.28                  | 39.56                           | 47.84 | 44.62                |
| x3, t = 1/3 | 55.02 | 48.77  | 41.89           | 46.55                  | 37.82                           | 47.00 | 44.20                |
| x3, t = 2/3 | 54.93 | 47.93  | 41.91           | 46.04                  | 38.14                           | 46.85 | 44.00                |
| x4, t = 1/4 | 54.67 | 47.82  | 40.92           | 45.35                  | 37.03                           | 46.83 | 43.98                |
| x4, t = 1/2 | 53.68 | 46.51  | 40.64           | 44.29                  | 36.76                           | 45.17 | 42.32                |
| x4, t = 3/4 | 54.42 | 46.52  | 40.98           | 44.53                  | 37.48                           | 46.64 | 43.70                |

The copy adds 0.12 to 0.18 dB to the whole frame at flow scale 1 and 0.34 to
0.45 dB at 0.5; turning it off saves only 0 to 5 µs per real frame at 1080p,
because the map of static pixels is computed once per real frame either way. It does not
help semi-transparent or animated HUD elements, whose pixels change between the
frames, nor heavy film grain.

At 1080p its own images take 33.6 MiB of video memory (10.7 MiB at flow scale
0.5), against 36.7 MiB for LSFG (9.6 MiB at flow scale 0.5); every model also keeps two input frames and
one output frame per generated frame, about 16 MiB each (8 MiB with
`VKFRAMEGEN_HDR=1`).
Its advantage is that its network and training are open. These are PSNR
scores, not a judgement of how motion looks. The weak part of `tiny` is its
motion estimate: its flow error grows with the speed of the motion (see
[`train/README.md`](train/README.md)).

### Choosing a model

```sh
VK_INSTANCE_LAYERS=VK_LAYER_vkframegen VKFRAMEGEN_MODEL=lsfg %command%
```

`%command%` is Steam's launch-option placeholder. The example needs a build
with `--features lsfg`; without the variable the layer uses `tiny`. The layer
prints `model=Lsfg` (`model=Tiny` without the variable) in its startup line at the `info` log level. The other settings
(`VKFRAMEGEN_MULTIPLIER`, `VKFRAMEGEN_DISABLE`, ...) are listed in
[`AGENTS.md`](AGENTS.md).

## Documentation

- [`INSTALL.md`](INSTALL.md): build, install, use.
- [`train/README.md`](train/README.md): the `tiny` network, how to train it
  again, and what was tried.
- [`AGENTS.md`](AGENTS.md): architecture, tests and conventions.

## Licence and credits

- vkframegen is licensed under MIT OR Apache-2.0 ([`LICENSE-MIT`](LICENSE-MIT),
  [`LICENSE-APACHE`](LICENSE-APACHE)). The notices of the third-party work it
  includes or derives from are in
  [`THIRD-PARTY-NOTICES.md`](THIRD-PARTY-NOTICES.md).
- [lsfg-vk](https://lsfg-vk.dev) (MIT): the reference implementation the
  engine is ported from, and the source of the vendored
  `src/extract/trans.cpp` and `include/extract/trans.hpp` in
  `xtask/vendor/dxbc/`.
- DXVK's DXBC translator, via [PancakeTAS/dxbc](https://github.com/PancakeTAS/dxbc)
  (zlib/libpng): turns the shaders of `Lossless.dll` into SPIR-V at build time
  (`cargo xtask extract`).
- Lossless Scaling: `Lossless.dll` is not distributed here; you need your own
  copy of Lossless Scaling to build the `lsfg` model. vkframegen is not
  affiliated with or endorsed by Lossless Scaling or its developer.
- RIFE: [Practical-RIFE](https://github.com/hzwer/Practical-RIFE) and
  [ECCV2022-RIFE](https://github.com/hzwer/ECCV2022-RIFE) (MIT). `tiny` is this
  project's own network, distilled from RIFE 4.6 and following IFNet's
  design; no RIFE weights or code are part of the repository.

  ```bibtex
  @inproceedings{huang2022rife,
    title={Real-Time Intermediate Flow Estimation for Video Frame Interpolation},
    author={Huang, Zhewei and Zhang, Tianyuan and Heng, Wen and Shi, Boxin and Zhou, Shuchang},
    booktitle={Proceedings of the European Conference on Computer Vision (ECCV)},
    year={2022}
  }
  ```
- [Bash2X/RIFE-Models](https://huggingface.co/Bash2X/RIFE-Models): an unofficial, unmodified mirror of Practical-RIFE's released weights, which Practical-RIFE distributes under MIT; the RIFE 4.6 teacher is downloaded from it.
- [rust-gpu](https://github.com/Rust-GPU/rust-gpu) (`spirv-builder`,
  `spirv-std`), which compiles the shaders; [`ash`](https://github.com/ash-rs/ash),
  the Vulkan bindings; [`rspirv`](https://github.com/gfx-rs/rspirv), which
  reads SPIR-V in `xtask`.
- [PyTorch](https://pytorch.org), used to train `tiny`.
- Game footage, recorded at 1080p 120 fps: `tiny` was trained on Helldivers 2
  and Subnautica 2, and evaluated on those and on Species: Unknown. The
  footage is not distributed, and the model's weights contain none of it. The
  only game images in the repository are the test frames under
  `tests/data/tiny/`: small crops of Helldivers 2 (developed by Arrowhead Game
  Studios, published by PlayStation Publishing LLC), used for testing only.
  Game names are trademarks of their owners; vkframegen is not affiliated with
  or endorsed by them.
