# vkframegen

A Vulkan explicit instance layer that adds frame generation to any Vulkan
game on Linux: x2 by default, x3 or x4 on request, with present pacing that
keeps latency low. It draws no overlay and does no scaling.

Repository: <https://github.com/cecton/vkframegen> (private).

## Models

The layer has two frame-generation models, chosen with `VKFRAMEGEN_MODEL`:

- **`lsfg`** (default): the performance-mode shaders of Lossless Scaling,
  translated to Rust compute shaders from your own `Lossless.dll` by the
  `cargo xtask` steps of [`INSTALL.md`](INSTALL.md), not by `cargo build`.
  Nothing derived from the DLL is committed, so the layer cannot be built
  without it.
- **`tiny`**: the project's own network (TinyIFNet, 62,356 parameters), trained
  here by distilling RIFE 4.6. Its weights are compiled into the shaders. It
  follows RIFE's coarse-to-fine design, shrunk to run in well under a millisecond:
  an 8-channel feature pyramid per real frame, and four blocks that read a
  3×3 local correlation of the two frames' features and estimate two motion
  fields and a blend mask for any timestep. Training code, the model card and
  the experiments are in [`train/README.md`](train/README.md).

Both are built into the same library, and building still needs the DLL.

### Quality and speed

PSNR in dB to the recorded frame, on 150 held-out windows of 1080p 120 fps
footage that `tiny` was not trained on (the Helldivers 2 session of 23
November and the game Species: Unknown), and GPU time per real frame, generated
frames included, on an idle RX 6900 XT (`cargo xtask eval`):

| case        | blend | `tiny` | `tiny`, flow scale 0.5 | LSFG  | LSFG, flow scale 0.5 |
| ----------- | ----- | ------ | ---------------------- | ----- | -------------------- |
| x2, t = 1/2 | 30.10 | 32.79  | 31.72                  | 33.56 | 32.79                |
| x3, t = 1/3 | 29.21 | 31.34  | 30.51                  | 32.14 | 31.63                |
| x3, t = 2/3 | 29.12 | 31.46  | 30.63                  | 32.26 | 31.72                |
| x4, t = 1/4 | 28.88 | 30.62  | 29.90                  | 31.37 | 30.99                |
| x4, t = 1/2 | 27.79 | 29.94  | 29.24                  | 30.53 | 30.13                |
| x4, t = 3/4 | 28.50 | 30.49  | 29.76                  | 31.33 | 30.94                |

| GPU time per real frame | x2     | x3     | x4      |
| ----------------------- | ------ | ------ | ------- |
| `tiny`                  | 286 µs | 537 µs | 800 µs  |
| `tiny`, flow scale 0.5  | 212 µs | 393 µs | 585 µs  |
| LSFG                    | 411 µs | 718 µs | 1009 µs |
| LSFG, flow scale 0.5    | 287 µs | 529 µs | 755 µs  |

`tiny` is 0.8 dB behind LSFG at x2 and takes 21 to 30% less GPU time.
At flow scale 0.5 (`VKFRAMEGEN_FLOW_SCALE=0.5`) it runs its whole network on
the frame reduced twice: it takes about 25% less GPU time again and loses 0.7 to
1.1 dB, which puts it about 1 dB behind LSFG at flow scale 0.5, for 23 to 26%
less time (its timings are from a later run, which reproduced the others
within 2%). `tiny` only runs at flow scale 1, 0.5 or 0.25 and takes the
nearest. These scores are of 1080p footage; at 1440p and 4K, where the same
motion spans more pixels than `tiny` was trained on, 0.5 may cost less or
even help, but that is untested.
At 1080p its own images take 31.6 MiB of video memory (8.7 MiB at flow scale
0.5), against 36.7 MiB for LSFG (9.6 MiB at flow scale 0.5); every model also keeps two input frames and
one output frame per generated frame, about 16 MiB each (8 MiB with
`VKFRAMEGEN_HDR=1`).
Its advantage is that its network and training are open. These are PSNR
scores, not a judgement of how motion looks. The weak part of `tiny` is its
motion estimate: its flow error grows with the speed of the motion (see
[`train/README.md`](train/README.md)).

### Choosing a model

```sh
VK_INSTANCE_LAYERS=VK_LAYER_vkframegen VKFRAMEGEN_MODEL=tiny %command%
```

`%command%` is Steam's launch-option placeholder. The layer prints
`model=Tiny` in its startup line at the `info` log level. The other settings
(`VKFRAMEGEN_MULTIPLIER`, `VKFRAMEGEN_DISABLE`, ...) are listed in
[`AGENTS.md`](AGENTS.md).

## Documentation

- [`INSTALL.md`](INSTALL.md): build, install, use.
- [`train/README.md`](train/README.md): the `tiny` network, how to train it
  again, and what was tried.
- [`AGENTS.md`](AGENTS.md): architecture, tests and conventions.

## Licence and credits

MIT OR Apache-2.0 ([`LICENSE-MIT`](LICENSE-MIT),
[`LICENSE-APACHE`](LICENSE-APACHE)).

- `Lossless.dll` belongs to Lossless Scaling and is not distributed here; you
  provide it. The shader translator in `xtask/vendor/dxbc/` is DXVK's, via
  lsfg-vk, with its licences.
- `tiny`'s weights come from this project's own training. Its teacher is RIFE
  4.6 from [Practical-RIFE](https://github.com/hzwer/Practical-RIFE) (MIT),
  which is not part of the repository.
