---
title: LSFG shader chain (opt-in `lsfg` feature)
summary: The reference's pass sequence, only in a `--features lsfg` build: mipmaps, 7 alpha, beta per real frame; 7 gamma interleaved with 3 delta, then generate, per generated frame.
refs: src/fgi/pass/mod.rs, src/fgi/pass/alpha.rs, src/fgi/pass/beta.rs, src/fgi/pass/gamma.rs, src/fgi/pass/delta.rs, src/fgi/pass/generate.rs, src/fgi/pass/mipmaps.rs, EngineCtx, Lsfg, input_for_frame, Cargo.toml
---

`Model::Lsfg` runs the 26 shaders translated from `Lossless.dll`. Each one is wrapped by a pass type in `src/fgi/pass/` that holds its descriptor-type table, images and descriptor sets.

The whole chain exists only with the Cargo feature `lsfg` (off by default, so a clone without the DLL builds): the pass modules, `internal_image`, `Model::Lsfg`, `Chain::Lsfg`, `struct Lsfg` and the LSFG constants of `shaders_blob` are all `#[cfg(feature = "lsfg")]`. Without it `VKFRAMEGEN_MODEL=lsfg` is rejected in `Config::parse`, which disables the layer, rather than failing at pipeline creation.

Per real frame (`Chain::dispatch_frame`): `Mipmaps`, then `alpha[6]` down to `alpha[0]`, then `Beta`.
Per generated frame `pass` (`Chain::dispatch_pass`): for `i` in 0..7, `gamma[i]`, followed by `delta[i-4]` when `i ≥ 4`; then `Generate`, which blends its inputs into the output image. The pass timestamp for frame `i` is `(i+1)/(generation_count+1)`.

The pass modules are `alpha.rs` (`alpha0`–`alpha3`), `beta.rs` (`beta0`–`beta4`), `gamma.rs` (`gamma0`–`gamma4`), `delta.rs` (`delta0`–`delta9`), `generate.rs` and `mipmaps.rs`. `pass::input_for_frame` (in `pass/mod.rs`, shared with `tiny`) chooses which of the two input images holds a frame. `EngineCtx` in `pass/mod.rs` bundles what every pass is built from: device, pools, `generation_count`, flow scale, HDR flag and model.
