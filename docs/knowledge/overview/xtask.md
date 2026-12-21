---
title: xtask: shader build chain and evaluation
summary: cargo xtask extract → transpile → shaders turns the user's Lossless.dll into embedded SPIR-V; cargo xtask eval runs the quality/speed evaluation.
refs: xtask/src/main.rs, xtask/src/extract.rs, xtask/src/extract/pe.rs, xtask/src/transpile.rs, xtask/vendor/dxbc, .cargo/config.toml
---

`xtask/` follows the cargo-xtask pattern: `cargo xtask <task>`, aliased in `.cargo/config.toml`. New automation goes here, not into scripts. The chain exists because nothing derived from `Lossless.dll` is committed: each user regenerates it from their own DLL.

1. `extract` (`xtask/src/extract.rs`, `extract/pe.rs`): reads the 26 performance-mode `RCDATA` resources (DXBC) out of the PE file, translates each to SPIR-V with the vendored DXVK translator (`xtask/vendor/dxbc/`, built with `$CXX` into `target/xtask/`) and writes `tests/fixtures/shaders/*.spv`. The translator's output is kept, not the raw resources, because translation renumbers the bindings. `--check` compares without writing.
2. `transpile` (`xtask/src/transpile.rs`): turns each blob, straight-line code over vec4 registers, into a scalarized rust-gpu module in `shaders/fgi/src/`, doing the same arithmetic minus the `NoContraction` decorations. The decorations are dropped on purpose: they forbid fused multiply-adds, which make the build faster.
3. `shaders` (`main.rs`): builds `shaders/fgi` with `spirv-builder` into `src/shaders/<entry>.spv`, which the layer embeds.

`eval` builds and runs `examples/eval.rs`.
