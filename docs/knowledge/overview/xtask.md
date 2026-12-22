---
title: xtask: shader build chain and evaluation
summary: cargo xtask shaders builds the embedded SPIR-V (tiny alone, or with --lsfg after extract → transpile from the user's Lossless.dll); cargo xtask eval runs the quality/speed evaluation.
refs: xtask/src/main.rs, xtask/src/extract.rs, xtask/src/extract/pe.rs, xtask/src/transpile.rs, xtask/vendor/dxbc, .cargo/config.toml
---

`xtask/` follows the cargo-xtask pattern: `cargo xtask <task>`, aliased in `.cargo/config.toml`. New automation goes here, not into scripts. The LSFG chain exists because nothing derived from `Lossless.dll` is committed: each user who wants the `lsfg` model regenerates it from their own DLL. Without the DLL only step 3, without `--lsfg`, runs.

1. `extract` (`xtask/src/extract.rs`, `extract/pe.rs`): reads the 26 performance-mode `RCDATA` resources (DXBC) out of the PE file, translates each to SPIR-V with the vendored DXVK translator (`xtask/vendor/dxbc/`, built with `$CXX` into `target/xtask/`) and writes `tests/fixtures/shaders/*.spv`. The translator's output is kept, not the raw resources, because translation renumbers the bindings. `--check` compares without writing.
2. `transpile` (`xtask/src/transpile.rs`): turns each blob, straight-line code over vec4 registers, into a scalarized rust-gpu module in `shaders/fgi/src/`, doing the same arithmetic minus the `NoContraction` decorations. The decorations are dropped on purpose: they forbid fused multiply-adds, which make the build faster.
3. `shaders [--lsfg]` (`main.rs`): builds `shaders/fgi` with `spirv-builder` into `src/shaders/<entry>.spv`, which the layer embeds; `--lsfg` passes the shader crate's `lsfg` feature (`shader_crate_features`), adding the transpiled modules to the `tiny` ones. The layer then needs `cargo build --features lsfg` to embed them.

`eval [--lsfg] …` builds and runs `examples/eval.rs`; a leading `--lsfg` builds it with `--features lsfg`, the rest is passed on. `check-blobs` fails when git tracks a file derived from the DLL.
