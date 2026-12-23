---
title: Tests, benchmarks and the eval example
summary: Where each kind of check lives: unit tests in src, GPU integration tests in tests/ (shader/tiny parity, throughput), criterion benches, and examples/eval.rs.
refs: tests/shader_parity.rs, tests/tiny_parity.rs, tests/engine_throughput.rs, tests/engine_guard.rs, tests/common/gpu.rs, tests/common/require_gpu.rs, tests/common/shader_cases.rs, benches/engine.rs, benches/present.rs, benches/layer.rs, examples/eval.rs, examples/smoke.rs, .github/workflows/ci.yml
---

- **Unit tests** sit in `src/` modules. Examples are `swapctx`'s protocol tests against a stub `NextDevice` and `mini`'s ownership tests. The LSFG blob lookup tests of `shaders_blob` run only with `--features lsfg`; the SPIR-V reflection tests check the `tiny` modules in every build and the LSFG ones with the feature.
- **`tests/`** holds the integration tests that need their own process:
  - `engine_guard.rs` exercises a process-global flag.
  - `shader_parity.rs` compares each reference blob (`tests/fixtures/shaders`, from `extract`) with the shipped module, using tolerances that allow for fused multiply-adds. Needs `--features lsfg` (`required-features` in `Cargo.toml`).
  - `tiny_parity.rs` compares the tiny chain with PyTorch frames in `tests/data/tiny/`.
  - `engine_throughput.rs` fails above a fixed 1080p frame-time ceiling, calibrated on `Model::Lsfg`; it needs `--features lsfg`, so a default build has no frame-time guard.
  - `common/` holds the shared helpers: `gpu.rs` (own device, upload and readback), `require_gpu.rs`, `shader_cases.rs`.
- **GPU skips**: the GPU tests pass without a device. `VKFRAMEGEN_REQUIRE_GPU=1` makes a skip a failure, which is what real-hardware runs should use.
- **`benches/`** (criterion): `engine` (headless engine on `Model::Lsfg`, needs `--features lsfg`), `present` (a real present through the loader with the freshly built layer, paced and unpaced; it rebuilds the library without features, so it measures the default `tiny`) and `layer` (CPU only).
- **`examples/`**: `eval.rs` (`cargo xtask eval`, `--lsfg` to include LSFG) scores models by PSNR and GPU time on held-out windows, using `fgi::context::Chain`. `smoke.rs` creates an instance with the layer enabled.
- **CI** (`.github/workflows/ci.yml`): GitHub Actions in the flake's dev shell runs `check-blobs`, the formatter, `cargo xtask shaders`, clippy and `cargo test --workspace`. Its runners have no GPU, and `VK_DRIVER_FILES` points the loader at no driver so a software rasterizer cannot be picked up: the GPU tests skip there, and nothing built with `--features lsfg` runs, since it needs the DLL.

`AGENTS.md` "Testing / verification" gives the exact bounds and procedures.
