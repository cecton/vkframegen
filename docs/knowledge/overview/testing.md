---
title: Tests, benchmarks and the eval example
summary: Where each kind of check lives: unit tests in src, GPU integration tests in tests/ (shader/tiny parity, throughput), criterion benches, and examples/eval.rs.
refs: tests/shader_parity.rs, tests/tiny_parity.rs, tests/engine_throughput.rs, tests/engine_guard.rs, tests/common/gpu.rs, tests/common/require_gpu.rs, tests/common/shader_cases.rs, benches/engine.rs, benches/present.rs, benches/layer.rs, examples/eval.rs, examples/smoke.rs
---

- **Unit tests** sit in `src/` modules. Examples are `swapctx`'s protocol tests against a stub `NextDevice` and `mini`'s ownership tests.
- **`tests/`** holds the integration tests that need their own process:
  - `engine_guard.rs` exercises a process-global flag.
  - `shader_parity.rs` compares each reference blob (`tests/fixtures/shaders`, from `extract`) with the shipped module, using tolerances that allow for fused multiply-adds.
  - `tiny_parity.rs` compares the tiny chain with PyTorch frames in `tests/data/tiny/`.
  - `engine_throughput.rs` fails above a fixed 1080p frame-time ceiling.
  - `common/` holds the shared helpers: `gpu.rs` (own device, upload and readback), `require_gpu.rs`, `shader_cases.rs`.
- **GPU skips**: the GPU tests pass without a device. `VKFRAMEGEN_REQUIRE_GPU=1` makes a skip a failure, which is what real-hardware runs should use.
- **`benches/`** (criterion): `engine` (headless engine), `present` (a real present through the loader with the freshly built layer, paced and unpaced) and `layer` (CPU only).
- **`examples/`**: `eval.rs` (`cargo xtask eval`) scores models by PSNR and GPU time on held-out windows, using `fgi::context::Chain`. `smoke.rs` creates an instance with the layer enabled.

`AGENTS.md` "Testing / verification" gives the exact bounds and procedures. There is no CI.
