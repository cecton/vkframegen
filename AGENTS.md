# vkframegen

Rust Vulkan implicit layer. ONLY x2 frame generation (performance-mode semantics). No overlays, no scaling, no caps.

## Activation

- Implicit layer, inert unless `VKFRAMEGEN=1` in env. Without it: every chain call passes through untouched.
- Layer name: `VK_LAYER_vkframegen_x2` (distinct from the reference layer so both can coexist).
- Disable escape hatch: `VKFRAMEGEN_DISABLE=1`.

## Motivation

Pure-Rust rewrite of a reference layer trimmed to its performance-mode backend. Compute shaders shipped as pre-converted SPIR-V blobs committed under `src/shaders/`; no runtime shader extraction, no external engine DLL. Install layer into `~/.local/share/vulkan/implicit_layer.d` so user can test without root.

## Layout

- `src/` — Rust: layer entry, hooks, fgi engine (frame-gen interface), config from env, logging, committed shaders.
- `docs/` — design spec.
- `benches/` — criterion benchmarks (engine, present, layer).
- `tests/` — integration tests that need their own process (process-global state such as the environment, or their own Vulkan device). `shader_parity` drives every committed blob and its rust-gpu build over identical inputs and compares the outputs; `common/shader_cases.rs` holds the blob reflection it shares.
- `xtask/` — project automation (`cargo xtask <task>`, aliased in `.cargo/config.toml`), matklad cargo-xtask style; extend it instead of adding scripts.
- `shaders/fgi/` — rust-gpu compute shader crate (`no_std`, `spirv-std`). Excluded from the workspace and only compiled for the SPIR-V target by `cargo xtask shaders`; has its own `Cargo.lock`. One module per shader (`alpha0.rs` … `mipmaps.rs`, entry point named after the shader), transpiled from the blobs by `cargo xtask transpile`; `ops.rs` holds the hand-written one-instruction helpers (GLSL.std.450 ops, `select`, `udiv`/`umod`, barrier, offset sampling) they call.

## Debugging

Verbose logging enabled via `VKFRAMEGEN_LOG=/path/logfile` (all layer decisions, hook hits, FGI state transitions, fd/semaphore handoffs). Logging to stderr always available with `VKFRAMEGEN_LOG_LEVEL=debug|info|warn|error` (default info). Every phase change logged. Missing fn pointer or unsupported surface → log loudly, passthrough framegen for that swapchain only (never crash host).
Safety: on FGI init failure, flip `force_2x=false` permanently for process; no retry storm. Every new swapchain then initializes as passthrough; nothing re-inits the engine for the process lifetime.

## Build

- `cargo build --release` → `target/release/libvkframegen_x2.so`
- Manifest `VkLayer_vkframegen_x2.json` → `~/.local/share/vulkan/implicit_layer.d/`
- Layer JSON points at absolute `library_path` (absolute needed since not system-installed).
- `cargo xtask shaders` → `target/spirv-out/<entry>.spv`, one module per entry point of `shaders/fgi` (first run builds the rust-gpu backend, ~2 min).
- `cargo xtask transpile` → regenerates `shaders/fgi/src/<name>.rs` from `src/shaders/<name>.spv` (rustfmt'd, deterministic; overwrites hand edits). Same per-component operations as the blob minus its `NoContraction` decorations, so drivers may fuse multiply-adds.
- Entry point names differ by source: the committed blobs name theirs `main` (`shaders_blob::REFERENCE_ENTRY`), a rust-gpu build names it after the shader. `Pipeline::new` and `ShaderPool::get_pipeline` take the name; the pipeline cache is keyed by (shader, entry point).
- Toolchain: a single nightly for everything, pinned in `flake.nix` to the date rust-gpu requires (`nightly-2026-08-15` for `spirv-builder` 0.11.0; its `rustc_codegen_spirv` refuses any other compiler). Bump the flake date and the `spirv-builder`/`spirv-std` versions together, never one alone.

## Testing / verification

Shader parity: `cargo test --test shader_parity` builds `target/spirv-out` first (`cargo xtask shaders`) and compares each reference blob against its rust-gpu build on the same inputs, read back from the GPU; it skips itself without a device or without the rust-gpu modules. The comparison is a per-channel `absolute + relative * |value|` bound plus a mean-|error| bound, because the only intended difference is that the rust-gpu build lets the driver fuse multiply-adds (no `NoContraction`): rounding moves a stored value by about one step of the output format's mantissa (a few millionths in fp32, ~1e-3 in fp16), while a wrong coordinate, swizzle or binding moves the mean far more. A separate `comparison` module tests that machinery without a GPU, and `sanity` asserts each case actually varies its output so a comparison of constants cannot pass.

Unit tests via `cargo test` (49 as of this date; the swapctx protocol tests drive `present_with` against a stub `NextDevice`, and the SPIR-V test checks every descriptor table against its blob), plus integration tests under `tests/` for code that touches process-global state; no Vulkan integration framework yet. Verify by: `x86_64-linux-gnu-gcc`-free native build of FGI for link errors, `VULKAN_SDK`-based `vulkaninfo`-style smoke: run `vkcube` with `VKFRAMEGEN=1` env and confirm no crash, chain passthrough when unset. CI: `cargo build && cargo clippy` only for now; real-device behavior verified manually by user.

Benchmarks: `cargo bench` runs all three (criterion). `engine` (headless fgi engine: GPU time per generated frame, CPU record+submit, `create_context` latency) and `present` (end-to-end `vkQueuePresentKHR` through the loader with the freshly built layer on a headless swapchain) need a Vulkan GPU and skip themselves without one; `layer` (hook-side helpers) is CPU-only. Active present mode: `VKFRAMEGEN=1 cargo bench --bench present` (default run is inert). Compare commits with `cargo bench -- --save-baseline <name>` on the reference, then `cargo bench -- --baseline <name>` after the change. The present bench rebuilds the cdylib itself, since `cargo bench` does not refresh `libvkframegen_x2.so`.

## Env var contract (final)

| var | meaning |
|---|---|
| `VKFRAMEGEN` | `1` = activate x2 framegen, anything else = inert |
| `VKFRAMEGEN_DISABLE` | `1` = force inert regardless (escape hatch) |
| `VKFRAMEGEN_LOG` | log destination path (optional; stderr otherwise) |
| `VKFRAMEGEN_LOG_LEVEL` | `trace/debug/info/warn/error` |
| `VKFRAMEGEN_FLOW_SCALE` | 0.25–1.0 float, default 1.0 |
| `VKFRAMEGEN_HDR` | `1` = R8G8B8A8_UNORM path, default off (R16G16B16A16 SFLOAT) |

## Rules / conventions

- View-model: exact pipeline is opaque; do not prematurely optimize; correctness first.
- Never silently swallow hook errors in std:: result. Log, then bail to passthrough.
- After FGI hooks vkQueuePresentKHR: exact semaphore order of the reference layer's present routine is protocol; do not reorder.
- Rust code: no unsafe beyond FGI/FFI boundary helpers; log every unsafe entry.
- Keep present/swapchain logic structured like the reference layer to ease future diffs. AGENTS.md must be updated whenever env var contract, layer name, or layout changes.
