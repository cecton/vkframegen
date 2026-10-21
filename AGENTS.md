# vkframegen

Rust Vulkan explicit instance layer. ONLY x2 frame generation (performance-mode semantics), with present pacing. No overlays, no scaling.

## Activation

- Explicit instance layer: the loader loads it only when requested, by `VK_INSTANCE_LAYERS=VK_LAYER_vkframegen_x2` or by an app enabling it. Once loaded it is active.
- Layer name: `VK_LAYER_vkframegen_x2` (distinct from the reference layer so both can coexist).
- Disable escape hatch: `VKFRAMEGEN_DISABLE=1` (a loaded layer then passes every chain call through untouched).

## Motivation

Pure-Rust rewrite of a reference layer trimmed to its performance-mode backend. Compute shaders are Rust source compiled by rust-gpu; the resulting modules are committed under `src/shaders/`, so no runtime shader extraction, no external engine DLL and no shader compiler in the shipped layer. Install layer into `$XDG_DATA_HOME/vulkan/explicit_layer.d` (`~/.local/share` when unset or empty) so user can test without root.

## Layout

- `src/` — Rust: layer entry, hooks, fgi engine (frame-gen interface), config from env, logging, committed shaders (the rust-gpu modules the engine embeds).
- `docs/` — design spec.
- Repository root — `install.sh` installs the built library and manifest into `$XDG_DATA_HOME/vulkan/explicit_layer.d` (`~/.local/share` when unset or empty) (user guide: `INSTALL.md`); `VkLayer_vkframegen_x2.json` is the manifest template; `flake.nix` is the dev shell and the layer package.
- `benches/` — criterion benchmarks (engine, present, layer).
- `tests/` — integration tests that need their own process (process-global state such as the environment, or their own Vulkan device). `fixtures/shaders/` holds the reference blobs, extracted from `Lossless.dll` by `cargo xtask extract` and committed (`extract --check` keeps them in step with the DLL); `shader_parity` drives each of them and the module that ships over identical inputs and compares the outputs; `common/shader_cases.rs` holds the blob reflection it shares, `common/require_gpu.rs` the skip handling of the GPU tests; `engine_throughput` guards the engine's frame time.
- `xtask/` — project automation (`cargo xtask <task>`, aliased in `.cargo/config.toml`), matklad cargo-xtask style; extend it instead of adding scripts. `xtask/src/extract/pe.rs` reads the `RCDATA` resources out of the DLL. `xtask/vendor/dxbc/` holds DXVK's DXBC translator (vendored from lsfg-vk, unmodified, with its licences) and `translate.cpp`, the command-line front end that `extract` builds with `c++` and runs on one blob at a time; see its README.
- `shaders/fgi/` — rust-gpu compute shader crate (`no_std`, `spirv-std`). Excluded from the workspace and only compiled for the SPIR-V target by `cargo xtask shaders`; has its own `Cargo.lock`. One module per shader (`alpha0.rs` … `mipmaps.rs`, entry point named after the shader), transpiled from the blobs by `cargo xtask transpile`; `ops.rs` holds the hand-written one-instruction helpers (GLSL.std.450 ops, `select`, `udiv`/`umod`, barrier, offset sampling) they call.

## Present pacing

The layer's frame limiter. On a device whose app enables `VK_KHR_swapchain`, does not use present ids itself, and that supports `VK_KHR_present_id` + `VK_KHR_present_wait` (extensions and `presentId`/`presentWait` features), the active `vkCreateDevice` also enables those (a creation that then fails with `EXTENSION_NOT_PRESENT` or `FEATURE_NOT_PRESENT` is retried without them). Each swapchain then presents every real frame with an increasing present id (generated frames carry none) and, after the real present, waits with `vkWaitForPresentKHR` for the previous real frame to reach the screen before returning to the game. Under FIFO this holds the game back before it reads input instead of queueing finished frames, so latency stays low at any refresh rate with no setting. The wait is bounded (100 ms); pacing turns itself off for the swapchain on any wait error, or after 3 consecutive timeouts while no wait has succeeded on it yet (a WSI that does not report presents); once one has, a timeout is a GPU hitch and pacing stays on. It never fails the present. Log: `swapctx: present pacing on|off` per swapchain, `pacing waited for present_id=N` per frame at debug.

## Debugging

Verbose logging enabled via `VKFRAMEGEN_LOG=/path/logfile` (all layer decisions, hook hits, FGI state transitions, fd/semaphore handoffs). Logging to stderr always available with `VKFRAMEGEN_LOG_LEVEL=debug|info|warn|error` (default info). Every phase change logged. Missing fn pointer or unsupported surface → log loudly, passthrough framegen for that swapchain only (never crash host).
Safety: on FGI init failure, flip `force_2x=false` permanently for process; no retry storm. Every new swapchain then initializes as passthrough; nothing re-inits the engine for the process lifetime.

## Build

- `cargo build --release` → `target/release/libvkframegen_x2.so`
- Manifest `VkLayer_vkframegen_x2.json` is a template: its `library_path` is `@LIBRARY_PATH@`, which `install.sh` (and the flake's layer package) replace with the absolute path of the installed library, since it is not system-installed. `install.sh` installs into `$XDG_DATA_HOME/vulkan/explicit_layer.d/` (default `~/.local/share`), works from any directory, and is run after each rebuild (it copies, not links).
- `cargo xtask shaders` → `src/shaders/<entry>.spv`, one module per entry point of `shaders/fgi`, committed (first run builds the rust-gpu backend, ~2 min; output is deterministic). `cargo xtask shaders --check` rebuilds without writing and exits non-zero if a committed module is stale or missing.
- After editing `shaders/fgi`, run `cargo xtask shaders`; `cargo xtask shaders --check` must pass before committing, since nothing else notices a stale `src/shaders` (`shader_parity` tests the shipped modules, not the sources).
- `cargo xtask extract [--dll PATH] [--check]` → regenerates `tests/fixtures/shaders/*.spv` from the 26 performance-mode `RCDATA` resources (`p_` entries of lsfg-vk's name table) of `Lossless.dll`, found under the Steam libraries unless `--dll` names it. The blobs are DXBC translated to SPIR-V by the vendored translator, which xtask builds into `target/xtask/` with `$CXX` (default `c++`); it needs `vulkan/vulkan.h` on the include path (the flake dev shell sets `CPATH`). `--check` compares without writing and fails when a fixture differs. Verified byte for byte against `Lossless.dll` (SHA-256 `626b196d799606cd4250b7b29e04228692ab70cf56a5d1bbb56d748c8219f0eb`); a different DLL version will show up as a `--check` failure, not as silent drift.
- `cargo xtask transpile` → regenerates `shaders/fgi/src/<name>.rs` from the reference blobs in `tests/fixtures/shaders` (rustfmt'd, deterministic; overwrites hand edits). Same per-component operations as the blob minus its `NoContraction` decorations, so drivers may fuse multiply-adds.
- Entry point names: the reference blobs call theirs `main`, the rust-gpu build names it after the shader. `shaders_blob::entry` maps a shader name to the name of the module that ships and `ShaderPool::get_pipeline` uses it; `Pipeline::new` still takes the name as a parameter, and the pipeline cache is keyed by (shader, entry point).
- Toolchain: a single nightly for everything, pinned in `flake.nix` to the date rust-gpu requires (`nightly-2026-08-15` for `spirv-builder` 0.11.0; its `rustc_codegen_spirv` refuses any other compiler). Bump the flake date and the `spirv-builder`/`spirv-std` versions together, never one alone.

## Testing / verification

Shader parity: `cargo test --test shader_parity` compares each reference blob in `tests/fixtures/shaders` against the module the engine ships in `src/shaders` on the same inputs, read back from the GPU; it skips itself without a device or before `cargo xtask shaders` has produced the shipped modules. The comparison is a per-channel `absolute + relative * |value|` bound plus a mean-|error| bound, because the only intended difference is that the rust-gpu build lets the driver fuse multiply-adds (no `NoContraction`): rounding moves a stored value by about one step of the output format's mantissa (a few millionths in fp32, ~1e-3 in fp16), while a wrong coordinate, swizzle or binding moves the mean far more. 8-bit UNORM outputs are judged on the stored integers (at most one step apart), since one step computed in f32 can land a hair above `1/255`. A case marked `filter_step` (only `gamma4` today) samples at coordinates it computes: contraction can move a coordinate across one of the device's sub-texel filtering steps, so its float outputs get one step (`2^-subTexelPrecisionBits` from the device, 1/256 on the reference GPU) added to the per-channel absolute bound, with the mean bound unchanged. Mark a case only once a mismatch has been traced to this, by checking that the reference blob with its `NoContraction` stripped differs the same way. Inputs: five texel patterns (two noises, a ramp, all-zero, all-0xFF; more noises for a shader with more sampled images than that), one round per pattern, and in round `r` sampled image `i` gets pattern `(r + i) % count`, so no two bindings share content in a round (a swapped binding fails) and every binding sees every pattern. Every shader with a uniform buffer also runs all rounds under each constant-buffer variant: the engine default, `hdr_support` = 1, `advanced_color_kind` = 1, `resolution_inv_scale` = 2.0, and `first_iter`/`first_iter_s` = 1; failures name the variant. A separate `comparison` module tests that machinery without a GPU, and `sanity` asserts every reference output takes at least two distinct texel values over all rounds and variants, so a comparison of constants cannot pass; an output that legitimately stays flat must be listed in its case's `flat_outputs` (with a comment saying why), and a listed output that does vary fails too.

GPU skips: `shader_parity` and `engine_throughput` skip themselves, reported as passed, without a device (and `shader_parity` before `cargo xtask shaders`). `VKFRAMEGEN_REQUIRE_GPU=1 cargo test` turns every such skip into a failure; use it when verifying on real hardware, so a broken Vulkan setup cannot look green.

Engine throughput: `cargo test --test engine_throughput` generates 200 back-to-back 1080p frames through the real engine, after at least 500 ms of warm-up frames, and fails when the mean exceeds a fixed 560 µs ceiling (reference on an RX 6900 XT, after the warm-up: ~426 µs with the rust-gpu shaders, ~474 µs with the original `NoContraction` blobs). It is an absolute bound rather than a baseline comparison, so it only catches regressions of roughly 30% or more (a dispatch size that grew, a cache that stopped hitting, a pass that runs twice); losing the fused multiply-adds (~11%) is below its resolution. The warm-up brings the GPU to its working clocks: with only a few warm-up frames the same code measured either ~440 or ~533 µs depending on the clock state the GPU idled at, and with it 424–426 µs over ten runs. The mean is wall-clock: do not run it alongside other GPU work (a game, `cargo bench` in another terminal). It needs a GPU and skips itself without one.

Unit tests via `cargo test` (59 as of this date; the swapctx protocol tests drive `present_with` against a stub `NextDevice`, and the SPIR-V tests check every descriptor table and entry point name against its module), plus integration tests under `tests/` for code that touches process-global state; no Vulkan integration framework yet. Verify by: `x86_64-linux-gnu-gcc`-free native build of FGI for link errors, `VULKAN_SDK`-based `vulkaninfo`-style smoke: run `vkcube` with `VK_INSTANCE_LAYERS=VK_LAYER_vkframegen_x2` and confirm no crash and that the layer is active; without that request it is not loaded at all, and with `VKFRAMEGEN_DISABLE=1` added it is loaded and passes every call through. There is no CI: checks run locally, and real-device behavior is verified manually by user.

Benchmarks: `cargo bench` runs all three (criterion). `engine` (headless fgi engine: GPU time per generated frame, CPU record+submit, `create_context` latency) and `present` (end-to-end `vkQueuePresentKHR` through the loader with the freshly built layer on a headless swapchain) need a Vulkan GPU and skip themselves without one; `layer` (hook-side helpers) is CPU-only. Mode is `active` by default and `disabled` under `VKFRAMEGEN_DISABLE=1`. Each mode runs as `present/<mode>` (present pacing as it ships) and `present/<mode>-unpaced` (the bench device enables `VK_KHR_present_id` itself, so the layer does not pace; skipped when the device lacks it), separating the cost of pacing from the rest of the present path. Compare commits with `cargo bench -- --save-baseline <name>` on the reference, then `cargo bench -- --baseline <name>` after the change. The present bench rebuilds the cdylib itself, since `cargo bench` does not refresh `libvkframegen_x2.so`, and loads it from `<target dir>/release` (`CARGO_TARGET_DIR` or `target/`).

## Env var contract

| var | meaning |
|---|---|
| `VKFRAMEGEN_DISABLE` | `1` = force inert regardless of the layer being loaded (escape hatch) |
| `VKFRAMEGEN_LOG` | log destination path (optional; stderr otherwise) |
| `VKFRAMEGEN_LOG_LEVEL` | `trace/debug/info/warn/error` |
| `VKFRAMEGEN_FLOW_SCALE` | 0.25–1.0 float, default 1.0 |
| `VKFRAMEGEN_HDR` | `1` = R8G8B8A8_UNORM path, default off (R16G16B16A16 SFLOAT) |

## Rules / conventions

- View-model: transpiled shader modules are opaque register code, regenerated from the blobs; hand-written modules (see Layout) are documented and keep their structure. Do not prematurely optimize; correctness first.
- Never silently swallow hook errors in std:: result. Log, then bail to passthrough.
- After FGI hooks vkQueuePresentKHR: exact semaphore order of the reference layer's present routine is protocol; do not reorder.
- Rust code: no unsafe beyond FGI/FFI boundary helpers; log every unsafe entry.
- Keep present/swapchain logic structured like the reference layer to ease future diffs. AGENTS.md must be updated whenever env var contract, layer name, or layout changes.
