# VkFrameGen design spec

Date: 2026-10-14
Status: approved design, pending implementation plan

## Goal

Pure-Rust Vulkan explicit instance layer that adds x2 frame generation (one generated
frame per presented real frame) to any Vulkan app. Loaded only when requested
(`VK_INSTANCE_LAYERS`); `VKFRAMEGEN_DISABLE=1` makes a loaded layer inert. No overlays, no scaling, no FPS caps, no other feature.

Reference implementation: a local C++ layer checkout, trimmed to its performance-mode
path (the 3.1p backend). The reference's frame-generation compute shaders are
not redistributed: the layer embeds shaders generated from the user's own
`Lossless.dll`, and the host DLL is never touched at runtime.

## Non-goals

- No multiplier other than x2.
- No PE parsing, no DXBC translation, no external DLL dependency at runtime.
  The reference blobs are rebuilt from the DLL by `cargo xtask extract`, a
  dev-only task in `xtask/`; the shipped layer contains none of it.
- No configuration file, no per-game profile system.
- No UI.

## Naming

Project name: VkFrameGen. Crate: `vkframegen`. Layer:
`VK_LAYER_vkframegen_x2`. There must be no reference to the upstream product
or its predecessor anywhere in the codebase, log strings, or docs. The
internal frame-generation engine module is called `fgi`.

## Architecture

Single cdylib `libvkframegen_x2.so` built with `cargo build --release`.
Modules:

- `lib.rs` — crates layout, constructor.
- `layer.rs` — `layer_vkGetInstanceProcAddr` / `layer_vkGetDeviceProcAddr`
  exports, hook table dispatch.
- `hooks.rs` — intercepted instance/device/swapchain entry points.
- `fgi.rs` — frame-generation engine (port of reference v3.1p backend),
  the only place besides the FFI shims allowed to hold unsafe.
- `config.rs` — env parsing.
- `log.rs` — sinks + level filtering.
- `shaders/` — generated (gitignored) rust-gpu `.spv` modules embedded with `include_bytes!`.

### Shaders

26 compute shaders (1 mipmaps + 4 alpha + 5 beta + 5 gamma + 10 delta +
generate): `mipmaps`, `alpha0..alpha3`, `beta0..beta4`, `gamma0..gamma4`,
`delta0..delta9`, `generate`. Their source is Rust in the rust-gpu crate
`shaders/fgi`; `cargo xtask shaders` compiles it into one SPIR-V module per
shader under `src/shaders/` (gitignored), embedded with `include_bytes!`; the
user's `Lossless.dll` is the only input to the chain `extract` → `transpile` →
`shaders`, which runs before the layer builds. Binding indices already match the
layer's descriptor layout. The original SPIR-V blobs are extracted locally from
the user's `Lossless.dll` by `cargo xtask extract` into gitignored
`tests/fixtures/shaders/` as the reference `shader_parity` compares the
shipped modules against (run `cargo xtask extract` first, or the test skips
itself); nothing is translated at app runtime.

### Layer stalk

Mirrors reference layer semantics 1:1:

- `vkCreateInstance`: locate `VK_LAYER_LINK_INFO` in pNext, unhook chain,
  call next `vkCreateInstance`, store next GIPA. Add
  `VK_KHR_get_physical_device_properties2`,
  `VK_KHR_external_memory_capabilities`,
  `VK_KHR_external_semaphore_capabilities` to instance extensions.
- `vkCreateDevice`: add `VK_KHR_external_memory`, `VK_KHR_external_memory_fd`,
  `VK_KHR_external_semaphore`, `VK_KHR_external_semaphore_fd`; chain-create;
  store `vkSetDeviceLoaderData`; resolve ~30 next-layer device fn pointers
  once into a table; snapshot queue family (graphics queue from enabled
  create infos), vendorID/deviceID (device identity for the engine).
- Activation: the layer is an explicit instance layer, loaded only when requested
  (`VK_INSTANCE_LAYERS`). While `VKFRAMEGEN_DISABLE=1` its two ProcAddr exports
  still return the create/destroy hooks, which forward every call untouched, and
  the swapchain and present hooks are not resolved (the chain's pointers are used).
- `vkCreateSwapchainKHR`: bump `minImageCount` by +1 (clamped to surface
  max, log when clamped), OR-in `TRANSFER_SRC | TRANSFER_DST` usage bits,
  chain-create, then build per-swapchain FGI context. Context build failure
  → loud log, swapchain runs passthrough forever (host call still succeeds).
- `vkQueuePresentKHR`: the core loop, section below.
- No `vkAcquireNextImageKHR` hook (that call is used internally, passthrough
  to the app).
- `vkDestroySwapchainKHR`: drop context, chain-destroy.

### Frame-generation engine

`fgi` owns its own `VkInstance` + `VkDevice` created against the same
physical device the app selected (matched via vendorID/deviceID).
Public surface mirrors the reference backend exactly:
`initialize / createContext / presentContext / deleteContext / finalize`.
Objects ported from the reference backend: Image, Semaphore, Fence,
CommandBuffer(+pool), DescriptorPool, Pipeline, ShaderModule, ShaderPool
(loads the generated shipped modules by name), ResourcePool.

Input/output images are created as external-memory (opaque FD) images; the
layer copies game frames into imported inputs and exported outputs into
extra swapchain images. Semaphores cross the instance boundary as opaque FDs
(import on engine side, export on layer side).

### Present protocol (x2, do not reorder)

Eight-slot ring, one slot per in-flight frame, mirroring the reference
context flow:

1. Precopy: record+submit copy of the presented swapchain image into the
   engine input image for this frame index; waits on the app's present
   wait-semaphores plus the previous slot's secondary precopy semaphore;
   signals two semaphores: one to feed the engine, one to serialize
   consecutive real frames.
2. Engine step: `presentContext(inFdSem, [outFdSem])`. Inside the engine,
   expect exact semaphore/postsubmit order of the reference implementation.
3. Acquire-then-postcopy: acquire one more swapchain image (wait on engine
   output semaphore via imported semaphore), record copy of the generated
   output image into the acquired swapchain image, submit waiting on
   acquire + engine semaphores, signaling two postcopy semaphores.
4. Present twice: first the generated image (wait postcopy semaphore), then
   the real frame (wait second postcopy semaphore). pNext of the app's
   present info goes on the first present only.

Generation count for x2 therefore is 1 output image (`multiplier - 1`).

### Activation contract

Env vars (exact, final):

| var | meaning |
|---|---|
| `VKFRAMEGEN_DISABLE` | `1` = force inert regardless of the layer being loaded (escape hatch) |
| `VKFRAMEGEN_LOG` | log destination path (optional; stderr otherwise) |
| `VKFRAMEGEN_LOG_LEVEL` | `trace/debug/info/warn/error` (default `info`) |
| `VKFRAMEGEN_FLOW_SCALE` | 0.25–1.0 float, default 1.0 |
| `VKFRAMEGEN_HDR` | `1` = R8G8B8A8_UNORM path, default off (R16G16B16A16 SFLOAT) |

No path variable exists in the runtime contract; shader generation is a
build-time step (`cargo xtask extract --dll`, `transpile`, `shaders`) that the
user runs once against their `Lossless.dll` (see INSTALL.md).

Inert mode guarantee: with `VKFRAMEGEN_DISABLE=1`, the constructor does nothing but
remember that fact; every hooked fn forwards to the next layer without
allocating. An unrequested layer is not loaded at all.

### Logging

`log.rs` implements level-filtered sinks (file + stderr). Everything is
logged: process entry, config parse, instance/device hook installation,
fn-pointer resolution results, swapchain create/destroy, context build,
present slot states, semaphore FD handoffs, error ladder firings.
No logging from raw FFI shims other than entry/exit at trace level.

### Failure ladder

- Process-level init failure (env parse, shader blob load): log once, set
  process-wide inert flag, never retry inside the process.
- Per-device failure (missing fn pointer, missing extension): mark device
  unsupported, passthrough for that device.
- Per-swapchain failure (context build): drop context, swapchain passthrough.
- Per-present failure: log, present the real frame only (plain chained
  present), attempt to continue next frame; if three consecutive presents
  fail, disable framegen for that swapchain permanently.
- No panic crosses the FFI boundary: every `extern "C"` entry wraps work in
  `catch_unwind` and converts to a Vulkan error code + log.

## Install

`install.sh` copies:

- `target/release/libvkframegen_x2.so`
- packaged manifest `VkLayer_vkframegen_x2.json` (absolute `library_path`)

into `~/.local/share/vulkan/explicit_layer.d/`.

## Testing / verification

- CI gate: `cargo build && cargo clippy` clippy-clean.
- Link/full-build smoke: layer builds as cdylib and exports the two ProcAddr
  symbols.
- Real-device verification is manual by the user: run a Vulkan app
  (e.g. vkcube) with `VK_INSTANCE_LAYERS=VK_LAYER_vkframegen_x2` and confirm
  doubling, then with `VKFRAMEGEN_DISABLE=1` added, then without the request
  (layer not loaded). Log file must show every
  state transition.

## Conventions

- Unsafe confined to `fgi.rs` internals + thin FFI shims; every unsafe block
  has a comment naming its invariant.
- Present protocol comments must reference the reference implementation's
  order so future diffs stay possible.
- AGENTS.md is updated whenever env contract, layer name, or layout changes.
