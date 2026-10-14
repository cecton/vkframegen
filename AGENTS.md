# vkframegen

Rust Vulkan implicit layer. ONLY x2 frame generation (LSFG performance mode semantics). No overlays, no scaling, no caps.

## Activation

- Implicit layer, inert unless `LSFG_VK=1` in env. Without it: every chain call passes through untouched.
- Layer name: `VK_LAYER_vkframegen_x2` (distinct from lsfg-vk so both can coexist).
- Disable escape hatch: `DISABLE_LSFG_VK=1`.

## Motivation

Rewrite of lsfg-vk (~/repos/lsfg-vk) trimmed to its performance-mode path (LSFG_3_1P backend). Same shader extraction from Lossless.dll
(`/home/cecile/.local/share/Steam/steamapps/common/Lossless Scaling/Lossless.dll`): PEParse → RCDATA RCDATA storage → DXBC→DXVK→SPIR-V → binding reindex. Install layer into `~/.local/share/vulkan/implicit_layer.d` so user can test without root.

## Layout

- `src/` — Rust: layer entry, hook plumbing (ash or raw FFI), swapchain logic, config from env, logging.
- `framegen/` — C++ core (lsfg-vk framegen subtree): LSFG_3_1P backend, DXBC→SPIR-V translation, PE shader extraction.

## Debugging

Verbose logging enabled via `LSFG_VK_LOG=/path/logfile` (all layer decisions, hook hits, FGI state transitions, fd/semaphore handoffs). Logging to stderr always available with `LSFG_VK_LOG_LEVEL=debug|info|warn|error` (default info). Every phase change logged. Missing fn pointer or unsupported surface → log loudly, passthrough framegen for that swapchain only (never crash host).
Safety: on FGI init failure, flip `force_2x=false` permanently for process; no retry storm.

## Build

- `cargo build --release` → `target/release/libvkframegen_x2.so`
- Manifest `VkLayer_vkframegen_x2.json` → `~/.local/share/vulkan/implicit_layer.d/`
- Layer JSON points at absolute `library_path` (absolute needed since not system-installed).

## Testing / verification

No test framework yet. Verify by: `x86_64-linux-gnu-gcc`-free native build of FGI for link errors, `VULKAN_SDK`-based `vulkaninfo`-style smoke: run `vkcube` with `LSFG_VK=1` env and confirm no crash, chain passthrough when unset. CI: `cargo build && cargo clippy` only for now; real-device behavior verified manually by user.

## Env var contract (final)

| var | meaning |
|---|---|
| `LSFG_VK` | `1` = activate x2 framegen, anything else = inert |
| `DISABLE_LSFG_VK` | `1` = force inert regardless (escape hatch) |
| `LSFG_VK_LL` | path to Lossless.dll (default above) |
| `LSFG_VK_LOG` | log destination path (optional; stderr otherwise) |
| `LSFG_VK_LOG_LEVEL` | `trace/debug/info/warn/error` |
| `LSFG_VK_FLOW_SCALE` | 0.25–1.0 float, default 1.0 |
| `LSFG_VK_HDR` | `1` = R8UNORM path, default off (R16G16B16A16 SFLOAT) |

## Rules / conventions

- View-model: exact pipeline is opaque; do not prematurely optimize; correctness first.
- Never silently swallow hook errors in std:: result. Log, then bail to passthrough.
- After FGI hooks vkQueuePresentKHR: exact semaphore order in lsfg-vk context.cpp is protocol; do not reorder.
- Rust code: no unsafe beyond FGI/FFI boundary helpers; log every unsafe entry.
- C++ core changes: keep function signatures identical to lsfg-vk upstream to ease future diffs.
- AGENTS.md must be updated whenever env var contract, layer name, or layout changes.
