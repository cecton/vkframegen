# VkFrameGen Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Pure-Rust Vulkan implicit layer providing opt-in x2 frame generation, activated by env var, with verbose logging.

**Architecture:** Single cdylib. Layer stalk (instance/device/swapchain hooks) mirrors the reference layer 1:1; frame-generation engine (`fgi` module) is a full Rust port of the reference performance-mode backend with its own Vulkan instance/device. Cross-boundary images and semaphores flow via opaque FDs. Compute shaders ship as committed pre-translated SPIR-V blobs.

**Tech Stack:** Rust 2024, `ash` crate (types only — `ash::vk` submodule; no loader runtime), zero other runtime deps. C++ toolchain (g++ 15.3, cmake) needed once for shader blob generation, not shipped.

**Reference material (read-only, local):** the reference C++ checkout, path supplied at dispatch time in `VKG_REF` env (never hardcoded in committed files). Its name, strings, and branding must never be copied into vkframegen code. Its C++ files are the porting source for tasks 4–8. The source DLL for shader blobs is likewise passed at dispatch time in `VKG_DLL`.

## Global Constraints (from spec, verbatim)

- Layer name: `VK_LAYER_vkframegen_x2`; exports `layer_vkGetInstanceProcAddr`, `layer_vkGetDeviceProcAddr`.
- Env contract: `VKFRAMEGEN` (=`1` activate), `VKFRAMEGEN_DISABLE` (=`1` force inert), `VKFRAMEGEN_LOG`, `VKFRAMEGEN_LOG_LEVEL` (trace/debug/info/warn/error, default info), `VKFRAMEGEN_FLOW_SCALE` (0.25–1.0, default 1.0), `VKFRAMEGEN_HDR` (`1` = R8_UNORM path, default off = R16G16B16A16_SFLOAT).
- Multiplier fixed at 2 → engine `generationCount = 1`.
- Present mode forced to FIFO (engine + layer side), matching reference legacy path defaults.
- No reference to upstream product names anywhere in code, logs, comments, docs.
- No panic crosses FFI: every `extern "C"` entry is `catch_unwind`-wrapped; error → log + Vulkan error code.
- Unsafe confined to `fgi.rs` internals + FFI shims; each unsafe block gets a comment naming its invariant.
- Engine "do not reorder" protocol: present semaphore order must match reference `src/context.cpp` exactly.
- Device selection: physical device matching `vendorID << 32 | deviceID`, fallback constant `0x1463ABAC` kept as-is.
- Engine is Vulkan 1.3, extensions `VK_KHR_external_memory_fd`, `VK_KHR_external_semaphore_fd`, `VK_EXT_robustness2`; features chain: vulkan12{timelineSemaphore, vulkanMemoryModel} → vulkan13{synchronization2} → robustness2{nullDescriptor}.
- CI gate: `cargo build && cargo clippy` clean, `cargo test` passes where tests exist.

---

### Task 1: Scaffolding + log + config

**Files:**
- Modify: `Cargo.toml`
- Create: `src/lib.rs`, `src/log.rs`, `src/config.rs`
- Test: `#[cfg(test)]` inside `src/log.rs` and `src/config.rs`

**Interfaces:**
- Produces: `config::Config { enabled: bool, flow_scale: f32, hdr: bool }`, read once and stored in `OnceLock<Config>`. Macros `log_info!(arg...)` / `log_warn!` / `log_error!` / `log_trace!` with `LOG: OnceLock<Option<LogState>>`; `log::init()`.

- [ ] **Step 1: Write failing tests**

```rust
// src/config.rs
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn inert_unless_activated() {
        let c = Config::parse(None, None, None, None);
        assert!(!c.enabled);
    }
    #[test]
    fn activate_and_validate() {
        let c = Config::parse(Some("1"), None, None, None);
        assert!(c.enabled);
        assert_eq!(c.flow_scale, 1.0);
        assert!(!c.hdr);
    }
    #[test]
    fn disable_overrides_enable() {
        let c = Config::parse(Some("1"), Some("1"), None, None);
        assert!(!c.enabled);
    }
    #[test]
    fn bad_flow_scale_rejected() {
        let c = Config::parse(Some("1"), None, Some("0.1"), None);
        assert!(!c.enabled);
        let c = Config::parse(Some("1"), None, Some("2.0"), None);
        assert!(!c.enabled);
    }
}
```

```rust
// src/log.rs
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn level_filter() {
        assert!(passes(Level::Info, Level::Info));
        assert!(!passes(Level::Debug, Level::Info));
        assert!(passes(Level::Warn, Level::Error));
    }
}
```

- [ ] **Step 2: Run tests, verify fail** — `cargo test`. Expected: compile error (items undefined).

- [ ] **Step 3: Implement**

`Cargo.toml`:

```toml
[package]
name = "vkframegen"
version = "0.1.0"
edition = "2024"

[lib]
name = "vkframegen_x2"
crate-type = ["cdylib", "rlib"]

[dependencies]
ash = "0.38"
```

`src/config.rs` — `pub fn parse(enabled_raw: Option<&str>, disable_raw: Option<&str>, flow_raw: Option<&str>, hdr_raw: Option<&str>) -> Config`; production entry `pub fn from_env() -> Config` maps `std::env::var` results into the same args. Values: `enabled = enabled_raw == Some("1")` but forced false when `disable_raw == Some("1")`; flow scale parses f32, must be in 0.25–1.0 (parse failure or out of range → enabled=false + error log); hdr = `hdr_raw == Some("1")`.

`src/log.rs` — `LogState { file: Option<File>, level: Level }`, `OnceLock<Option<LogState>>` (None = inert Ctor path never opens anything). `init()`: read `VKFRAMEGEN_LOG` (open append-create), `VKFRAMEGEN_LOG_LEVEL` (parse, default Info). Macros write timestamped lines with `std::chrono` equivalent `SystemTime` to stderr + file. Trace uses fn-call sites only.

`src/lib.rs`:

```rust
pub mod config;
pub mod log;
```

- [ ] **Step 4: Run tests** — `cargo test`. Expected: PASS (5 tests).

- [ ] **Step 5: Commit** — `git add -A && git commit -m "scaffold: log + env config"`

---

### Task 2: Layer exports + inert passthrough

**Files:**
- Create: `src/layer.rs`, `src/hooks.rs` (skeleton), `VkLayer_vkframegen_x2.json`, `install.sh`
- Modify: `src/lib.rs`

**Interfaces:**
- Consumes: `config::Config`, `log` macros.
- Produces: `#[unsafe(no_mangle)] pub extern "system" fn layer_vkGetInstanceProcAddr(instance: vk::Instance, name: *const c_char) -> usize` and the matching `layer_vkGetDeviceProcAddr(device: vk::Device, name: *const c_char) -> usize` (value reinterpret as vulkan PFN; the two exported symbol names are mandated by the manifest `functions` map). `hooks::instance_fn(&str) -> Option<usize>` used by later tasks.

- [ ] **Step 1: Manifest JSON** (copy shape, absolute paths, disable env):

```json
{
  "file_format_version": "1.0.0",
  "layer": {
    "name": "VK_LAYER_vkframegen_x2",
    "type": "GLOBAL",
    "api_version": "1.4.313",
    "library_path": "/home/cecile/repos/vkframegen/target/release/libvkframegen_x2.so",
    "implementation_version": "1",
    "description": "VkFrameGen x2 frame generation layer",
    "functions": {
      "vkGetInstanceProcAddr": "layer_vkGetInstanceProcAddr",
      "vkGetDeviceProcAddr": "layer_vkGetDeviceProcAddr"
    },
    "disable_environment": { "VKFRAMEGEN_DISABLE": "1" }
  }
}
```

- [ ] **Step 2: install.sh**

```bash
#!/usr/bin/env bash
set -euo pipefail
mkdir -p ~/.local/share/vulkan/implicit_layer.d
cp target/release/libvkframegen_x2.so ~/.local/share/vulkan/implicit_layer.d/
cp VkLayer_vkframegen_x2.json ~/.local/share/vulkan/implicit_layer.d/
sed -i 's|/home/cecile/repos/vkframegen/target/release|'"$HOME"'/.local/share/vulkan/implicit_layer.d|' \
  ~/.local/share/vulkan/implicit_layer.d/VkLayer_vkframegen_x2.json
echo "installed to ~/.local/share/vulkan/implicit_layer.d"
```

- [ ] **Step 3: `src/layer.rs`** — exports. Key logic (port of reference `layer_vkGetInstanceProcAddr` / `layer_vkGetDeviceProcAddr`):

```rust
use std::ffi::CStr;
use std::os::raw::c_char;
use ash::vk;
use crate::config;

#[unsafe(no_mangle)]
pub unsafe extern "system" fn layer_vkGetInstanceProcAddr(
    instance: vk::Instance, name: *const c_char,
) -> *const std::ffi::c_void {
    // loader guarantees NUL-terminated pName for the call's lifetime.
    let name = CStr::from_ptr(name).to_string_lossy().into_owned();
    if !config::read().enabled {
        // inert: still export vkCreateInstance (+ vkCreateDevice at device
        // level) purely to consume VK_LAYER_LINK_INFO and keep the chain
        // healthy, but every other name forwards to the next GIPA captured
        // during that minimal unwrap (reference layer's disabled branch).
        return crate::hooks::instance_fn(&name)
            .unwrap_or_else(|| crate::hooks::next_gipa_for(instance, name.as_ptr().cast()));
    }
    match crate::hooks::instance_fn(&name) {
        Some(f) => f,
        None => crate::hooks::next_gipa_for(instance, name.as_ptr().cast()),
    }
}
```

Both enabled and inert branches stay in the export map for `vkCreateInstance` only; the inert branch never resolves hooks other than the chain-unwrapping pair. Note: `crate::hooks::next_gipa_for` reads the captured chain pointer from the instance hook state — the pointer is stored by `layer_vkCreateInstance` when the loader unwraps the pNext chain, exactly like the reference layer's disabled branch.

Gate: if `!config(Config::global()).enabled` → return `next_gipa(instance, name)` *(pulled from the layer link info stored on first vkCreateInstance hook — inert mode never stores one; for inert instances the ProcAddr fns simply forward to the next GIPA obtained from the standard loader-internal pNext mechanism — port exactly reference lines 350–374 where `layerFunctions` map returns hooks only when enabled)*. Two core entries always public: `layer_vkGetInstanceProcAddr` itself + `vkCreateInstance`.

- [ ] **Step 4: Hook table + export map.** Port the ~30-fn next-pointer table from `${VKG_REF}/src/layer.cpp:19-150` and export map from `layer.cpp:318-340`. In Rust, two structs in `src/hooks.rs`:

```rust
#[derive(Clone, Copy)]
pub struct NextInstance {
    pub gipa: Option<unsafe extern "system" fn(vk::Instance, *const c_char) -> usize>,
    pub create_instance: Option<unsafe extern "system" fn(&vk::InstanceCreateInfo, *const vk::AllocationCallbacks, &vk::Instance) -> vk::Result>,
    pub destroy_instance: Option<unsafe extern "system" fn(vk::Instance, *const vk::AllocationCallbacks)>,
    pub pd_queue_props: Option<...>, pub pd_mem_props: Option<...>,
    pub pd_props: Option<...>, pub pd_surface_caps: Option<...>,
}
#[derive(Clone, Copy)]
pub struct NextDevice {
    pub dpa: ..., pub create_swapchain: ..., pub queue_present: ...,
    pub destroy_swapchain: ..., pub get_swapchain_images: ...,
    pub allocate_cmd: ..., pub free_cmd: ..., pub begin_cmd: ..., pub end_cmd: ...,
    pub create_cmd_pool: ..., pub destroy_cmd_pool: ..., pub create_image: ...,
    pub destroy_image: ..., pub image_mem_reqs: ..., pub bind_image_mem: ...,
    pub allocate_memory: ..., pub free_memory: ..., pub get_memory_fd: ...,
    pub create_semaphore: ..., pub destroy_semaphore: ..., pub get_semaphore_fd: ...,
    pub get_device_queue: ..., pub queue_submit: ..., pub cmd_pipeline_barrier: ...,
    pub cmd_blit_image: ..., pub acquire_next_image: ...,
    pub set_device_loader_data: ...,
}
```

Full fn-pointer types come from the matching `PFN_vk*` signatures in `ash::vk::pfn` — write them out explicitly per entry (no `...` in code; the ellipses above are layout notation only; the implementing task resolves them by copying PFN_vkXxx signatures for every listed name). Registries: `Mutex<HashMap<isize, NextInstance>>` keyed by `vk::Instance.as_raw()`, same per `vk::Device`, plus `Mutex<HashMap<isize, DevCtx>>` and swapchain maps for Task 9. `logLimitN` port: `rate_limit(key: &str, every: usize) -> bool` with a `HashMap<&'static str, u32>` counter.

- [ ] **Step 5: Build gate** — `cargo build`. `nm -D target/release/libvkframegen_x2.so | grep layer_vk` → both symbols. Then `python3 -m json.tool VkLayer_vkframegen_x2.json` → valid. Run `vulkaninfo --summary` (if loader present) and grep layer list for `VK_LAYER_vkframegen_x2`.

- [ ] **Step 6: Commit** — `git add -A && git commit -m "layer: exports, manifest, install script"`

---

### Task 3: Shader blob generation (one-time, throwaway tool, NOT committed)

**Files:**
- Create (in `/tmp/vkfg_shadertool/`, deliberately outside the repo): `main.cpp`, `CMakeLists.txt`
- Create (committed): `src/shaders/{mipmaps,alpha0,alpha1,alpha2,alpha3,beta0,beta1,beta2,beta3,beta4,gamma0,gamma1,gamma2,gamma3,gamma4,delta0,delta1,delta2,delta3,delta4,delta5,delta6,delta7,delta8,delta9,generate}.spv`, `${crate_root}/src/shaders.rs`

Tool reuses the reference's thirdparty DXVK-DXBC compiler + pe-parse (paths below) strictly as dev-time tooling.

- [ ] **Step 1: CMakeLists.txt:**

```cmake
cmake_minimum_required(VERSION 3.10)
project(vkfg_shadertool LANGUAGES CXX)
add_compile_options(-fPIC -Wno-deprecated-declarations)
set(REF $ENV{HOME}/repos/the reference C++ checkout)
add_subdirectory(${REF}/thirdparty/dxbc EXCLUDE_FROM_ALL)
add_subdirectory(${REF}/thirdparty/pe-parse/pe-parser-library EXCLUDE_FROM_ALL)
add_executable(tool main.cpp ${REF}/src/extract/trans.cpp)
target_include_directories(tool PRIVATE
  ${REF}/include ${REF}/thirdparty/dxbc
  ${REF}/thirdparty/pe-parse/pe-parser-library/include
  ${REF}/v3.1_include ${REF}/thirdparty)
target_link_libraries(tool dxbc pe-parse)
```

(trans.cpp include of `dxbc_modinfo.h` etc. — adjust include dirs until clean; add `#include <thirdparty/spirv.hpp>` header path `${VKG_REF}/thirdparty/spirv.hpp` if needed.)

- [ ] **Step 2: main.cpp** — performance-mode name→resource-id map (from reference `src/extract/extract.cpp` `nameIdxTable`, `p_` entries only):

```cpp
// p_mipmaps=255, p_alpha[0..3]=290-293, p_beta[0..4]=298-302,
// p_gamma[0]=280, p_gamma[1]=282, p_gamma[2]=283, p_gamma[3]=284, p_gamma[4]=285,
// p_delta[0]=280, p_delta[1]=286, p_delta[2]=287, p_delta[3]=288, p_delta[4]=289,
// p_delta[5]=281, p_delta[6]=294, p_delta[7]=295, p_delta[8]=296, p_delta[9]=297,
// p_generate=256
```

Complete tool source (port of reference `extract.cpp` + `trans.cpp` stripped of config, with output dir arg; no config dependency, no JSON, no logging):

```cpp
#include <pe-parse/parse.h>
#include <cstdint>
#include <cstddef>
#include <cstdio>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {
std::unordered_map<uint32_t, std::vector<uint8_t>> resources;
int on_resource(void*, const peparse::resource& res) {
    if (res.type != peparse::RT_RCDATA || res.buf == nullptr || res.buf->bufLen <= 0)
        return 0;
    std::vector<uint8_t> data(res.buf->bufLen);
    std::copy_n(res.buf->buf, res.buf->bufLen, data.data());
    resources[res.name] = data;
    return 0;
}

const std::unordered_map<std::string, uint32_t> NAME_IDS = {{
    { "mipmaps", 255 }, { "generate", 256 },
    { "alpha0", 290 }, { "alpha1", 291 }, { "alpha2", 292 }, { "alpha3", 293 },
    { "beta0", 298 }, { "beta1", 299 }, { "beta2", 300 }, { "beta3", 301 }, { "beta4", 302 },
    { "gamma0", 280 }, { "gamma1", 282 }, { "gamma2", 283 }, { "gamma3", 284 }, { "gamma4", 285 },
    { "delta0", 280 }, { "delta1", 286 }, { "delta2", 287 }, { "delta3", 288 }, { "delta4", 289 },
    { "delta5", 281 }, { "delta6", 294 }, { "delta7", 295 }, { "delta8", 296 }, { "delta9", 297 },
}};

struct BindingOffsets { uint32_t bindingIndex, bindingOffset, setIndex, setOffset; };
}

// verbatim port of reference translateShader (binding reindex patch)
std::vector<uint8_t> translate(const std::vector<uint8_t>& bytecode);

#include "dxbc_modinfo.h"
#include "dxbc_module.h"
#include "dxbc_reader.h"
#include <thirdparty/spirv.hpp>  // adjust to the reference thirdparty header location
#include <algorithm>

std::vector<uint8_t> translate(const std::vector<uint8_t>& bytecode) {
    dxvk::DxbcReader reader(reinterpret_cast<const char*>(bytecode.data()), bytecode.size());
    dxvk::DxbcModule module(reader);
    const dxvk::DxbcModuleInfo info{};
    auto code = module.compile(info, "CS");

    std::vector<BindingOffsets> offsetsPerId;
    std::vector<uint32_t> varIds;
    for (auto ins : code) {
        if (ins.opCode() == spv::OpDecorate) {
            uint32_t varId = ins.arg(1);
            if (ins.arg(2) == spv::DecorationBinding) {
                offsetsPerId.resize(std::max(offsetsPerId.size(), size_t(varId + 1)));
                offsetsPerId[varId].bindingIndex = ins.arg(3);
                offsetsPerId[varId].bindingOffset = ins.offset() + 3;
                varIds.push_back(varId);
            }
            if (ins.arg(2) == spv::DecorationDescriptorSet) {
                offsetsPerId.resize(std::max(offsetsPerId.size(), size_t(varId + 1)));
                offsetsPerId[varId].setIndex = ins.arg(3);
                offsetsPerId[varId].setOffset = ins.offset() + 3;
            }
        }
        if (ins.opCode() == spv::OpFunction)
            break;
    }
    std::vector<BindingOffsets> valid;
    for (uint32_t id : varIds)
        if (offsetsPerId[id].bindingOffset) valid.push_back(offsetsPerId[id]);
    for (size_t i = 0; i < valid.size(); i++)
        code.data()[valid.at(i).bindingOffset] = static_cast<uint8_t>(i);

    std::vector<uint8_t> out(code.size());
    std::copy_n(reinterpret_cast<uint8_t*>(code.data()), code.size(), out.data());
    return out;
}

int main(int argc, char** argv) {
    if (argc != 2) { std::fprintf(stderr, "usage: tool <outdir>\n"); return 1; }
    const char* dllPath = std::getenv("VKG_DLL");
    peparse::parsed_pe* dll = peparse::ParsePEFromFile(dllPath);
    if (!dll) { std::fprintf(stderr, "cannot read DLL\n"); return 1; }
    peparse::IterRsrc(dll, on_resource, nullptr);
    peparse::DestructParsedPE(dll);

    std::filesystem::create_directories(argv[1]);
    for (const auto& [name, id] : NAME_IDS) {
        auto it = resources.find(id);
        if (it == resources.end()) {
            std::fprintf(stderr, "missing resource %u\n", id); return 1;
        }
        auto spirv = translate(it->second);
        auto path = std::filesystem::path(argv[1]) / (name + ".spv");
        FILE* f = std::fopen(path.string().c_str(), "wb");
        std::fwrite(spirv.data(), 1, spirv.size(), f);
        std::fclose(f);
    }
    std::fprintf(stderr, "done\n");
    return 0;
}
```

- [ ] **Step 3: Build + run:** `cd /tmp/vkfg_shadertool && cmake -B build && cmake --build build && ./build/tool /home/cecile/repos/vkframegen/src/shaders/`. Verify: 26 files ≥ 300 bytes each; each starts with magic `07 23 0F` (SPIR-V little endian) — `for f in *.spv; do xxd -l4 $f; done`.

- [ ] **Step 4: Diff-check** — for 2-3 blobs (e.g. alpha2, generate), compare against reference-runtime SPIR-V (can extract via reference `Extract::translateShader` called with same input in a debugger session, or trust byte-identical trans.cpp port). Byte equality not required vs upstream binary release; internal consistency is the gate.

- [ ] **Step 5: Commit** — `cp /tmp/vkfg_shadertool/*.spv src/shaders/ && git add src/shaders && git commit -m "shaders: import performance-mode SPIR-V blobs (dev-time conversion)"`

---

### Task 4: Engine scaffolding: error + core Vulkan object wrappers

**Files:**
- Create: `src/fgi/mod.rs`, `src/fgi/error.rs`, `src/fgi/core.rs`, `src/fgi/instance.rs`
- Port sources: `${VKG_REF}/framegen/src/common/exception.cpp`, `core/{image,semaphore,fence,commandbuffer,commandpool,descriptorpool,descriptorset,buffer,sampler,shadermodule,pipeline}.cpp`

**Interfaces:**
- Produces (all in `fgi`): `VulkanError { result: vk::Result, msg: String }` implementing `std::error::Error`; `Core::Image` (three constructors: owned internal, imported `fd`, and `new_view` sampled-info only variants; `get_extent/get_format/get_layout/set_layout/get_aspect/get_view/get_handle`); `Core::Semaphore` (timeline `new_t(initial)`, fd-import `from_fd(device, i32)`, plain `new`); `Core::Fence` (wait/reset); `Core::CommandBuffer` (begin/dispatch/end/submit with optional timeline wait/signal value vecs + fence, state machine Empty→Recording→Full→Submitted enforced with logic errors); `Core::CommandPool`; `Core::DescriptorPool`; `Core::DescriptorSet` + `DescriptorSetUpdateBuilder` `add(type, Image|Sampler|Buffer|nothing).build()` (explicit descriptor tests below); `Core::Buffer` (host-visible upload, size padded to struct); `Core::Sampler`; `Core::ShaderModule(code, descriptorTypes: &[(count, vk::DescriptorType)])`; `Core::Pipeline` (bind). All dispatch loaded via `instance.rs::loaded` fn pointers (no volk — resolve `vkGetDeviceProcAddr`/`vkGetInstanceProcAddr` chains at construction).

- [ ] **Step 1:** Port exception type + each core object following the C++ file line-by-line. Ownership: every handle lives in `Arc<HandleBox<T>>` where

```rust
struct HandleBox<T, F: FnMut(T)>(Option<T>, F);
impl<T, F: FnMut(T)> Drop for HandleBox<T, F> {
    fn drop(&mut self) { if let Some(h) = self.0.take() { (self.1)(h); } }
}
impl<T, F: FnMut(T)> HandleBox<T, F> {
    unsafe fn handle(&self) -> T { /* invariant: handle only used while any
        referencing object is alive, same reasoning as the shared_ptr rows */ }
}
```

mirroring the shared_ptr + captured-deleter pattern. Callers hold `Clone` cheap handles.
- [ ] **Step 2:** `image.rs` layouts: internal-shape (`shared_ptr<VkImageLayout>`) becomes `Arc<AtomicU32>` storing `vk::ImageLayout` raw; `set_layout` mutates. Preserve this — the dense engine relies on the shared mutable layout state.
- [ ] **Step 3:** Instance wrapper (`instance.rs`): port `core/instance.cpp` — no env leak: creates Vulkan 1.3 instance (no extensions), stores fn pointers through `vkGetInstanceProcAddr` on its own instance. Device wrapper (`fgi/device.rs`): port `core/device.cpp` — deviceUUID match with `0x1463ABAC` fallback, compute family last-match selection, features pNext chain exactly as C++ (robustness2.nullDescriptor, 1.3 synchronization2, 1.2 timelineSemaphore+vulkanMemoryModel), one compute queue priority 1.0.
- [ ] **Step 4:** `cargo build && cargo clippy` — expected zero errors. Engine has no external test harness at this stage (Vulkan calls impossible to unit-test without a device); correctness gate is compile + later live test.
- [ ] **Step 5: Commit** — `git add -A && git commit -m "fgi: core object ports"`

---

### Task 5: Engine pools + shader skeleton plumbing

**Files:**
- Create: `src/fgi/pool.rs`, `src/fgi/shaders_blob.rs`
- Port sources: `${VKG_REF}/framegen/src/pool/{shaderpool,resourcepool}.cpp`

**Interfaces:**
- Consumes: Task-4 core objects; `include_bytes!` blobs from `src/shaders/*.spv` declared in generated `src/shaders_blob.rs`.
- Produces: `ShaderPool::get_shader(device, name, types: &[(usize, vk::DescriptorType)]) -> Core::ShaderModule`, `get_pipeline(device, name)`; `ResourcePool::get_buffer(device, timestamp: f32, first_iter: bool, first_iter_s: bool)` (hash: f32 bits + two bool-shifted bits; struct layout `{ inputOffset:[u32;2], firstIter:u32, firstIterS:u32, advancedColorKind:u32, hdrSupport:u32, resolutionInvScale:f32, timestamp:f32, uiThreshold:f32, pad:[u32;3] }` — total 48 bytes; ACTUALLY count: 2+1+1+1+1+1+1+1+3 = 12 words = 48 bytes, matches C++ layout when compiled ×86_64 — verify with static_assert equivalent `const _: () = assert!(std::mem::size_of::<ConstantBuffer>() == 48);`), `get_sampler(device, address_mode, compare_op, is_white)` (hash mode<<0|compare<<8|white<<16). Map: reference logical names `{p_mipmaps→"mipmaps", p_alpha[i]→"alpha{i}", p_beta[i]→"beta{i}", p_gamma[i]→"gamma{i}", p_delta[i]→"delta{i}", p_generate→"generate"}`.

- [ ] **Step 1:** Port both pools 1:1. `ConstantBuffer` size assert must compile.
- [ ] **Step 2:** `src/shaders_blob.rs`: layout-driven — handwrite (not generated; list is fixed):

```rust
pub const MIPMAPS: &[u8] = include_bytes!("shaders/mipmaps.spv");
pub const ALPHA: [&[u8]; 4] = [
    include_bytes!("shaders/alpha0.spv"), include_bytes!("shaders/alpha1.spv"),
    include_bytes!("shaders/alpha2.spv"), include_bytes!("shaders/alpha3.spv")];
pub const BETA: [&[u8]; 5] = [
    include_bytes!("shaders/beta0.spv"), include_bytes!("shaders/beta1.spv"),
    include_bytes!("shaders/beta2.spv"), include_bytes!("shaders/beta3.spv"),
    include_bytes!("shaders/beta4.spv")];
pub const GAMMA: [&[u8]; 5] = [
    include_bytes!("shaders/gamma0.spv"), include_bytes!("shaders/gamma1.spv"),
    include_bytes!("shaders/gamma2.spv"), include_bytes!("shaders/gamma3.spv"),
    include_bytes!("shaders/gamma4.spv")];
pub const DELTA: [&[u8]; 10] = [
    include_bytes!("shaders/delta0.spv"), include_bytes!("shaders/delta1.spv"),
    include_bytes!("shaders/delta2.spv"), include_bytes!("shaders/delta3.spv"),
    include_bytes!("shaders/delta4.spv"), include_bytes!("shaders/delta5.spv"),
    include_bytes!("shaders/delta6.spv"), include_bytes!("shaders/delta7.spv"),
    include_bytes!("shaders/delta8.spv"), include_bytes!("shaders/delta9.spv")];
pub const GENERATE: &[u8] = include_bytes!("shaders/generate.spv");
pub fn blob(name: &str) -> Option<&'static [u8]> {
    match name {
        "mipmaps" => Some(MIPMAPS),
        "generate" => Some(GENERATE),
        _ => {
            let (kind, idx) = name.split_at(name.len() - 1);
            let data = kind.eq_ignore_ascii_case("alpha").then_some(ALPHA)
                .or_else(|| kind.eq_ignore_ascii_case("beta").then_some(BETA))
                .or_else(|| kind.eq_ignore_ascii_case("gamma").then_some(GAMMA))
                .or_else(|| kind.eq_ignore_ascii_case("delta").then_some(DELTA))?;
            data.get(idx.parse::<usize>().ok()?).copied()
        }
    }
}
```

- [ ] **Step 3:** `cargo build && cargo clippy && cargo test` (assert ConstantBuffer size, blob lookup). Commit — `git commit -m "fgi: shader + resource pools"`

---

### Task 6: Engine shader passes

**Files:**
- Create: `src/fgi/pass.rs` (+ submodule per pass), from `${VKG_REF}/framegen/v3.1p_src/shaders/{mipmaps,alpha,beta,gamma,delta,generate}.cpp` (ctor: builds shader module + pipeline + descriptor sets; `Dispatch(buf, frame_idx[, pass])`: barrier build + pipeline bind + descs bind + dispatch)

**Interfaces:**
- Consumes: Task-4/5 objects.
- Produces: `Mipmaps::new(&EngineCtx, in0, in1)` → 7 mipmap chain outputs at `flowScale` divisor extents, descriptor layout `{1 UBO, 1 SAMPLER, 1 SAMPLED_IMAGE, 7 STORAGE_IMAGE}`; `Alpha::new(&EngineCtx, mipmaps_out[i])` (port alpha.cpp, 7 instances); `Beta::new(&EngineCtx, alpha[0].get_out_images())`; `Gamma::new(&EngineCtx, alpha[6-i].outs, beta.outs.min(6-i, 5), gamma[i-1] opt)`; `Delta::new(&EngineCtx, alpha[6-i].outs, beta.outs(6-i), gamma[i-1] opt, delta[i-5].out1 opt, delta[i-5].out2 opt)`; `Generate::new(&EngineCtx, in0, in1, gamma[6].out, delta[2].out1, delta[2].out2, out_fds, format)` with `{1 UBO, 2 SAMPLER, 5 SAMPLED_IMAGE, 1 STORAGE_IMAGE}` layout, per-pass buffers at `(i+1)/(generationCount+1)` timestamps.

- [ ] **Step 1:** Port mipmaps.cpp + generate.cpp first (worst understood). Then alpha, beta, gamma, delta — reading each C++ file as port source; they are 138/162/189/322 lines; preserve descent-order + all descriptor updates exactly (implicit ordering inside `Dispatch` is algorithmic; comments leave as-is).
- [ ] **Step 2:** `cargo build && cargo clippy`. `#[cfg(test)]` module verifying pipeline descriptor-type layouts match the C++ `getShader` tables for all 6 passes (pure data check).
- [ ] **Step 3: Commit** — `git commit -m "fgi: pass pipeline ports"`

---

### Task 7: Engine context + public boundary

**Files:**
- Create: `src/fgi/context.rs`
- Port source: `${VKG_REF}/framegen/v3.1p_src/{context.cpp, engine entry .cpp}`

**Interfaces:**
- Produces (crate-public `fgi` API; fds are raw `std::os::fd::RawFd`, ownership semantics mirror the C++ "import closes the fd" contract):
  `pub unsafe fn initialize(device_uuid: u64, hdr: bool, flow_scale: f32, generation_count: u64) -> Result<(), VulkanError>` (idempotent when already initialized)
  `pub fn create_context(in0: RawFd, in1: RawFd, out: &[RawFd], extent: vk::Extent2D, format: vk::Format) -> Result<i32, VulkanError>`
  `pub fn present_context(id: i32, in_sem: RawFd, out_sem: &[RawFd]) -> Result<(), VulkanError>`
  `pub fn delete_context(id: i32) -> Result<(), VulkanError>`
  `pub fn finalize()`
- `Context::new` ports v3.1p context.cpp ctor verbatim (import inImg_0/in_1 fd images, 8-slot `RenderData` arrays sized generationCount=1, chain-shader creation with the alpha/beta/gamma/delta descent shown in the reference).
- `Context::present` ports the present fn with exact ordering: (3) previous-slot fence wait → (1) mipmaps/alpha/beta cmdBuffer1 with in-semaphore wait + `VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT` wait-stage + internal-signal → (2) per-pass cmdBuffers2 with internalSem wait, outSem (+ completionFence) signals — timeline value logic preserved (engine-side semaphores are timeline where pooled, fd-imported binary where crossing).

- [ ] **Step 1:** Port the engine entry .cpp state machine into `fgi` statics: `Mutex<Option<EngineState>>` with instance+device+`HashMap<i32, Context>`; `initialize` skips if present; `finalize` clears contexts, device wait idle, drops device+instance.
- [ ] **Step 2:** `cargo build && cargo clippy`. Port-committed smoke check: engine `initialize()` should fail cleanly (VulkanError) without a submission — log no state change on error.
- [ ] **Step 3: Commit** — `git commit -m "fgi: context + public engine boundary"`

---

### Task 8: Layer-side swapchain context (mini objects + copy + present protocol)

**Files:**
- Create: `src/mini.rs`, `src/devctx.rs`, `src/swapctx.rs`
- Port sources: `${VKG_REF}/src/mini/{image,semaphore,commandbuffer,commandpool}.cpp`, `src/utils/utils.cpp` (`copyImage` portion), `src/context.cpp`

**Interfaces:**
- Consumes: `fgi` public API (Task 7), `hooks::NextDevice` table (Task 2/9), blobs/config.
- Produces: `mini::Image` (external-memory-**export** ctor with `&mut i32` out-fd via chain `vkGetMemoryFdKHR`, plain ctor without fd); `mini::Semaphore` (export `&mut i32` via `vkGetSemaphoreFdKHR`, plain); `mini::CommandBuffer` with `submit(queue, wait: &[vk::Semaphore], signal: &[vk::Semaphore])` (binary semaphores, no timeline values), `mini::CommandPool`; `utils::copy_image(buf, src, dst, w, h, pre_stage, post_stage, make_src_presentable: bool, make_dst_presentable: bool)`; `DevCtx { device, physical_device, queue_family_idx, queue }` built in `vkCreateDevice` post-step (port hooks `myvkCreateDevicePre/Post`: find graphics family among *enabled* queue create infos, chain `vkGetDeviceQueue`, `vkSetDeviceLoaderData`); `SwapCtx::new(dev_ctx, swapchain, extent, images)` — 8-slot pass table, frame_0/frame_1 export images (COPY_DST usage), 1 out export image (COPY_SRC usage), builds `fgi::create_context(in0_fd, in1_fd, [out_fd], extent, format)` (format: `VK_FORMAT_R16G16B16A16_SFLOAT` always, or `VK_FORMAT_R8G8B8A8_UNORM` if `VKFRAMEGEN_HDR=1`).

**Crucial:** `SwapCtx::new` failure → per-swapchain permanent passthrough marker; swapchain creation itself must still return `VK_SUCCESS`.

- [ ] **Step 1:** Port mini objects + copyImage (two-layout dance: `PRESENT_SRC_KHR→TRANSFER_SRC_OPTIMAL` when make_src_presentable, `UNDEFINED→TRANSFER_DST_OPTIMAL` for dst, plus barriers back to `PRESENT_SRC_KHR` — read the full `copyImage` body in reference `src/utils/utils.cpp:111-190`).
- [ ] **Step 2:** Port `LsContext` ctor (frame copies inputs as engine-fed, 1 out image, per-slot: renderSemaphores[1], acquireSemaphores[1], postCopyBufs[1], postCopySemaphores[1], prevPostCopySemaphores[1], preCopySemaphores[2], preCopyBuf).
- [ ] **Step 3:** Port `SwapCtx::present(dev, pNext, queue, game_render_semas, present_idx)` — the 6-step dance, x2 → ref quantified to 1 iteration in the loop of step 3-5:

  1. precopy submit waits game semas + (frame_idx>0) previous slot's preCopySemaphores[1]; signals preCopySemaphores[0] (engine feed) + [1] (frame serialization).
  2. `fgi::present_context(id, precopy_fd, [render_sem_fd])`.
  3. chain `vkAcquireNextImageKHR(device, swapchain, u64::MAX, acquire_sem, NULL_HANDLE, &image_idx)` — fail → error path.
  4. postcopy command buffer: copy `out_n` → acquired swapchain image; waits [acquire_sem, render_sem]; signals [postcopy_sem, prevPostCopy_sem].
  5. `vkQueuePresentKHR` × 2: first swapchain=image_idx wait [postcopy_sem] with **app pNext**; second (real frame, present_idx) wait [prevPostCopy_sem] (prevPostCopySemaphores multi-slot logic collapses to indices [0]).
- [ ] **Step 4:** `cargo build && cargo clippy`. Commit — `git commit -m "mini + swapchain context: export objects, present protocol"`

---

### Task 9: Swapchain hooks + failure ladder wiring

**Files:**
- Modify: `src/hooks.rs` (fill swapchain hooks), `src/swapctx.rs`, `src/config.rs` (add `force_2x: AtomicBool` degradation flag)

**Interfaces:**
- Consumes: `SwapCtx`, `DevCtx`, `NextDevice` table, `fgi`.
- Produces: hook fn bodies for `vkCreateSwapchainKHR` / `vkQueuePresentKHR` / `vkDestroySwapchainKHR`; process-level degradation state (`force_2x=false` on engine init failure — permanently inert process, one-shot log); per-swapchain degradation counters (`consecutive_failures >= 3` → `passthrough: true` permanently for that swapchain); `global` registry `HashMap<VkSwapchainKHR, SwapStates>` + `HashMap<VkDevice, DevCtx>` in `Mutex`es.

- [ ] **Step 1:** Port `myvkCreateSwapchainKHR` including: +1 minImageCount (clamped to surface max via chain `vkGetPhysicalDeviceSurfaceCapabilitiesKHR`; log when clamped), OR-in TRANSFER usage bits, **present-mode force = VK_PRESENT_MODE_FIFO_KHR** (with `VkSwapchainPresentModeInfoEXT` pNext rewrite guard on every present as in `myvkQueuePresentKHR:180-200`), oldSwapchain cleanup, image enumeration, context build guarded by catch-all → success even when context build fails.
- [ ] **Step 2:** Port `myvkQueuePresentKHR`: locate dev/swapchain entries; on any map miss → log (rate-limited: same message suppressed to once per 5 occurrences — port `Utils::logLimitN` semantics) → chained present. Enabled path: call `SwapCtx::present`; failures → ladder + `VK_ERROR_INITIALIZATION_FAILED` only after logging. Disabled per-swapchain or process: chained present. Frame pacing: don't touch present mode rewrite if a chain element already installed `VK_SWAPCHAIN_PRESENT_MODE_INFO_EXT` — rewrite its entries instead (port reference exactly).
- [ ] **Step 3:** Port `myvkDestroySwapchainKHR` + `myvkDestroyDevice`: unregister maps first, then chain-destroy (use-after-free prevention order). Engine context delete → `fgi::delete_context` (`device wait idle` first per upstream).
- [ ] **Step 4:** `cargo build && cargo clippy && cargo test`. Commit — `git commit -m "hooks: swapchain present hooks + degradation ladder"`

---

### Task 10: Instance hooks + re-entrancy guard + constructor wiring

**Files:**
- Modify: `src/hooks.rs` (instance hook bodies), `src/lib.rs` (ctor)
- Port sources: `${VKG_REF}/src/layer.cpp` instance part, `${VKG_REF}/src/main.cpp` ctor, `${VKG_REF}/src/context.cpp:20-90` (no-op config reread replaced by env re-check)

**Interfaces:**
- Consumes: everything above.
- Produces: full `vkCreateInstance` + `vkCreateDevice` hook bodies; `#[used] #[link_section = ".init_array"]` constructor; instance-level extension additions (`VK_KHR_get_physical_device_properties2`, `VK_KHR_external_memory_capabilities`, `VK_KHR_external_semaphore_capabilities`).

- [ ] **Step 1:** Ctor: `log::init()` then `config::parse` once into `OnceLock`. If `enabled=false`, store and leave hooks uninstalled (pure forwarding from ProcAddr).
- [ ] **Step 2:** `vkCreateInstance` hook: walk pNext for `VK_LAYER_LINK_INFO` (`sType == VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO`, `function == VK_LAYER_LINK_INFO`), pull `pfnNextGetInstanceProcAddr`, advance `pLayerInfo` one link, resolve the ~6 instance fns, chain-create. Also `unsetenv("MESA_VK_WSI_PRESENT_MODE")` (port reference).
- [ ] **Step 3:** `vkCreateDevice` hook: walk for both `VK_LAYER_LINK_INFO` (`pfnNextGetDeviceProcAddr`) and `VK_LOADER_DATA_CALLBACK` (`pfnSetDeviceLoaderData`), resolve device fn table, chain-create with extension additions from Global Constraints list, build DevCtx.
- [ ] **Step 4:** Engine re-entrancy: before `fgi::initialize` (called inside first `SwapCtx::new`), `std::env::set_var("VKFRAMEGEN_DISABLE", "1")`; remove afterwards (`remove_var`). The loader checks `disable_environment` when creating the engine's own instance/device inside our process → nothing runs through us. Port reference `src/context.cpp:63-75` pattern (`setenv`/`unsetenv` around engine init).
- [ ] **Step 5:** `cargo build && cargo clippy && cargo test && cargo clippy -- -D warnings`.
- [ ] **Step 6: Commit** — `git commit -m "layer: instance/device hooks + ctor + re-entrancy guard"`

---

### Task 11: Install + live smoke test

**Files:**
- Modify (local): `~/.local/share/vulkan/implicit_layer.d/`

- [ ] **Step 1:** `cargo build --release && ./install.sh && ls ~/.local/share/vulkan/implicit_layer.d/` → both files present, JSON path rewritten.
- [ ] **Step 2:** If `vulkaninfo` available: `vulkaninfo --summary 2>&1 | grep -A2 vkframegen` → layer listed. (Loader picks up implicit layers from the user dir automatically.)
- [ ] **Step 3:** Inert run — `vkcube` with no env vars, `VKFRAMEGEN_LOG=/tmp/vkfg_inert.log`: app runs, log records "inert" only.
- [ ] **Step 4:** Enabled run — `VKFRAMEGEN=1 VKFRAMEGEN_LOG=/tmp/vkfg_on.log VKFRAMEGEN_LOG_LEVEL=trace vkcube`: log shows instance hook install → device hook → swapchain create → context build → present slots cycling. Visual: doubled frame pacing (user eyeballs; automated check = log-only).
- [ ] **Step 5:** Escape hatch — `VKFRAMEGEN=1 VKFRAMEGEN_DISABLE=1 vkcube`: identical to inert.
- [ ] **Step 6:** Capture log excerpts; fix any passthrough-fallback or semaphore-fd error found. Iterate until clean.

---

## Verification

- `cargo build && cargo clippy -- -D warnings && cargo test` — all green.
- `nm -D target/release/libvkframegen_x2.so | grep layer_vk` — 2 exports.
- Live: Task 11 steps.
