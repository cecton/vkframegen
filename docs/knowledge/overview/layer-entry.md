---
title: Layer entry points and load-time config
summary: How the loader reaches the layer: the ELF constructor, the exported vkGetInstanceProcAddr/vkGetDeviceProcAddr, and panic containment.
refs: src/lib.rs, src/layer.rs, layer_vkGetInstanceProcAddr, layer_vkGetDeviceProcAddr, VkLayer_vkframegen.json, install.sh
---

`src/lib.rs` registers a library constructor (an `.init_array` entry, `INIT_ARRAY`) that calls `layer::read`. It parses `Config::from_env` once and initializes logging, so logging works before the first hook. `src/layer.rs` keeps that `Config` in a `OnceLock` and exports `layer_vkGetInstanceProcAddr` and `layer_vkGetDeviceProcAddr`, the names the manifest `VkLayer_vkframegen.json` points the loader at.

Both lookups return the layer's hook for a name it intercepts (tables in `hooks::instance_fn`, `device_fn`, `destroy_fn`) and otherwise the next layer's pointer (`hooks::next_gipa_for` / `next_gpa_for`). Each runs inside `catch_unwind`: a panic is logged once (`log_panic_once`) and the lookup returns null instead of unwinding into the loader.

The manifest's `library_path` is `./libvkframegen.so`, relative to the manifest's directory, so `install.sh` copies both files side by side unchanged.
