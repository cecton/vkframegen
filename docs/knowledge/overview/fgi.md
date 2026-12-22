---
title: fgi: the frame-generation engine
summary: src/fgi/: a private Vulkan 1.3 instance and compute device, owned by the layer, that imports the game's frames by fd and runs the tiny shader chain (or LSFG's, with the lsfg feature).
refs: src/fgi/mod.rs, src/fgi/context.rs, src/fgi/utils.rs, src/fgi/error.rs, src/fgi/shaders_blob.rs, VulkanError, BarrierBuilder
---

`src/fgi/` is a port of the reference engine (lsfg-vk's "v3.1p" entry points). It runs on its **own** Vulkan instance and device, not on the game's. The layer hands it images and semaphores as opaque fds.

Parts (one child entry each):

- `context.rs`: the process-global engine state and the public boundary (`initialize`, `create_context`, `present_context`, `delete_context`, `wait_idle`, `finalize`), plus `Model` and `Chain`.
- `instance.rs`, `device.rs`, `forward.rs`: the private instance, the device, and their resolved function tables.
- `core/`: RAII wrappers over the engine's Vulkan objects.
- `pass/`: the shader passes of the two chains (`tiny`, always built, and LSFG, only with the Cargo feature `lsfg`), with `EngineCtx`, the aggregate every pass is built from.
- `pool/`, `shaders_blob.rs`: caches of shader modules, pipelines, constant buffers and samplers, and the embedded SPIR-V (the LSFG modules only with the `lsfg` feature; without it `entry`/`blob` know only the `tiny_*` names).
- `utils.rs`: `BarrierBuilder`. `error.rs`: `VulkanError`, which carries a `vk::Result` and a message.
