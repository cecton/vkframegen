---
title: Shader/resource pools and embedded SPIR-V
summary: ShaderPool caches modules and pipelines by (shader, entry point); ResourcePool caches constant buffers and samplers; shaders_blob embeds the generated src/shaders/*.spv.
refs: src/fgi/pool/shader.rs, src/fgi/pool/resource.rs, src/fgi/pool/mod.rs, src/fgi/shaders_blob.rs, ShaderPool, ResourcePool
---

ShaderPool caches modules and pipelines by (shader, entry point); ResourcePool caches constant buffers and samplers; shaders_blob embeds the generated src/shaders/*.spv.

- `pool/shader.rs`: `ShaderPool` caches modules by name and pipelines by (shader name, entry point). It gets bytecode from `shaders_blob::blob` and the entry point name from `shaders_blob::entry`.
- `pool/resource.rs`: `ResourcePool` caches constant buffers and samplers. `ConstantBuffer` is the reference's 48-byte POD, 12 words. `first_iter` and `first_iter_s` only take part in the cache key, and their payload words stay 0, just as the C++ aggregate leaves them zero-initialized.
- `pool/mod.rs`: a poisoned pool mutex becomes a `VulkanError` instead of a panic.
- `shaders_blob.rs`: `include_bytes!` of `src/shaders/<entry>.spv`, produced by `cargo xtask shaders` (the `tiny` modules) and gitignored; the LSFG modules come from `cargo xtask shaders --lsfg` and are embedded only with the `lsfg` feature. The library therefore does not build until the shader chain has run (see `overview/xtask`). Its tests check that each descriptor table and entry point name matches the SPIR-V module; the LSFG checks run only with the feature.
