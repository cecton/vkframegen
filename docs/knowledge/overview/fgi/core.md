---
title: fgi::core: Vulkan object wrappers of the engine
summary: Clonable RAII wrappers (buffer, image, semaphore, fence, pools, descriptor set, shader module, pipeline, sampler) mirroring the reference's shared_ptr-with-deleter objects.
refs: src/fgi/core/mod.rs, src/fgi/core/image.rs, src/fgi/core/semaphore.rs, src/fgi/core/buffer.rs, src/fgi/core/commandbuffer.rs, src/fgi/core/shadermodule.rs, src/fgi/core/pipeline.rs, src/fgi/core/descriptorset.rs, src/fgi/core/descriptorpool.rs, src/fgi/core/commandpool.rs, src/fgi/core/fence.rs, src/fgi/core/sampler.rs
---

`src/fgi/core/mod.rs` defines the handle cell. Clones share one handle, and a captured deleter destroys it when the last clone drops, like the reference's `shared_ptr` with a custom deleter. Files:

- `image.rs`: image, memory and view, created plain or imported from an fd. The current layout lives in a shared `Arc<AtomicU32>`, so a transition recorded through one clone is visible to all of them. `utils::BarrierBuilder` reads and updates it.
- `semaphore.rs`: binary or timeline semaphores, plus import from an opaque fd.
- `buffer.rs`: host-visible, coherent buffer filled with its data at creation (the 48-byte constant buffer).
- `commandbuffer.rs`: Empty → Recording → Full → Submitted state, shared across clones.
- `shadermodule.rs`: SPIR-V module plus its descriptor set layout. The bindings are built from a list of descriptor types, numbered in order.
- `pipeline.rs`: compute pipeline. It takes the entry point name as a parameter, because reference blobs call it `main` and rust-gpu modules call it after the shader.
- `descriptorpool.rs`, `descriptorset.rs` (with `DescriptorSetUpdateBuilder`), `commandpool.rs`, `fence.rs`, `sampler.rs`.
