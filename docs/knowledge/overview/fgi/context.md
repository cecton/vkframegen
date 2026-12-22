---
title: Engine state, contexts and the public boundary
summary: fgi::context: the Mutex<Option<EngineState>>, per-swapchain Context with 8 render slots, Model/Chain selection, and the fd-taking API the layer calls.
refs: src/fgi/context.rs, initialize, create_context, present_context, FdClaim, Model, Chain, Context
---

A process-global `Mutex<Option<EngineState>>` replaces the reference's namespace statics. `initialize(device_uuid, hdr, flow_scale, generation_count, model)` builds it once; later calls do nothing. Drop order is protocol: contexts drop first, then the pools, then the device, then the instance.

- `create_context(in0, in1, out, extent, format)` imports the input and output images from `OwnedFd`s, builds the `Chain` and returns an `i32` id (`next_id`: a cycling counter where the reference used `rand()`). Passing no fds gives plain allocations, which is how the headless harnesses use it.
- `Context` has two inputs and `data: [RenderData; 8]`, one slot per `frame_idx % 8`. Each slot holds the in, internal and out semaphores, the fences, and the command buffers: `cmd_buffer1` runs once per real frame, `cmd_buffers2` once per generated frame.
- `present_context(id, in_sem, out_sem)` takes the semaphores as `FdClaim`s, which own the fd until the import consumes it, so an early return closes it exactly once.
- `Model` (`Tiny` by default, or `Lsfg`, which exists only with the `lsfg` feature, like `Chain::Lsfg`) picks the `Chain`. `Chain::dispatch_frame` / `dispatch_pass` record the passes. `Chain::with_outputs` is public so that `examples/eval.rs` and `tests/tiny_parity.rs` can drive a chain directly.
