---
title: mini: Vulkan wrappers on the game's device
summary: src/mini.rs: RAII images (plain and fd-exported), semaphores, command pool/buffers and copy_image, all called through the game device's NextDevice table.
refs: src/mini.rs, copy_image, choose_device_local_mem_type
---

`src/mini.rs` holds the small wrappers the layer uses on the **game's** device. It calls through `NextDevice` pointers, not through the engine's `fgi::core`.

- `Image`: `plain_new`, or `export_new`, whose memory is exportable as an opaque fd. Memory comes from `choose_device_local_mem_type`, which takes the first DEVICE_LOCAL type, as the reference does.
- `Semaphore`: `plain`, or `export` for handing a semaphore to the engine.
- `CommandPool`, and `CommandBuffer` with an Empty/Recording/Full/Submitted state.
- `copy_image`: records the barriers and the copy or blit between a swapchain image and a feed or output image.

Every wrapper frees its handle on `Drop`. The `ownership` tests check that partial failures neither leak nor double-free handles.
