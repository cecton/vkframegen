---
title: Game device context and pacing extension setup
summary: src/devctx.rs: building DevCtx for the game's device, physical-device queries, swapchain image count, device uuid and whether pacing extensions can be enabled.
refs: src/devctx.rs, build_dev_ctx, swapchain_image_count, pacing_supported, device_uuid, DevCtx
---

`src/devctx.rs` collects what the layer needs about the game's device.

- `capture_pd_fns` snapshots the physical-device query functions at instance creation.
- `build_dev_ctx` fills `DevCtx`: graphics queue and family (`find_graphics_family`), memory properties, and the `pacing` flag.
- `pacing_supported` checks `PACING_EXTS` (`VK_KHR_present_id` and `VK_KHR_present_wait`) and their features. `vkCreateDevice` adds them when the app does not use present ids itself, and retries without them if the creation fails on a missing extension or feature.
- `swapchain_image_count` is the app's request plus one image per generated frame plus the graphics family index. The last term is an exact port of a quirk of the reference layer. The caller clamps the result to `max_image_count`.
- `device_uuid` packs `(vendorID, deviceID)`. The engine uses it to pick the same physical device on its own instance.
- `engine_flow_scale` converts the configured flow scale into the engine's inverse scale.
