---
title: Engine instance, device and function tables
summary: fgi instance/device/forward: Vulkan 1.3 instance without extensions, device picked by (vendor, device) uuid, last compute queue, fixed feature chain, all entry points pre-resolved.
refs: src/fgi/instance.rs, src/fgi/device.rs, src/fgi/forward.rs
---

- `instance.rs`: creates a Vulkan 1.3 instance with no extensions, as the reference does. It is created inside `hooks::EngineInstanceGuard`, because the layer is loaded into this instance too.
- `device.rs`: picks the physical device whose `(vendorID, deviceID)` matches the game's `devctx::device_uuid`, with the reference's `0x1463ABAC` "first device" fallback. It takes the last compute-capable queue family and enables the reference's exact features: robustness2 `nullDescriptor`, synchronization2, timeline semaphores, and the Vulkan memory model. Fields are declared device first and instance last, so the device is destroyed while its instance is still alive.
- `forward.rs`: every entry point the engine uses, resolved once through `vkGetInstanceProcAddr` and `vkGetDeviceProcAddr` (the crate's equivalent of volk). A missing pointer is stored as `None` and becomes a `VulkanError`, never a call through null.
