---
title: Hooks and per-handle registries
summary: src/hooks.rs: the intercepted Vulkan calls (instance, device, swapchain create/destroy, present), the next-layer dispatch tables and the global maps keyed by raw handle.
refs: src/hooks.rs, NextDevice, NextInstance, DevCtx, SwapStates, EngineInstanceGuard, env_disabled, lock_tracked, tests/engine_guard.rs
---

`src/hooks.rs` hooks `vkCreateInstance`, `vkCreateDevice`, `vkCreateSwapchainKHR`, `vkQueuePresentKHR` and the three destroys. Each hook is an `extern "system"` `*_inner` wrapper around a testable `*_body`.

- **Dispatch**: `capture_instance_link` / `capture_device_link` read the loader's link info. `NextInstance` / `NextDevice` hold the next layer's function pointers, resolved by `NextDevice::resolve_all`, plus `resolve_pacing` for the present-wait entry points.
- **Registries**: global `OnceLock<Mutex<HashMap<isize, …>>>` maps keyed by raw handle: `NEXT_INSTANCE`, `NEXT_DEVICE`, `DEV_CTX` (`DevCtx`, the game device's state), `SWAPCHAIN_CTX`, and `SWAP_STATES` (`SwapStates`, per swapchain: the forced present mode, the engine-backed `SwapState` or the multiplier-1 `PacedSwapchain`, and failure-ladder state). Locks go through `lock_tracked`, which records the locks held for debugging.
- **Create swapchain**: forces FIFO, adds images (`devctx::swapchain_image_count`) and builds the `SwapState`. On any failure the swapchain is still created and marked passthrough.
- **Present**: passes through while inert or degraded, rewrites any `VkSwapchainPresentModeInfoEXT` to FIFO, then calls `SwapState::present` or `PacedSwapchain::present`.
- **Re-entrancy**: the engine creates its own instance and device in this process, and the layer gets loaded into them too. `EngineInstanceGuard` sets a flag (`env_disabled`) that makes every hook pass through while that happens.

`rate_limit` samples repeated failure logs.
