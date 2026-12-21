---
title: Failure ladder: how errors degrade to passthrough
summary: Errors never crash the host: engine init failure latches the process off, and three consecutive present failures turn one swapchain into permanent passthrough.
refs: src/hooks.rs, src/config.rs, SwapStates, disable_force_2x
---

The rule is to log an error and fall back to passthrough, never to fail the host.

- **Process level**: if the engine fails to initialize, `config::disable_force_2x` latches frame generation off for the process. Swapchains created later are created normally but marked `passthrough`.
- **Swapchain creation**: if building the `SwapState` fails, the swapchain is still created through the chain, and its `SwapStates` entry has `passthrough = true` and no context.
- **Present**: `hook_vkQueuePresentKHR_body` counts `consecutive_failures` per swapchain and resets the count on success. At 3 failures the swapchain becomes permanent passthrough. A failed present is not retried (the reference does not re-present). The failure is turned into an app-visible `vk::Result`.
- **Unknown handles**: a swapchain missing from `SWAP_STATES` is presented through the chain unchanged.
- **Panics** at the loader boundary are caught in `src/layer.rs`.
