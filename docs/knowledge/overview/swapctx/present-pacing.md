---
title: Present pacing (the frame limiter)
summary: Pacing and PacedSwapchain: present ids on real frames and vkWaitForPresentKHR on the previous one, bounded, self-disabling; also the whole layer at multiplier 1.
refs: src/swapctx.rs, Pacing, PacedSwapchain, PACING_TIMEOUT_NS, PACING_MAX_TIMEOUTS
---

`Pacing` gives each real present an increasing present id (generated frames get none). After the real present, `PacedSwapchain::pace` waits with `vkWaitForPresentKHR` for the _previous_ real frame. Under FIFO this holds the game back before it reads input, instead of letting finished frames queue up, so latency stays low with no setting.

- Each wait is bounded by `PACING_TIMEOUT_NS` (100 ms).
- Pacing turns off for the swapchain on any wait error, or after `PACING_MAX_TIMEOUTS` (3) timeouts in a row before any wait has succeeded, which is the case of a WSI that never reports presents. Once a wait has succeeded, a timeout is treated as a GPU hitch and pacing stays on.
- Pacing never fails the present.

It applies only when the device was created with the pacing extensions (`DevCtx::pacing`, see `overview/devctx`).

With multiplier 1 there is no `SwapState`. `PacedSwapchain::present` sends the app's own present with a `VkPresentIdKHR` prepended to its pNext (id on the first swapchain, 0 on the others), then paces.
