---
title: Per-swapchain present protocol (SwapState)
summary: src/swapctx.rs: the game-side half of frame generation; copies the real frame to the engine, presents generated frames, then the real one, in the reference's exact semaphore order.
refs: src/swapctx.rs, SwapState, PassInfo, format_for, feed_slot, create_context
---

`SwapState` exists for each swapchain with multiplier 2 or more. `SwapState::new` creates two input images, `frame_0` and `frame_1`, and one output image per generated frame (`out_n`), all exported with their memory as fds (`mini::Image::export_new`). It then calls `fgi::context::create_context` with those fds and builds an 8-slot `PassInfo` table (`SLOT_COUNT`, `slot_of`).

`present_with`, called by `present`, runs per real frame:

1. Copy the acquired swapchain image into `frame_0` or `frame_1`, alternating by `feed_slot`.
2. Let the engine render the intermediate frames, with semaphores exported as fds and claimed at once so each fd is closed exactly once.
3. For each generated frame, acquire a swapchain image, copy the output into it and present it. The app's pNext goes only on the first present.
4. Present the game's real frame, then pace (`present-pacing`).

The semaphore order is protocol copied from the reference: do not reorder it. Field order matters too: `cmd_pool` is declared after `pass_infos` so command buffers are freed before their pool. Freeing from a destroyed pool crashed RADV at teardown. `format_for` picks `R8G8B8A8_UNORM` with HDR and `R16G16B16A16_SFLOAT` otherwise.

The unit tests in its `protocol` module drive `present_with` against a stub `NextDevice` and check the event order.
