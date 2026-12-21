---
title: Configuration, the force_2x latch, and logging
summary: Config parsed from VKFRAMEGEN_* env vars, the process-wide latch that disables frame generation after an engine failure, and the log sink.
refs: src/config.rs, src/log.rs, Config, force_2x, disable_force_2x
---

`src/config.rs`: `Config` (`enabled`, `flow_scale`, `hdr`, `model`, `multiplier`) is parsed by `Config::parse` from the `VKFRAMEGEN_*` variables (contract table in `AGENTS.md`). An invalid model, multiplier or flow scale leaves the layer disabled rather than guessing. `VKFRAMEGEN_DISABLE=1` is folded into `enabled` here, so the hooks never read the environment per call.

`FORCE_2X` is a process-global latch (`force_2x`, `disable_force_2x`). It starts true, and the first engine initialization failure flips it to false for the rest of the process, logged once. Every swapchain created afterwards is passthrough, so a broken engine does not cause a storm of retries.

`src/log.rs`: one global `LogState` with a level (`VKFRAMEGEN_LOG_LEVEL`, default info) that writes to the file named by `VKFRAMEGEN_LOG`, or to stderr, prefixing each line with the OS thread id. The `log_*!` macros wrap `log::write`.
