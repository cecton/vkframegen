---
title: tiny chain (the project's own network)
summary: fgi::pass::tiny: per real frame a feature-pyramid encode into one of two slots plus a static-pixel map; per generated frame refinement blocks, warp and blend.
refs: src/fgi/pass/tiny.rs, snap_flow_scale, tiny_shader_table, shaders/fgi/src/tiny.rs
---

`Model::Tiny` (`VKFRAMEGEN_MODEL=tiny`) runs the hand-written shaders of `shaders/fgi/src/tiny.rs`.

- **`dispatch_frame`** (once per real frame) encodes the new frame into a feature pyramid. There are two slots: the newest frame's features are in slot `frame_count % 2`, the previous frame's in the other, and frame 0 encodes both. It also runs `tiny_still`, which writes an R8 map of how static each pixel is between the two frames.
- **`dispatch_pass`** (once per generated frame) runs the prep and refinement blocks at that frame's timestamp, then `tiny_blend` warps and blends into the output, copying the static pixels. It reads the static map rather than per-pass state, so every multiplier works.
- `snap_flow_scale` rounds the configured flow scale to the nearest of 1, 0.5 and 0.25, the scales the network supports.
- `tiny_shader_table` gives each tiny entry point its descriptor types.

The PyTorch side, training and export are in `overview/train`. `tests/tiny_parity.rs` checks that the engine matches PyTorch.
