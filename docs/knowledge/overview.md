---
title: vkframegen: what it is and how it is layered
summary: A Rust Vulkan explicit instance layer that inserts generated frames between a game's presents and paces presents; map of its parts.
refs: AGENTS.md, README.md, src/lib.rs, Cargo.toml, docs/superpowers/specs/2026-10-14-vkframegen-design.md
---

vkframegen is a Vulkan **explicit instance layer** (`VK_LAYER_vkframegen`), built as the cdylib `libvkframegen.so`. It intercepts the game's swapchain presents, generates N−1 frames between consecutive real frames (multiplier N = 1–4) and paces presents so the game runs at refresh / N. It is a pure-Rust port of a C++ reference layer (lsfg-vk) trimmed to its performance mode; many types say "C++-reference mirror" and keep the reference's ordering on purpose, so future diffs against it stay easy.

Two frame-generation models: the project's own `tiny` network, the default and the only one of a default build, which needs no DLL; and the reference's LSFG shaders, behind the opt-in Cargo feature `lsfg` (`cargo build --features lsfg`), which need the user's `Lossless.dll`.

Layers, from the game inward:

1. **Layer entry** (`src/lib.rs`, `src/layer.rs`): loader-facing `vkGet*ProcAddr`, config read once at load.
2. **Hooks** (`src/hooks.rs`): the intercepted Vulkan calls and the per-handle registries.
3. **Game-side device work** (`src/devctx.rs`, `src/swapctx.rs`, `src/mini.rs`): on the game's own device, copy each real frame into exported images, hand them to the engine, copy generated frames into swapchain images and present them.
4. **fgi engine** (`src/fgi/`): a _separate_ Vulkan instance and device owned by the layer, which imports those images and semaphores by fd and runs the compute shader chain.
5. **Shaders** (`shaders/fgi/`): rust-gpu compute shaders compiled to SPIR-V and embedded in the library.

Around it: `xtask/` (shader build chain and evaluation), `train/` (PyTorch training of `tiny`), `tests/`, `benches/`, `examples/`. `AGENTS.md` is the authoritative contract (env vars, build order, test rules); the design spec under `docs/superpowers/specs/` describes the current architecture.
