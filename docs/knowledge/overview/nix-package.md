---
title: flake.nix: dev shell and installable package
summary: The flake's devShell and packages.default: a tiny-only, Linux-only offline build of the shaders and layer from three vendored lockfiles, installed where the loader's XDG_DATA_DIRS search finds it.
refs: flake.nix, nix/std-Cargo.lock, VkLayer_vkframegen.json, bin/vkframegen, INSTALL.md
---

`flake.nix` pins the one nightly rust-gpu accepts (`rustToolchain`) and exposes, for `x86_64-linux` and `aarch64-linux` only (the layer is a Linux cdylib):

- `devShells.default`: the toolchain, the Vulkan loader, headers and tools; `CPATH` points at the Vulkan headers for the DXBC translator `cargo xtask extract` compiles. CI runs inside it.
- `packages.default`: the installable layer, `tiny` model only. The `lsfg` feature needs the user's `Lossless.dll`, which must never reach the store or a binary cache, so the package never builds it.
- `checks.std-lockfile`: fails when `nix/std-Cargo.lock` differs from the toolchain's.

## The offline build

The sandbox has no network, so every crate cargo can resolve is vendored up front: a `symlinkJoin` of `importCargoLock` over three lockfiles. `Cargo.lock` covers the layer and xtask (with `spirv-builder` and `rustc_codegen_spirv`); `shaders/fgi/Cargo.lock` covers `spirv-std`; and `nix/std-Cargo.lock` covers the std library, because rust-gpu builds the shader crate with `-Zbuild-std=core`. That last one is a committed copy of the toolchain's `lib/rustlib/src/rust/library/Cargo.lock`: reading it from the toolchain at eval time would be import-from-derivation, which pure evaluation forbids. It must be refreshed on every nightly bump, and the check catches a forgotten one.

The build phase writes a `CARGO_HOME/config.toml` that replaces crates-io with the vendor directory and sets `net.offline`, then runs `cargo xtask shaders` and `cargo build --release --offline --package vkframegen --lib`.

## Where it installs

`$out/share/vulkan/explicit_layer.d/` holds `libvkframegen.so` and the unchanged manifest, whose `./libvkframegen.so` is relative to its own directory. The loader searches `explicit_layer.d` under `XDG_DATA_HOME` and then each `XDG_DATA_DIRS` entry, so a nix profile, `environment.systemPackages` or `home.packages` all work with no module. With the manual `VK_INSTANCE_LAYERS` form, an `install.sh` copy under `XDG_DATA_HOME` is found first and shadows the package (same layer name, first found wins).

`$out/bin/vkframegen` is the launcher `bin/vkframegen`, the same one `install.sh` puts in `~/.local/bin`. It keeps its `#!/bin/sh` (`dontPatchShebangs`, and `installCheckPhase` fails the build otherwise): Steam starts it with its overlay in `LD_PRELOAD`, which needs `libGL.so.1`, and outside NixOS a store bash does not find that library and dies before the first line. For the same reason the launcher clears `LD_PRELOAD` for its own `readlink` and `cat`, which `PATH` may take from Nix, but not for the program, which keeps the overlay.

The launcher resolves its own path (`readlink -f`, so the profile symlink leads to the store path) and prepends `../share/vulkan/explicit_layer.d` to `VK_ADD_LAYER_PATH` when the manifest is there. A desktop session on a non-NixOS host (and so Steam) often lacks `~/.nix-profile/share` in `XDG_DATA_DIRS`; this still finds the layer, makes the launcher's own build win over other copies, and pressure-vessel (Steam's container) imports layers from `VK_ADD_LAYER_PATH` too. On `PATH` the two launchers compete (`~/.nix-profile/bin` usually comes first), which is one more reason to keep a single install route.

The library needs only libc, libgcc_s and ld-linux; libvulkan is `dlopen`ed (`ash::Entry::load`) and resolves to the loader the app already has, so `vulkan-loader` is deliberately not in its RUNPATH.

Panic locations compiled into the library embed source paths from two store paths: generic std code inlined into the layer points at the toolchain's `rust-src`, and the vendored crates keep the vendor directory's path (cargo does not resolve its symlinks). Nix would keep both as runtime dependencies, about 3.3 GiB of build inputs, so `postFixup` blanks their hashes with `remove-references-to` (same length, panic messages still name the file) and the runtime closure is only glibc and gcc-lib, about 55 MiB. `disallowedReferences = [ rustToolchain vendor ]` fails the build if either comes back, but nothing in CI builds the package, so the guard only runs on a manual `nix build`.
