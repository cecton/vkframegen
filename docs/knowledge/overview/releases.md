---
title: Binary releases and the Homebrew tap
summary: release.yml builds a portable tiny-only tarball on a v* tag and publishes it; a second job points Formula/vkframegen.rb at it so brew upgrade (Bazzite's updater) follows releases.
refs: .github/workflows/release.yml, Formula/vkframegen.rb, install.sh, INSTALL.md
---

Releases exist for distros where building is impractical: Bazzite and SteamOS are immutable images, and the pinned nightly plus rust-gpu cannot be installed there, nor can Homebrew build it (its Rust is stable, and `rustc_codegen_spirv` accepts only the pinned nightly). So every non-Nix install path ships the prebuilt library.

**The build** (`.github/workflows/release.yml`, on a pushed `v*` tag) runs in the flake's dev shell like the CI. The tag must equal the `Cargo.toml` version. It never builds `--features lsfg`: that build embeds shaders derived from `Lossless.dll`, which must not be redistributed, and `check-blobs` runs first for the same reason. Two steps make the library portable:

- `patchelf --remove-rpath`: a dev-shell build carries a RUNPATH into `/nix/store` (and the build directory), which other machines lack and which leaks build paths. The library only needs `libc`, `libgcc_s` and `ld-linux`.
- a glibc ceiling: the job fails when `objdump -T` shows a `GLIBC_` symbol version above 2.34, so a dependency bump cannot silently drop older distros.

**The tarball** `vkframegen-x86_64-linux.tar.gz` (plus `.sha256`) holds one directory, `vkframegen/`, with the library, the manifest, `bin/vkframegen`, `install.sh` and the licence files. Its name has no version so `releases/latest/download/` stays a stable URL. `install.sh` uses a `libvkframegen.so` next to itself when there is one, else the build's `<target dir>/release/`; a clone never has one at its root, so the same script serves both.

**Homebrew**: the repository is its own tap (`Formula/vkframegen.rb`). The formula installs the library and manifest into the keg's `share/vulkan/explicit_layer.d` and the launcher into `bin/`; brew's `bin` symlink resolves (`readlink -f`) into the keg, where the launcher's `../share` lookup finds the layer. After publishing, the `homebrew` job checks out `main` and rewrites the formula's `url`, `version` and `sha256` lines with `sed` (their one-line shape must stay). Before pushing, it verifies the release on the plain runner, whose Homebrew shares Bazzite's prefix: the downloaded tarball against its `.sha256`, a `ctypes` load of the library without `/nix/store`, and `brew install` plus `brew test` of the rewritten formula through a local tap (brew refuses a formula given as a file path), then prints `readelf -d` of the installed library to show whether brew added an RPATH (it does not). The push comes last because `brew upgrade` runs unattended on Bazzite, on gaming machines without a keyboard: a broken formula must never reach it.

**Tested on Bazzite**: the brew install works with a Proton game in gaming mode, so the layer reaches Steam's container runtime (pressure-vessel) from the brew prefix, and the bare `vkframegen %command%` launch option works there because brew's `bin` is on gaming mode's `PATH`. Not tested: the tarball install's `~/.local/bin` on that `PATH` (the docs give its full path), and whether Bazzite's updater picks up a new release unattended.
