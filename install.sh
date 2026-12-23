#!/usr/bin/env bash
set -euo pipefail
# Installs the built layer into the user's explicit layer directory. Runs from
# any directory: the repository is found from this script's own location, and
# the built library from there (or from CARGO_TARGET_DIR when it is set).
# The layer is explicit: the loader loads it only when an app or
# VK_INSTANCE_LAYERS asks for it.

root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
target="${CARGO_TARGET_DIR:-$root/target}"
# cargo resolves a relative CARGO_TARGET_DIR against the directory it runs in,
# which is the repository root in INSTALL.md, not wherever this script runs
if [[ "$target" != /* ]]; then
  target="$root/$target"
fi
lib="$target/release/libvkframegen.so"
# where the loader looks: $XDG_DATA_HOME, or ~/.local/share when it is unset or empty
dest="${XDG_DATA_HOME:-$HOME/.local/share}/vulkan/explicit_layer.d"

if [[ ! -f "$lib" ]]; then
  echo "no $lib: generate the shaders and run 'cargo build --release' in $root first (see INSTALL.md, steps 2 and 3)" >&2
  exit 1
fi

mkdir -p "$dest"
# library_path in the manifest is "./libvkframegen.so": the loader resolves it
# against the manifest's own directory, so the two files must stay together.
cp "$lib" "$root/VkLayer_vkframegen.json" "$dest/"
echo "installed to $dest (request with VK_INSTANCE_LAYERS=VK_LAYER_vkframegen)"
