#!/usr/bin/env bash
set -euo pipefail
# Installs the built layer into the user's explicit layer directory. Runs from
# any directory: the repository is found from this script's own location, and
# the built library from there (or from CARGO_TARGET_DIR when it is set).
# The layer is explicit: the loader loads it only when an app or
# VK_INSTANCE_LAYERS asks for it.

root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
target="${CARGO_TARGET_DIR:-$root/target}"
lib="$target/release/libvkframegen_x2.so"
dest="$HOME/.local/share/vulkan/explicit_layer.d"

if [[ ! -f "$lib" ]]; then
  echo "no $lib: run 'cargo build --release' in $root first" >&2
  exit 1
fi

mkdir -p "$dest"
cp "$lib" "$dest/"
# the manifest names the library by absolute path, since it is not system-installed
sed "s|@LIBRARY_PATH@|$dest/libvkframegen_x2.so|" "$root/VkLayer_vkframegen_x2.json" \
  > "$dest/VkLayer_vkframegen_x2.json"
echo "installed to $dest (request with VK_INSTANCE_LAYERS=VK_LAYER_vkframegen_x2)"
