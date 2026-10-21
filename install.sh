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
# where the loader looks: $XDG_DATA_HOME, or ~/.local/share when it is unset or empty
dest="${XDG_DATA_HOME:-$HOME/.local/share}/vulkan/explicit_layer.d"

if [[ ! -f "$lib" ]]; then
  echo "no $lib: generate the shaders and run 'cargo build --release' in $root first (see INSTALL.md, steps 2 and 3)" >&2
  exit 1
fi

mkdir -p "$dest"
cp "$lib" "$dest/"
# the manifest names the library by absolute path, since it is not system-installed.
# Substituted in bash rather than sed. The path is escaped for a JSON string
# (backslash, then quote); control characters such as a tab or newline are not
# escaped, so a home directory holding one would still yield invalid JSON. The
# replacement is quoted (a bare & would expand to the placeholder under bash 5.2).
bs='\'
dq='"'
json_dest=${dest//"$bs"/"$bs$bs"}
json_dest=${json_dest//"$dq"/"$bs$dq"}
manifest="$(<"$root/VkLayer_vkframegen_x2.json")"
printf '%s\n' "${manifest//@LIBRARY_PATH@/"$json_dest/libvkframegen_x2.so"}" \
  > "$dest/VkLayer_vkframegen_x2.json"
echo "installed to $dest (request with VK_INSTANCE_LAYERS=VK_LAYER_vkframegen_x2)"
