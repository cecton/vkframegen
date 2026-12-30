#!/usr/bin/env bash
# install.sh: install the vkframegen layer and its launcher for the current user.
#
#   ./install.sh               install (or update) after `cargo build --release`,
#                              or from an extracted release tarball
#   ./install.sh --uninstall   remove what this script installed
#
# It installs, without root:
#
#   $XDG_DATA_HOME/vulkan/explicit_layer.d/libvkframegen.so      the layer
#   $XDG_DATA_HOME/vulkan/explicit_layer.d/VkLayer_vkframegen.json  its manifest
#   $XDG_BIN_HOME/vkframegen                                      the launcher
#
# XDG_DATA_HOME defaults to ~/.local/share and XDG_BIN_HOME to ~/.local/bin.
# The files are copies, so run the script again after every rebuild.
#
# It can be run from any directory: the repository is found from the script's
# own location, and the library next to the script (a release tarball) or else
# under the repository's target directory (a build).
set -euo pipefail

usage() {
  sed -n '2,19s/^# \{0,1\}//p' "${BASH_SOURCE[0]}"
}

root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Where cargo put the library. A relative CARGO_TARGET_DIR is resolved against
# the directory cargo ran in, which INSTALL.md says is the repository root, not
# wherever this script is run from.
target="${CARGO_TARGET_DIR:-$root/target}"
if [[ "$target" != /* ]]; then
  target="$root/$target"
fi
# A release tarball ships the library next to this script; a clone never has
# one there, since cargo writes only under the target directory.
if [[ -f "$root/libvkframegen.so" ]]; then
  lib="$root/libvkframegen.so"
else
  lib="$target/release/libvkframegen.so"
fi

# `${VAR:-default}` also covers a variable that is set but empty, which the XDG
# spec says to treat as unset.
layer_dir="${XDG_DATA_HOME:-$HOME/.local/share}/vulkan/explicit_layer.d"
bin_dir="${XDG_BIN_HOME:-$HOME/.local/bin}"

install_files() {
  if [[ ! -f "$lib" ]]; then
    echo "error: $lib does not exist." >&2
    echo "From a release tarball, run the install.sh it contains: the library sits next to it." >&2
    echo "From a clone, generate the shaders and build first, in $root (INSTALL.md, steps 2 and 3):" >&2
    echo "  cargo xtask shaders && cargo build --release" >&2
    exit 1
  fi

  # The manifest names the library "./libvkframegen.so", which the loader
  # resolves against the manifest's own directory: the two must stay together.
  mkdir -p "$layer_dir" "$bin_dir"
  cp "$lib" "$root/VkLayer_vkframegen.json" "$layer_dir/"
  cp "$root/bin/vkframegen" "$bin_dir/vkframegen"
  chmod +x "$bin_dir/vkframegen"

  echo "installed the layer in $layer_dir"
  echo "installed the launcher as $bin_dir/vkframegen"

  # Steam and desktop launchers do not always inherit the PATH of a login
  # shell, so say what to write when the launcher cannot be found by name.
  case ":$PATH:" in
    *":$bin_dir:"*) ;;
    *) echo "note: $bin_dir is not on PATH; use $bin_dir/vkframegen in launch options" ;;
  esac

  warn_other_copies

  echo
  echo "Run a program with frame generation:  vkframegen program [args...]"
  echo "In Steam, as the launch option:       $bin_dir/vkframegen %command%"
  echo "Options (multiplier, flow scale, ...): vkframegen --help"
}

# The loader searches XDG_DATA_HOME first and then each XDG_DATA_DIRS entry,
# and the first manifest of a layer name wins. A copy elsewhere (a Nix profile,
# a system package) is therefore shadowed by this install, which is easy to
# miss when switching between the two.
warn_other_copies() {
  local dir manifest
  local IFS=:
  for dir in ${XDG_DATA_DIRS:-/usr/local/share:/usr/share}; do
    # an XDG_DATA_DIRS entry that is XDG_DATA_HOME itself holds this install
    manifest="$dir/vulkan/explicit_layer.d/VkLayer_vkframegen.json"
    if [[ -f "$manifest" && ! "$manifest" -ef "$layer_dir/VkLayer_vkframegen.json" ]]; then
      echo "note: $dir also has the layer; this install takes precedence over it."
      echo "      Remove one of the two (./install.sh --uninstall removes this one)."
    fi
  done
}

uninstall_files() {
  rm -fv "$layer_dir/libvkframegen.so" "$layer_dir/VkLayer_vkframegen.json" "$bin_dir/vkframegen"
}

case "${1:-}" in
  "") install_files ;;
  --uninstall) uninstall_files ;;
  -h | --help) usage ;;
  *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
esac
