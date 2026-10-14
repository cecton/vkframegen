#!/usr/bin/env bash
set -euo pipefail
mkdir -p ~/.local/share/vulkan/implicit_layer.d
cp target/release/libvkframegen_x2.so ~/.local/share/vulkan/implicit_layer.d/
cp VkLayer_vkframegen_x2.json ~/.local/share/vulkan/implicit_layer.d/
sed -i 's|/home/cecile/repos/vkframegen/target/release|'"$HOME"'/.local/share/vulkan/implicit_layer.d|' \
  ~/.local/share/vulkan/implicit_layer.d/VkLayer_vkframegen_x2.json
echo "installed to ~/.local/share/vulkan/implicit_layer.d"
