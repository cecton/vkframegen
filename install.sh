#!/usr/bin/env bash
set -euo pipefail
# the layer is explicit: the loader loads it only when an app or
# VK_INSTANCE_LAYERS asks for it. Drop the copies an earlier install put in
# implicit_layer.d, which would otherwise load it into every application.
rm -f ~/.local/share/vulkan/implicit_layer.d/VkLayer_vkframegen_x2.json \
  ~/.local/share/vulkan/implicit_layer.d/libvkframegen_x2.so
mkdir -p ~/.local/share/vulkan/explicit_layer.d
cp target/release/libvkframegen_x2.so ~/.local/share/vulkan/explicit_layer.d/
cp VkLayer_vkframegen_x2.json ~/.local/share/vulkan/explicit_layer.d/
sed -i 's|/home/cecile/repos/vkframegen/target/release|'"$HOME"'/.local/share/vulkan/explicit_layer.d|' \
  ~/.local/share/vulkan/explicit_layer.d/VkLayer_vkframegen_x2.json
echo "installed to ~/.local/share/vulkan/explicit_layer.d (request with VK_INSTANCE_LAYERS=VK_LAYER_vkframegen_x2)"
