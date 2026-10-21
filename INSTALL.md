# Installing vkframegen

vkframegen is an explicit Vulkan instance layer, `VK_LAYER_vkframegen_x2`. You
install it once. Each application that should get x2 frame generation asks for
the layer by name; other applications never load it.

## Requirements

- Linux with a Vulkan loader and driver (Mesa or a vendor driver).
- The build tools and the pinned nightly Rust toolchain. `nix develop` in the
  repository provides all of them, including the Vulkan headers, `vulkaninfo`
  and a C++ compiler.
- Only for regenerating the reference shaders (`cargo xtask extract`): Lossless
  Scaling's `Lossless.dll`. Installing does not need it.

## 1. Get the source

Clone the repository to any directory and enter it:

```sh
git clone <repository-url> vkframegen
cd vkframegen
nix develop
```

## 2. Build

From the repository root, inside `nix develop`:

```sh
cargo build --release
```

This produces `target/release/libvkframegen_x2.so`. If `CARGO_TARGET_DIR` is
set, the library is written there instead, and `install.sh` looks for it there.

## 3. Install

```sh
/path/to/vkframegen/install.sh
```

You can run it from any directory. It copies the library and the manifest into
`$XDG_DATA_HOME/vulkan/explicit_layer.d/` (`~/.local/share/vulkan/explicit_layer.d/`
when `XDG_DATA_HOME` is unset) and writes the manifest's
`library_path` as the absolute path of the copy, so the loader finds it no
matter where the repository is.

The install is a copy, not a link. Run `install.sh` again after every rebuild.

## 4. Check the install

Ask the loader for the layer and read the layer's own startup line:

```sh
VK_INSTANCE_LAYERS=VK_LAYER_vkframegen_x2 VKFRAMEGEN_LOG_LEVEL=info \
  vulkaninfo --summary 2>&1 | grep "config:"
```

The expected line ends with `config: active (flow_scale=1.0, hdr=false)`. With
`VKFRAMEGEN_DISABLE=1` added to the command, it ends with `config: inert`.
Without `VK_INSTANCE_LAYERS`, the layer is not loaded and prints nothing.

## 5. Use it

Start an application with the layer requested:

```sh
VK_INSTANCE_LAYERS=VK_LAYER_vkframegen_x2 ./your-application
```

For Steam, the launch option is
`VK_INSTANCE_LAYERS=VK_LAYER_vkframegen_x2 %command%`. This form is not tested
here.

Environment variables control the layer. The full list is in the env var table
in `AGENTS.md`. The most useful ones:

- `VKFRAMEGEN_DISABLE=1` keeps the layer loaded but passes every call through.
- `VKFRAMEGEN_LOG_LEVEL=debug` (or `trace`) logs what the layer decides.
- `VKFRAMEGEN_LOG=/path/to/file` also writes the log to that file (stderr still gets every line).

## Troubleshooting

- **`install.sh` says there is no library.** Run `cargo build --release` from
  the repository root first.
- **No `config:` line.** Either the layer was not requested, or the loader could
  not load it. Run the check from step 4 with `VK_LOADER_DEBUG=layer` added and
  `grep "config:"` replaced by `grep "config:\|vkframegen_x2"`. A `was not found`
  message means the loader does not see the manifest: check that `install.sh`
  ran for the same `$XDG_DATA_HOME` (or `~/.local/share`). A `cannot open shared
  object file` message means the manifest's `library_path` names a missing file:
  run `install.sh` again.
- **After updating the repository.** Run `git pull`, then `cargo build --release`,
  then `install.sh`.

## Uninstall

```sh
rm "${XDG_DATA_HOME:-$HOME/.local/share}/vulkan/explicit_layer.d/libvkframegen_x2.so" \
   "${XDG_DATA_HOME:-$HOME/.local/share}/vulkan/explicit_layer.d/VkLayer_vkframegen_x2.json"
```
