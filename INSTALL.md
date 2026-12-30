# Installing vkframegen

vkframegen is an explicit Vulkan instance layer, `VK_LAYER_vkframegen`. You
install it once. Each application that should get frame generation (x2 by
default, x3 or x4 on request) asks for the layer by name; other applications never load it.

## Requirements

- Linux with a Vulkan loader and driver (Mesa or a vendor driver).
- To build it, the build tools and the pinned nightly Rust toolchain.
  `nix develop` in the repository provides all of them, including the Vulkan
  headers, `vulkaninfo` and a C++ compiler. A release needs none of them.
- Optionally, Lossless Scaling's `Lossless.dll` (from your own Steam install),
  for the `lsfg` model. The repository contains no shader derived from it:
  step 2 generates them from this file. Without it the layer builds with the
  project's own `tiny` model only, which is the default either way.

## From a release (Bazzite, SteamOS, any distro)

Each release on GitHub has a prebuilt x86_64 build,
`vkframegen-x86_64-linux.tar.gz`, that replaces steps 1 to 4. It has the
`tiny` model only: the `lsfg` model needs your own `Lossless.dll`, so for it
build from source instead. It needs glibc 2.34 or newer, which every current
distro has.

- **Homebrew** (Bazzite ships it). Updates come with `brew upgrade`, which
  Bazzite's system updater runs on its own, so a machine without a keyboard
  stays up to date:

  ```sh
  brew tap cecton/vkframegen https://github.com/cecton/vkframegen
  brew install cecton/vkframegen/vkframegen
  ```

  The Steam launch option is then `vkframegen %command%`: on Bazzite, brew's
  `bin` is on the `PATH` of Steam in gaming mode too. Elsewhere, if the bare
  name is not found, write the full path,
  `/home/linuxbrew/.linuxbrew/bin/vkframegen %command%` (`brew --prefix`
  shows your prefix).

- **Tarball**, without Homebrew:

  ```sh
  curl -fL https://github.com/cecton/vkframegen/releases/latest/download/vkframegen-x86_64-linux.tar.gz | tar xz
  ./vkframegen/install.sh
  ```

  `install.sh` installs into `~/.local` as in step 4. To update, run the same
  two commands again. The Steam launch option is
  `/home/<you>/.local/bin/vkframegen %command%`.

For the tarball, write the launcher's path in full in Steam: gaming mode may
not have `~/.local/bin` on its `PATH`. Then check the install as in step 5 and
use it as in step 6. Proton: the Homebrew install was tested on Bazzite with
one Proton game in gaming mode, where the layer reaches Steam's container
runtime (pressure-vessel).

## With Nix

The flake's package builds the layer, shaders included, and replaces steps 1
to 4. It has the `tiny` model only: the `lsfg` model needs your own
`Lossless.dll`, which the package cannot fetch, so for it follow the steps
below instead. The package puts the library and the manifest in
`share/vulkan/explicit_layer.d/`, where the Vulkan loader finds them through
`XDG_DATA_DIRS`, and the `vkframegen` launcher in `bin/`. Applications still
have to request the layer, as in step 6.

Remove an `install.sh` copy first. The loader searches
`$XDG_DATA_HOME/vulkan/explicit_layer.d/` (`~/.local/share/...`) before the
Nix profiles, and when two manifests name the same layer the first one found
wins, so with the manual `VK_INSTANCE_LAYERS` form an old copy there silently
shadows the package. The launcher always loads the layer of its own install
(step 6), but the `install.sh` launcher in `~/.local/bin` may come before or
after the Nix one on `PATH`, so with both installs which build runs depends on
`PATH`. The command is under Uninstall.

- **nix profile**:

  ```sh
  nix profile install git+<repository-url>
  ```

  or `nix profile install .` from a clone. Update with
  `nix profile upgrade vkframegen`.

- **NixOS**, in a flake-based configuration with this repository as the input
  `vkframegen`:

  ```nix
  environment.systemPackages = [ inputs.vkframegen.packages.${pkgs.system}.default ];
  ```

- **home-manager**, with the same input:

  ```nix
  home.packages = [ inputs.vkframegen.packages.${pkgs.system}.default ];
  ```

Open a new shell afterwards if your `XDG_DATA_DIRS` does not list the profile
yet, then check the install as in step 5. The package was tested installed with
`nix profile install .`; the NixOS, home-manager and Steam's container runtime
installs are not tested here.

## 1. Get the source

Clone the repository to any directory and enter it:

```sh
git clone <repository-url> vkframegen
cd vkframegen
nix develop
```

## 2. Generate the shaders

The repository holds no generated shaders. Inside `nix develop`, from the
repository root, without the DLL run:

```sh
cargo xtask shaders
```

It compiles the `tiny` shaders into `src/shaders/*.spv`; the first run builds
the rust-gpu backend and takes a couple of minutes.

With the DLL, for the `lsfg` model, run instead the three commands in this
order:

```sh
cargo xtask extract --dll "/path/to/Lossless Scaling/Lossless.dll"
cargo xtask transpile
cargo xtask shaders --lsfg
```

With a default Steam install on Linux the DLL is
`~/.local/share/Steam/steamapps/common/Lossless Scaling/Lossless.dll`. Without
`--dll`, `extract` searches the usual Steam libraries and fails if it finds
nothing.

- `extract` writes the 26 reference shaders to `tests/fixtures/shaders/`.
- `transpile` turns them into Rust sources in `shaders/fgi/src/`.
- `shaders --lsfg` compiles those, with the `tiny` shaders, into
  `src/shaders/*.spv`.

All of this output is gitignored. Run `cargo xtask extract --dll "..." --check`
at any time to compare the extracted shaders with the DLL. The repository was
verified against a DLL with SHA-256
`626b196d799606cd4250b7b29e04228692ab70cf56a5d1bbb56d748c8219f0eb`; another
version may produce different shaders.

## 3. Build

From the repository root, inside `nix develop`:

```sh
cargo build --release
```

or, with the LSFG shaders of step 2:

```sh
cargo build --release --features lsfg
```

Until step 2 has run, this fails at compile time with a `couldn't read` error for
a missing `src/shaders/<name>.spv`; so does `--features lsfg` when step 2 ran
without the DLL.
It produces `target/release/libvkframegen.so`. If `CARGO_TARGET_DIR` is
set, the library is written there instead, and `install.sh` looks for it there
(a relative value is taken from the repository root, where you build).

## 4. Install

```sh
/path/to/vkframegen/install.sh
```

You can run it from any directory, without root. It installs:

- the library and the manifest into `$XDG_DATA_HOME/vulkan/explicit_layer.d/`
  (`~/.local/share/vulkan/explicit_layer.d/` when `XDG_DATA_HOME` is unset).
  The manifest's `library_path` is relative (`./libvkframegen.so`), so the
  loader finds the library next to the manifest no matter where the repository
  is.
- the `vkframegen` launcher (step 6) into `$XDG_BIN_HOME`
  (`~/.local/bin` when `XDG_BIN_HOME` is unset). When that directory is not on
  your `PATH`, the script says so: use the launcher's full path then.

The install is a copy, not a link. Run `install.sh` again after every rebuild.
`install.sh --help` shows what it does.

## 5. Check the install

Ask the loader for the layer and read the layer's own startup line:

```sh
VK_INSTANCE_LAYERS=VK_LAYER_vkframegen VKFRAMEGEN_LOG_LEVEL=info \
  vulkaninfo --summary 2>&1 | grep "config:"
```

The expected line ends with
`config: active (flow_scale=1.0, hdr=false, model=Tiny, multiplier=2)`. With
`VKFRAMEGEN_DISABLE=1` added to the command, it ends with `config: inert`.
Without `VK_INSTANCE_LAYERS`, the layer is not loaded and prints nothing.

## 6. Use it

Start an application through the launcher:

```sh
vkframegen ./your-application
vkframegen -m 3 -f 0.5 ./your-application
```

The launcher loads the layer installed next to it (`../share/vulkan/explicit_layer.d`
from its own location, through `VK_ADD_LAYER_PATH`), so it works even when your
desktop session does not load the Nix profile and `XDG_DATA_DIRS` does not list
it. That copy also wins over any other copy of the layer, which the manual
`VK_INSTANCE_LAYERS` form below does not guarantee.

For Steam, the launch option is `vkframegen %command%` (options go before
`%command%`, e.g. `vkframegen -m 3 %command%`). Steam does not always see your
shell's `PATH`; if the game does not start and reports `vkframegen: not found`,
give the launcher's absolute path, `/home/<you>/.nix-profile/bin/vkframegen
%command%` with a nix profile install or `/home/<you>/.local/bin/vkframegen
%command%` with `install.sh`. Write it out in full rather than with `~`. On a
desktop that is not NixOS, a file in `~/.config/environment.d/` (for example
`20-nix-profile.conf`) holding `PATH="$HOME/.nix-profile/bin:${PATH}"` puts the
nix profile on the session's `PATH`, so `vkframegen` is found by name after you
log out and back in.

`vkframegen --help` lists its options. Each one but `--help` sets one of the
environment variables in the table in `AGENTS.md`, and options stop at the first argument that is not one, so
the program's own arguments are left alone. The launcher adds
`VK_LAYER_vkframegen` to `VK_INSTANCE_LAYERS` and runs the program; without it,
the manual form is:

```sh
VK_INSTANCE_LAYERS=VK_LAYER_vkframegen ./your-application
```

Environment variables control the layer. The full list is in the env var table
in `AGENTS.md`. The most useful ones:

- `VKFRAMEGEN_DISABLE=1` keeps the layer loaded but passes every call through.
- `VKFRAMEGEN_MODEL=lsfg` selects the LSFG shaders instead of the default
  `tiny` network (see `README.md`). The `config:` line then shows
  `model=Lsfg`. In a build without the `lsfg` feature it disables the layer,
  and the log says why.
- `VKFRAMEGEN_MULTIPLIER=3` (or `4`) shows two (or three) generated frames per
  real one instead of one. `1` generates none, but still keeps vsync on and
  limits the game to the refresh rate without queueing frames. See below.
- `VKFRAMEGEN_LOG_LEVEL=debug` (or `trace`) logs what the layer decides.
- `VKFRAMEGEN_LOG=/path/to/file` also writes the log to that file (stderr still gets every line).

## Choosing the multiplier

The layer forces vsync (FIFO), and each real frame is followed by
multiplier − 1 generated ones, so the game itself runs at refresh rate /
multiplier: at 144 Hz, 72 fps at x2, 48 at x3, 36 at x4, 144 at 1. Two things
to keep in mind:

- Latency grows with the multiplier. A generated frame needs the next real
  one, which is held back by one real frame; at 144 Hz that is about 14 ms at
  x2 and 28 ms at x4.
- Pick a multiplier for which the game always reaches refresh / multiplier.
  When it falls short, its real frames last one refresh more than planned and
  motion judders.

On a variable refresh rate (FreeSync) display the frames of one real frame
are not spaced evenly; this gets worse as the multiplier grows.

## Troubleshooting

- **`install.sh` says there is no library.** From a clone, run steps 2 and 3
  (generate the shaders, `cargo build --release`) first. From a release, run
  the `install.sh` of the extracted `vkframegen/` directory: the library is
  next to it.
- **`install.sh` notes that another directory also has the layer.** A second
  copy, from a Nix profile or a system package, is listed in `XDG_DATA_DIRS`.
  With the manual `VK_INSTANCE_LAYERS` form the `install.sh` copy takes
  precedence over it, and each launcher loads its own copy; remove one of the
  two so you know which build runs.
- **No `config:` line.** Either the layer was not requested, or the loader could
  not load it. Run the check from step 5 with `VK_LOADER_DEBUG=layer` added and
  `grep "config:"` replaced by `grep "config:\|vkframegen"`. A `was not found`
  message means the loader does not see the manifest: check that `install.sh`
  ran for the same `$XDG_DATA_HOME` (or `~/.local/share`). A `cannot open shared
  object file` message means the library is not next to the manifest, which
  names it relative to its own directory: run `install.sh` again.
- **After updating the repository.** Run `git pull`. If it changed `xtask/` or
  `shaders/fgi/`, repeat the commands of step 2 (`cargo xtask shaders` alone
  after a change under `shaders/fgi/`, or `cargo xtask shaders --lsfg` if you
  built with `lsfg`; `cargo build` does not regenerate them),
  then run `cargo build --release` and `install.sh`.

## Uninstall

A Nix install goes away with the profile or configuration it came from
(`nix profile remove vkframegen`, or by removing the package from the
configuration), and a Homebrew one with `brew uninstall vkframegen`. An
`install.sh` copy, with the same `XDG_DATA_HOME` and
`XDG_BIN_HOME` as when it was installed:

```sh
/path/to/vkframegen/install.sh --uninstall
```

It removes the library, the manifest and the launcher.
