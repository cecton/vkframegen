{
  description = "vkframegen — Rust Vulkan implicit x2 frame-generation layer";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    rust-overlay = {
      url = "github:oxalica/rust-overlay";
      inputs.nixpkgs.follows = "nixpkgs";
    };
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs = { self, nixpkgs, rust-overlay, flake-utils, ... }:
    flake-utils.lib.eachDefaultSystem (system:
      let
        pkgs = import nixpkgs { inherit system; overlays = [ (import rust-overlay) ]; };

        # nightly, pinned by flake.lock (bump with `nix flake update rust-overlay`);
        # native Linux cdylib only, so no cross targets
        rustToolchain = pkgs.rust-bin.nightly.latest.default.override {
          extensions = [ "rust-src" "clippy" "rustfmt" "rust-analyzer" ];
        };

        # ash::Entry::load dlopens libvulkan out of here; the loader also
        # discovers the system's ICDs (e.g. /usr/share/vulkan/icd.d) on its own
        runtimeDeps = with pkgs; [ vulkan-loader mesa ];
      in
      {
        devShells.default = pkgs.mkShell {
          buildInputs = [ rustToolchain ] ++ runtimeDeps ++ (with pkgs; [ vulkan-tools ]);

          shellHook = ''
            export LD_LIBRARY_PATH=${pkgs.lib.makeLibraryPath runtimeDeps}:$LD_LIBRARY_PATH
          '';
        };

        # offline, sandboxed build straight from Cargo.lock — same cdylib
        # `cargo build --release` puts in target/release/libvkframegen_x2.so
        packages.layer-lib = (pkgs.makeRustPlatform {
          cargo = rustToolchain;
          rustc = rustToolchain;
        }).buildRustPackage {
          pname = "vkframegen-x2";
          version = "0.1.0";
          src = self;
          cargoLock.lockFile = ./Cargo.lock;

          # library only: benches are not built here — the present bench
          # rebuilds the cdylib from inside the bench process, which nothing
          # in the build graph needs; unit tests + tests/engine_guard are
          # CPU-only and still run in the check phase
          cargoBuildFlags = [ "--lib" ];
          doCheck = true;

          postInstall = ''
            # manifest copy whose library_path points at the store output:
            # XDG_DATA_DIRS=$out/share:$XDG_DATA_DIRS tests the layer without
            # touching ~/.local/share/vulkan/implicit_layer.d
            mkdir -p $out/share/vulkan/implicit_layer.d
            sed "s|/home/cecile/repos/vkframegen/target/release|$out/lib|" \
              VkLayer_vkframegen_x2.json \
              > $out/share/vulkan/implicit_layer.d/VkLayer_vkframegen_x2.json
          '';
        };
        packages.default = self.packages.${system}.layer-lib;
      });
}
