{
  description = "vkframegen — Rust Vulkan explicit x2 frame-generation layer";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    rust-overlay = {
      url = "github:oxalica/rust-overlay";
      inputs.nixpkgs.follows = "nixpkgs";
    };
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs = { nixpkgs, rust-overlay, flake-utils, ... }:
    flake-utils.lib.eachDefaultSystem (system:
      let
        pkgs = import nixpkgs { inherit system; overlays = [ (import rust-overlay) ]; };

        # one nightly for the whole project, pinned to the exact date that
        # rust-gpu requires: the date must match the nightly pinned by the
        # `spirv-builder` version in xtask/Cargo.toml (currently 0.11.0, see
        # REQUIRED_RUST_TOOLCHAIN in its rustc_codegen_spirv build.rs); bump
        # both together. rustc-dev + llvm-tools are what rustc_codegen_spirv
        # links against. Native Linux cdylib only, so no cross targets.
        rustToolchain = pkgs.rust-bin.nightly."2026-08-15".default.override {
          extensions = [ "rust-src" "rustc-dev" "llvm-tools" "clippy" "rustfmt" "rust-analyzer" ];
        };

        # ash::Entry::load dlopens libvulkan out of here; the loader also
        # discovers the system's ICDs (e.g. /usr/share/vulkan/icd.d) on its own
        runtimeDeps = with pkgs; [ vulkan-loader mesa ];
      in
      {
        devShells.default = pkgs.mkShell {
          buildInputs = [ rustToolchain ] ++ runtimeDeps ++ (with pkgs; [ vulkan-tools vulkan-headers spirv-tools ]);

          shellHook = ''
            export LD_LIBRARY_PATH=${pkgs.lib.makeLibraryPath runtimeDeps}:$LD_LIBRARY_PATH
            # `cargo xtask extract` compiles DXVK's DXBC translator, which includes vulkan/vulkan.h
            export CPATH=${pkgs.vulkan-headers}/include''${CPATH:+:$CPATH}
          '';
        };
      });
}
