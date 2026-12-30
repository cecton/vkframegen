{
  description = "vkframegen — Rust Vulkan explicit frame-generation layer";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    rust-overlay = {
      url = "github:oxalica/rust-overlay";
      inputs.nixpkgs.follows = "nixpkgs";
    };
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs = { nixpkgs, rust-overlay, flake-utils, ... }:
    # the layer is a Linux cdylib, so no darwin outputs
    flake-utils.lib.eachSystem [ "x86_64-linux" "aarch64-linux" ] (system:
      let
        pkgs = import nixpkgs { inherit system; overlays = [ (import rust-overlay) ]; };

        # one nightly for the whole project, pinned to the exact date that
        # rust-gpu requires: the date must match the nightly pinned by the
        # `spirv-builder` version in xtask/Cargo.toml (currently 0.11.0, see
        # REQUIRED_RUST_TOOLCHAIN in its rustc_codegen_spirv build.rs); bump
        # both together. rustc-dev + llvm-tools are what rustc_codegen_spirv
        # links against. Native Linux cdylib only, so no cross targets.
        # Refresh nix/std-Cargo.lock on every bump too: copy the new
        # toolchain's lib/rustlib/src/rust/library/Cargo.lock over it
        # (`nix flake check` fails until they match).
        rustToolchain = pkgs.rust-bin.nightly."2026-08-15".default.override {
          extensions = [ "rust-src" "rustc-dev" "llvm-tools" "clippy" "rustfmt" "rust-analyzer" ];
        };

        # ash::Entry::load dlopens libvulkan out of here; the loader also
        # discovers the system's ICDs (e.g. /usr/share/vulkan/icd.d) on its own
        runtimeDeps = with pkgs; [ vulkan-loader mesa ];

        rustPlatform = pkgs.makeRustPlatform { cargo = rustToolchain; rustc = rustToolchain; };

        # `cargo xtask shaders` builds shaders/fgi with -Zbuild-std=core, so the
        # offline build needs the crates of three lockfiles: the workspace's,
        # the shader crate's and the std library's. The last is a committed
        # copy because reading it out of the toolchain at eval time would be
        # import-from-derivation.
        vendor = pkgs.symlinkJoin {
          name = "vkframegen-vendor";
          paths = map (lockFile: rustPlatform.importCargoLock { inherit lockFile; })
            [ ./Cargo.lock ./shaders/fgi/Cargo.lock ./nix/std-Cargo.lock ];
        };

        stdLockFile = "${rustToolchain}/lib/rustlib/src/rust/library/Cargo.lock";

        # tiny model only: the lsfg feature needs the user's Lossless.dll,
        # which must never reach the store or a binary cache
        vkframegen = pkgs.stdenv.mkDerivation {
          pname = "vkframegen";
          version = "0.1.1";
          src = pkgs.lib.cleanSource ./.;
          nativeBuildInputs = [ rustToolchain pkgs.removeReferencesTo ];

          buildPhase = ''
            runHook preBuild
            export CARGO_HOME=$TMPDIR/cargo-home
            mkdir -p $CARGO_HOME
            cat > $CARGO_HOME/config.toml <<EOF
            [source.crates-io]
            replace-with = "vendored"
            [source.vendored]
            directory = "${vendor}"
            [net]
            offline = true
            EOF
            cargo xtask shaders
            cargo build --release --offline --package vkframegen --lib
            runHook postBuild
          '';

          # the manifest names its library ./libvkframegen.so, so both go in the
          # directory the loader searches under every XDG_DATA_DIRS entry
          installPhase = ''
            runHook preInstall
            d=$out/share/vulkan/explicit_layer.d
            mkdir -p $d
            cp target/release/libvkframegen.so VkLayer_vkframegen.json $d/
            install -Dm755 bin/vkframegen $out/bin/vkframegen
            runHook postInstall
          '';

          # panic locations embed store paths of the toolchain's sources and the
          # vendored crates; as references they would keep ~3 GiB of build inputs
          # in the runtime closure
          postFixup = ''
            remove-references-to -t ${rustToolchain} -t ${vendor} \
              $out/share/vulkan/explicit_layer.d/libvkframegen.so
          '';
          disallowedReferences = [ rustToolchain vendor ];

          # the launcher must run in the system's /bin/sh: outside NixOS, a
          # store bash cannot load the overlay Steam puts in LD_PRELOAD (its
          # libGL.so.1 is not found), so it would die before the first line
          dontPatchShebangs = true;
          doInstallCheck = true;
          installCheckPhase = ''
            runHook preInstallCheck
            [ "$(head -n1 $out/bin/vkframegen)" = '#!/bin/sh' ]
            runHook postInstallCheck
          '';

          meta = {
            description = "Vulkan explicit layer for frame generation (VK_LAYER_vkframegen)";
            license = with pkgs.lib.licenses; [ mit asl20 ];
            platforms = pkgs.lib.platforms.linux;
          };
        };
      in
      {
        packages.default = vkframegen;

        checks.std-lockfile = pkgs.runCommand "vkframegen-std-lockfile" { } ''
          if ! diff -u ${./nix/std-Cargo.lock} ${stdLockFile}; then
            echo "nix/std-Cargo.lock differs from the pinned toolchain's; copy ${stdLockFile} over it" >&2
            exit 1
          fi
          touch $out
        '';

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
