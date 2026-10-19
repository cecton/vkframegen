//! Project automation, run as `cargo xtask <task>` (see `.cargo/config.toml`).

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::{env, fs};

use spirv_builder::{Capability, SpirvBuilder};

const USAGE: &str = "usage: cargo xtask <task>

tasks:
  shaders    build the rust-gpu shader crate shaders/fgi into target/spirv-out/<entry>.spv";

fn main() -> ExitCode {
    let result = match env::args().nth(1).as_deref() {
        Some("shaders") => shaders(&root()),
        _ => {
            eprintln!("{USAGE}");
            return ExitCode::FAILURE;
        }
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("xtask: {e}");
            ExitCode::FAILURE
        }
    }
}

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("xtask lives one level below the workspace root")
        .to_path_buf()
}

/// Compile every entry point of `shaders/fgi` to its own SPIR-V module.
fn shaders(root: &Path) -> Result<(), String> {
    let result = SpirvBuilder::new(root.join("shaders/fgi"), "spirv-unknown-vulkan1.3")
        .multimodule(true)
        .capability(Capability::ImageQuery)
        .capability(Capability::StorageImageWriteWithoutFormat)
        .build()
        .map_err(|e| format!("shader build failed: {e}"))?;

    let out = root.join("target/spirv-out");
    fs::create_dir_all(&out).map_err(|e| format!("create {}: {e}", out.display()))?;
    for (entry, module) in result.module.unwrap_multi() {
        let dst = out.join(format!("{entry}.spv"));
        fs::copy(module, &dst).map_err(|e| format!("copy {}: {e}", dst.display()))?;
        println!("{}", dst.display());
    }
    Ok(())
}
