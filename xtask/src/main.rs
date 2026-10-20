//! Project automation, run as `cargo xtask <task>` (see `.cargo/config.toml`).

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::{env, fs};

use spirv_builder::{Capability, SpirvBuilder};

mod transpile;

const USAGE: &str = "usage: cargo xtask <task>

tasks:
  shaders            build the rust-gpu shader crate shaders/fgi into src/shaders/<entry>.spv
  shaders --check    rebuild and fail if the committed modules are out of date
  transpile          regenerate shaders/fgi/src/<name>.rs from tests/fixtures/shaders";

/// Where the built modules are committed and loaded from, relative to the
/// workspace root.
const SHIPPED: &str = "src/shaders";
/// The reference blobs the rust-gpu port is compared against, kept unchanged.
const FIXTURES: &str = "tests/fixtures/shaders";

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let result = match args.first().map(String::as_str) {
        Some("shaders") => match args.get(1).map(String::as_str) {
            None => shaders(&root()),
            Some("--check") => shaders_check(&root()),
            Some(other) => Err(format!("unknown `shaders` argument {other:?}\n{USAGE}")),
        },
        Some("transpile") => {
            let root = root();
            transpile::transpile(
                &root,
                &root.join(FIXTURES),
                &root.join("shaders/fgi/src"),
            )
        }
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

/// Compile every entry point of `shaders/fgi` into its own module.
fn build(root: &Path) -> Result<Vec<(String, PathBuf)>, String> {
    let result = SpirvBuilder::new(root.join("shaders/fgi"), "spirv-unknown-vulkan1.3")
        .multimodule(true)
        .capability(Capability::ImageQuery)
        .capability(Capability::StorageImageWriteWithoutFormat)
        .build()
        .map_err(|e| format!("shader build failed: {e}"))?;
    let mut modules: Vec<(String, PathBuf)> = result
        .module
        .unwrap_multi()
        .iter()
        .map(|(entry, path)| (entry.clone(), path.clone()))
        .collect();
    modules.sort();
    Ok(modules)
}

/// Compile every entry point of `shaders/fgi` and commit the modules into
/// `src/shaders`, which is what `shaders_blob` embeds.
fn shaders(root: &Path) -> Result<(), String> {
    let modules = build(root)?;
    let out = root.join(SHIPPED);
    fs::create_dir_all(&out).map_err(|e| format!("create {}: {e}", out.display()))?;
    for (entry, module) in modules {
        let dst = out.join(format!("{entry}.spv"));
        fs::copy(&module, &dst).map_err(|e| format!("copy {}: {e}", dst.display()))?;
        println!("{}", dst.display());
    }
    Ok(())
}

/// Rebuild and compare against the committed modules without touching them,
/// so a shader edit cannot land without its regenerated modules.
fn shaders_check(root: &Path) -> Result<(), String> {
    let modules = build(root)?;
    let out = root.join(SHIPPED);
    let mut stale = Vec::new();
    let mut built = Vec::new();
    for (entry, module) in modules {
        let dst = out.join(format!("{entry}.spv"));
        let fresh = fs::read(&module).map_err(|e| format!("read {}: {e}", module.display()))?;
        built.push(format!("{entry}.spv"));
        match fs::read(&dst) {
            Ok(old) if old == fresh => {}
            Ok(_) => stale.push(format!("{} is out of date", dst.display())),
            Err(_) => stale.push(format!("{} is missing", dst.display())),
        }
    }
    let committed = fs::read_dir(&out)
        .map_err(|e| format!("read {}: {e}", out.display()))?
        .filter_map(|e| e.ok().map(|e| e.file_name().to_string_lossy().into_owned()))
        .filter(|n| n.ends_with(".spv"))
        .collect::<Vec<_>>();
    for name in committed {
        if !built.contains(&name) {
            stale.push(format!("{SHIPPED}/{name} has no entry point in shaders/fgi"));
        }
    }
    if stale.is_empty() {
        println!("{SHIPPED}: up to date ({} modules)", built.len());
        Ok(())
    } else {
        stale.sort();
        Err(format!(
            "committed shaders are stale, run `cargo xtask shaders`:\n{}",
            stale.join("\n")
        ))
    }
}
