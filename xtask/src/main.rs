//! Project automation, run as `cargo xtask <task>` (see `.cargo/config.toml`).

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::{env, fs};

use spirv_builder::{Capability, SpirvBuilder};

mod extract;
mod transpile;

const USAGE: &str = "usage: cargo xtask <task>

tasks:
  shaders [--lsfg]   build the rust-gpu shader crate shaders/fgi into src/shaders/<entry>.spv;
                     --lsfg adds the modules transpiled from Lossless.dll
  transpile          regenerate shaders/fgi/src/<name>.rs from tests/fixtures/shaders
  extract [--dll PATH] [--check]
                     regenerate tests/fixtures/shaders from Lossless.dll (found under the
                     Steam libraries unless --dll names it); --check fails if they differ
  check-blobs        fail if git tracks a file derived from Lossless.dll (blobs, transpiled
                     or compiled shaders)
  eval [--lsfg] [--root DIR] [--windows N] [--models lsfg,tiny] [--multipliers 2,3,4]
       [--flow-scales 1.0,0.5] [--frames N] [--out FILE] [--baseline FILE]
                     score the models on the held-out windows of train/dataset.py and time
                     them (`cargo xtask eval --help` has the details); --lsfg builds it with
                     the lsfg feature";

/// Where the built modules are written and loaded from, relative to the
/// workspace root.
const SHIPPED: &str = "src/shaders";
/// The reference blobs the rust-gpu port is compared against, extracted from
/// the DLL by `cargo xtask extract`.
const FIXTURES: &str = "tests/fixtures/shaders";

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let result = match args.first().map(String::as_str) {
        Some("shaders") => match args.get(1).map(String::as_str) {
            None => shaders(&root(), false),
            Some("--lsfg") if args.len() == 2 => shaders(&root(), true),
            Some(other) => Err(format!("unknown `shaders` argument {other:?}\n{USAGE}")),
        },
        Some("transpile") => {
            let root = root();
            transpile::transpile(&root, &root.join(FIXTURES), &root.join("shaders/fgi/src"))
        }
        Some("extract") => extract_args(&args[1..]),
        Some("check-blobs") => check_blobs(&root()),
        Some("eval") => eval(&args[1..]),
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

/// Fail when git tracks a file derived from the DLL. The generated files are
/// gitignored, but `git add -f` or a moved ignore rule would let one into
/// history, where only a rewrite removes it.
fn check_blobs(root: &Path) -> Result<(), String> {
    let out = std::process::Command::new("git")
        .args(["ls-files", "-z"])
        .current_dir(root)
        .output()
        .map_err(|e| format!("cannot run git: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "git ls-files failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    let list = String::from_utf8_lossy(&out.stdout);
    let found: Vec<&str> = list.split('\0').filter(|path| is_derived(path)).collect();
    if found.is_empty() {
        return Ok(());
    }
    Err(format!(
        "tracked files derived from Lossless.dll (they must stay gitignored):\n  {}",
        found.join("\n  ")
    ))
}

/// Whether `path` is one of the blobs, the modules compiled from the
/// transpiled sources, or the transpiled sources themselves.
fn is_derived(path: &str) -> bool {
    if path.ends_with(".spv")
        || path.starts_with("src/shaders/")
        || path.starts_with("tests/fixtures/")
    {
        return true;
    }
    let Some(name) = path
        .strip_prefix("shaders/fgi/src/")
        .and_then(|n| n.strip_suffix(".rs"))
    else {
        return false;
    };
    let stem = name.trim_end_matches(|c: char| c.is_ascii_digit());
    matches!(name, "generate" | "mipmaps") || matches!(stem, "alpha" | "beta" | "gamma" | "delta")
}

/// Parse the arguments of `extract` and run it.
fn extract_args(args: &[String]) -> Result<(), String> {
    let root = root();
    let mut dll = None;
    let mut check = false;
    let mut rest = args.iter();
    while let Some(arg) = rest.next() {
        match arg.as_str() {
            "--check" => check = true,
            "--dll" => {
                let path = rest
                    .next()
                    .ok_or_else(|| format!("--dll needs a path\n{USAGE}"))?;
                dll = Some(PathBuf::from(path));
            }
            other => return Err(format!("unknown `extract` argument {other:?}\n{USAGE}")),
        }
    }
    extract::extract(&root, &root.join(FIXTURES), dll, check)
}

/// Run `examples/eval.rs` (the engine on the held-out windows) with `args`.
/// It is an example of the layer's crate because it drives the engine's own
/// passes; this only builds it in release mode, with the `lsfg` feature when
/// `args` starts with `--lsfg`, and passes the other arguments on.
fn eval(args: &[String]) -> Result<(), String> {
    let cargo = env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    let (features, args): (&[&str], _) = match args.split_first() {
        Some((first, rest)) if first == "--lsfg" => (&["--features", "lsfg"], rest),
        _ => (&[], args),
    };
    // no `current_dir`: the arguments are paths relative to the caller's
    // directory, and cargo finds the workspace from any directory inside it
    let status = std::process::Command::new(cargo)
        .args([
            "run",
            "--release",
            "--package",
            "vkframegen",
            "--example",
            "eval",
        ])
        .args(features)
        .arg("--")
        .args(args)
        .status()
        .map_err(|e| format!("cargo run: {e}"))?;
    if status.success() {
        Ok(())
    } else {
        Err(format!("eval failed ({status})"))
    }
}

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("xtask lives one level below the workspace root")
        .to_path_buf()
}

/// Compile every entry point of `shaders/fgi` into its own module, the
/// transpiled LSFG ones only when `lsfg` is set.
fn build(root: &Path, lsfg: bool) -> Result<Vec<(String, PathBuf)>, String> {
    let result = SpirvBuilder::new(root.join("shaders/fgi"), "spirv-unknown-vulkan1.3")
        .multimodule(true)
        .shader_crate_features(lsfg.then(|| "lsfg".to_owned()))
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

/// Compile every entry point of `shaders/fgi` into `src/shaders` (gitignored),
/// which is what `shaders_blob` embeds.
fn shaders(root: &Path, lsfg: bool) -> Result<(), String> {
    let modules = build(root, lsfg)?;
    let out = root.join(SHIPPED);
    fs::create_dir_all(&out).map_err(|e| format!("create {}: {e}", out.display()))?;
    for (entry, module) in modules {
        let dst = out.join(format!("{entry}.spv"));
        fs::copy(&module, &dst).map_err(|e| format!("copy {}: {e}", dst.display()))?;
        println!("{}", dst.display());
    }
    Ok(())
}
