//! `cargo xtask extract`: rebuild the reference shader blobs in
//! `tests/fixtures/shaders` from the `RCDATA` resources of the Windows DLL
//! that ships them (Lossless Scaling's `Lossless.dll`).
//!
//! Each resource is DXBC bytecode. It is translated to SPIR-V by DXVK's DXBC
//! translator, vendored under `xtask/vendor/dxbc` and built with the system C++
//! compiler into `target/xtask/`. The translator also renumbers the binding
//! indices, which is why the blobs are the translator's output rather than the
//! raw resources. Only the performance-mode resources are extracted: the
//! `p_` entries of the reference layer's name table.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::{env, time::SystemTime};

mod pe;

/// The DLL the shaders are read from, relative to a Steam library root.
const DLL_RELATIVE: &str = "steamapps/common/Lossless Scaling/Lossless.dll";
/// Where Steam libraries usually live under `$HOME`, as the reference layer searches.
const HOME_LIBRARIES: &[&str] = &[
    ".local/share/Steam",
    ".steam/steam",
    ".steam/debian-installation",
    ".var/app/com.valvesoftware.Steam/.local/share/Steam",
    "snap/steam/common/.local/share/Steam",
];
/// Where the DXBC translator sources live, relative to the workspace root.
const VENDOR: &str = "xtask/vendor/dxbc";
/// Scratch space for the translator binary and the intermediate blobs.
const SCRATCH: &str = "target/xtask";

/// The shaders the engine ships, as `(fixture name, resource id)`: the
/// performance-mode entries of the reference layer's name table.
const SHADERS: &[(&str, u32)] = &[
    ("mipmaps", 255),
    ("generate", 256),
    ("alpha0", 290),
    ("alpha1", 291),
    ("alpha2", 292),
    ("alpha3", 293),
    ("beta0", 298),
    ("beta1", 299),
    ("beta2", 300),
    ("beta3", 301),
    ("beta4", 302),
    ("gamma0", 280),
    ("gamma1", 282),
    ("gamma2", 283),
    ("gamma3", 284),
    ("gamma4", 285),
    ("delta0", 280),
    ("delta1", 286),
    ("delta2", 287),
    ("delta3", 288),
    ("delta4", 289),
    ("delta5", 281),
    ("delta6", 294),
    ("delta7", 295),
    ("delta8", 296),
    ("delta9", 297),
];

/// Extract every shader from the DLL into `fixtures`. With `check`, compare
/// instead and fail when a fixture differs or is missing, so the extracted
/// blobs cannot drift from the DLL unnoticed and a fresh clone does not look
/// up to date.
pub fn extract(
    root: &Path,
    fixtures: &Path,
    dll: Option<PathBuf>,
    check: bool,
) -> Result<(), String> {
    let dll = match dll {
        Some(path) => path,
        None => find_dll().ok_or_else(|| {
            format!("cannot find {DLL_RELATIVE} under the Steam libraries; pass --dll PATH")
        })?,
    };
    let image = fs::read(&dll).map_err(|e| format!("read {}: {e}", dll.display()))?;
    let resources = pe::rcdata(&image).map_err(|e| format!("{}: {e}", dll.display()))?;

    // resolve every resource before translating or writing anything, so a
    // missing one leaves the fixtures as they were
    let blobs = SHADERS
        .iter()
        .map(|&(name, id)| {
            resources
                .get(&id)
                .map(|blob| (name, *blob))
                .ok_or_else(|| format!("{name}: resource {id} not found in {}", dll.display()))
        })
        .collect::<Result<Vec<_>, _>>()?;

    let translator = build_translator(root)?;
    let scratch = root.join(SCRATCH).join("extract");
    fs::create_dir_all(&scratch).map_err(|e| format!("create {}: {e}", scratch.display()))?;

    // translate every blob before writing any fixture, so a failing translation
    // leaves the fixtures as they were
    let mut translated = Vec::with_capacity(blobs.len());
    for (name, blob) in blobs {
        let dxbc = scratch.join(format!("{name}.dxbc"));
        let spv = scratch.join(format!("{name}.spv"));
        fs::write(&dxbc, blob).map_err(|e| format!("write {}: {e}", dxbc.display()))?;
        translate(&translator, &dxbc, &spv)?;
        let fresh = fs::read(&spv).map_err(|e| format!("read {}: {e}", spv.display()))?;
        translated.push((name, fresh));
    }

    // the fixtures directory is not in the repository (it is gitignored), so a
    // fresh clone has to create it; `--check` only reads, so it creates
    // nothing: an empty directory left behind by a check would look like an
    // extraction that happened but wrote no blob
    if !check {
        fs::create_dir_all(fixtures).map_err(|e| format!("create {}: {e}", fixtures.display()))?;
    }

    let mut mismatched = Vec::new();
    let mut missing = Vec::new();
    for (name, fresh) in &translated {
        let fixture = fixtures.join(format!("{name}.spv"));
        if check {
            match fs::read(&fixture) {
                Ok(old) if old == *fresh => {}
                Ok(_) => mismatched.push(*name),
                // the fixtures are gitignored: a fresh clone has none, which
                // is not the same as a fixture that drifted from the DLL
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => missing.push(*name),
                Err(e) => return Err(format!("read {}: {e}", fixture.display())),
            }
        } else {
            fs::write(&fixture, fresh).map_err(|e| format!("write {}: {e}", fixture.display()))?;
            println!("{}", fixture.display());
        }
    }

    if check {
        if mismatched.is_empty() && missing.is_empty() {
            println!(
                "{}: up to date ({} shaders)",
                fixtures.display(),
                SHADERS.len()
            );
            Ok(())
        } else if mismatched.is_empty() {
            Err(format!(
                "{}: {} fixtures are missing ({}): run `cargo xtask extract` to produce them",
                fixtures.display(),
                missing.len(),
                missing.join(", ")
            ))
        } else {
            Err(format!(
                "fixtures differ from {}: {}\nrun `cargo xtask extract` to regenerate them",
                dll.display(),
                mismatched.join(", ")
            ))
        }
    } else {
        Ok(())
    }
}

/// The first Lossless.dll found under a Steam library, honouring
/// `XDG_DATA_HOME` the same way the reference layer does. Only absolute
/// `HOME` and `XDG_DATA_HOME` count: a relative one would resolve against the
/// working directory, which is not a search location.
fn find_dll() -> Option<PathBuf> {
    let absolute = |var: &str| {
        env::var_os(var)
            .map(PathBuf::from)
            .filter(|p| p.is_absolute())
    };
    let mut candidates: Vec<PathBuf> = match absolute("HOME") {
        Some(home) => HOME_LIBRARIES
            .iter()
            .map(|lib| home.join(lib).join(DLL_RELATIVE))
            .collect(),
        None => Vec::new(),
    };
    if let Some(data) = absolute("XDG_DATA_HOME") {
        candidates.push(data.join("Steam").join(DLL_RELATIVE));
    }
    candidates.into_iter().find(|p| p.is_file())
}

/// Compile the vendored translator into `target/xtask/dxbc-translate`, unless
/// that binary is newer than every vendored source.
fn build_translator(root: &Path) -> Result<PathBuf, String> {
    let vendor = root.join(VENDOR);
    let binary = root.join(SCRATCH).join("dxbc-translate");
    let mut sources = Vec::new();
    collect(&vendor, &mut sources)?;
    let newest = sources
        .iter()
        .filter_map(|p| fs::metadata(p).and_then(|m| m.modified()).ok())
        .max()
        .unwrap_or(SystemTime::UNIX_EPOCH);
    let built = fs::metadata(&binary).and_then(|m| m.modified()).ok();
    if built.is_some_and(|t| t >= newest) {
        return Ok(binary);
    }

    fs::create_dir_all(binary.parent().expect("binary has a parent"))
        .map_err(|e| format!("create {}: {e}", binary.display()))?;
    let cxx = env::var("CXX").unwrap_or_else(|_| "c++".into());
    // run inside the vendor tree so the include paths and sources are relative to it
    let mut cmd = Command::new(&cxx);
    cmd.current_dir(&vendor)
        .args(["-std=c++17", "-O1", "-fPIC"])
        // vendored code: its warnings are not ours to fix
        .arg("-w")
        .args(["-I", "include", "-I", "include/dxbc", "-I", "include/spirv"])
        .args(["-I", "include/util", "-I", "include/dxvk"]);
    let mut cpp: Vec<PathBuf> = sources
        .into_iter()
        .filter(|p| p.extension().is_some_and(|e| e == "cpp"))
        .collect();
    cpp.sort();
    for source in &cpp {
        cmd.arg(source.strip_prefix(&vendor).unwrap_or(source));
    }
    cmd.arg("-o").arg(&binary);

    let out = cmd
        .output()
        .map_err(|e| format!("run {cxx} to build the DXBC translator: {e} (set CXX)"))?;
    if !out.status.success() {
        return Err(format!(
            "building the DXBC translator failed (is vulkan/vulkan.h on the include path?):\n{}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    Ok(binary)
}

/// Every file under `dir`, recursively.
fn collect(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    for entry in fs::read_dir(dir).map_err(|e| format!("read {}: {e}", dir.display()))? {
        let path = entry
            .map_err(|e| format!("read {}: {e}", dir.display()))?
            .path();
        if path.is_dir() {
            collect(&path, out)?;
        } else {
            out.push(path);
        }
    }
    Ok(())
}

fn translate(translator: &Path, dxbc: &Path, spv: &Path) -> Result<(), String> {
    let out = Command::new(translator)
        .arg(dxbc)
        .arg(spv)
        .output()
        .map_err(|e| format!("run {}: {e}", translator.display()))?;
    if out.status.success() {
        Ok(())
    } else {
        Err(format!(
            "{}: {}",
            dxbc.display(),
            String::from_utf8_lossy(&out.stderr).trim()
        ))
    }
}
