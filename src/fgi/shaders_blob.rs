/// Compute entry point of every shipped module: the rust-gpu build names it
/// after the shader (the reference blobs called theirs `main`). The engine
/// hands this to `Pipeline::new`, so the name has to follow whatever ships.
/// `entry_points_match_spirv` below keeps the table honest against the bytes.
pub fn entry(name: &str) -> Option<&'static std::ffi::CStr> {
    match name {
        #[cfg(feature = "lsfg")]
        "mipmaps" => Some(c"mipmaps"),
        #[cfg(feature = "lsfg")]
        "generate" => Some(c"generate"),
        _ if name.starts_with("tiny_") => tiny(name).map(|(entry, _)| entry),
        #[cfg(feature = "lsfg")]
        _ => {
            let (kind, idx) = indexed(name)?;
            entry_table(kind).get(idx).copied()
        }
        #[cfg(not(feature = "lsfg"))]
        _ => None,
    }
}

#[cfg(feature = "lsfg")]
const ALPHA_ENTRY: [&std::ffi::CStr; 4] = [c"alpha0", c"alpha1", c"alpha2", c"alpha3"];
#[cfg(feature = "lsfg")]
const BETA_ENTRY: [&std::ffi::CStr; 5] = [c"beta0", c"beta1", c"beta2", c"beta3", c"beta4"];
#[cfg(feature = "lsfg")]
const GAMMA_ENTRY: [&std::ffi::CStr; 5] = [c"gamma0", c"gamma1", c"gamma2", c"gamma3", c"gamma4"];
#[cfg(feature = "lsfg")]
const DELTA_ENTRY: [&std::ffi::CStr; 10] = [
    c"delta0", c"delta1", c"delta2", c"delta3", c"delta4", c"delta5", c"delta6", c"delta7",
    c"delta8", c"delta9",
];

#[cfg(feature = "lsfg")]
pub const MIPMAPS: &[u8] = include_bytes!("../shaders/mipmaps.spv");
#[cfg(feature = "lsfg")]
pub const ALPHA: [&[u8]; 4] = [
    include_bytes!("../shaders/alpha0.spv"),
    include_bytes!("../shaders/alpha1.spv"),
    include_bytes!("../shaders/alpha2.spv"),
    include_bytes!("../shaders/alpha3.spv"),
];
#[cfg(feature = "lsfg")]
pub const BETA: [&[u8]; 5] = [
    include_bytes!("../shaders/beta0.spv"),
    include_bytes!("../shaders/beta1.spv"),
    include_bytes!("../shaders/beta2.spv"),
    include_bytes!("../shaders/beta3.spv"),
    include_bytes!("../shaders/beta4.spv"),
];
#[cfg(feature = "lsfg")]
pub const GAMMA: [&[u8]; 5] = [
    include_bytes!("../shaders/gamma0.spv"),
    include_bytes!("../shaders/gamma1.spv"),
    include_bytes!("../shaders/gamma2.spv"),
    include_bytes!("../shaders/gamma3.spv"),
    include_bytes!("../shaders/gamma4.spv"),
];
#[cfg(feature = "lsfg")]
pub const DELTA: [&[u8]; 10] = [
    include_bytes!("../shaders/delta0.spv"),
    include_bytes!("../shaders/delta1.spv"),
    include_bytes!("../shaders/delta2.spv"),
    include_bytes!("../shaders/delta3.spv"),
    include_bytes!("../shaders/delta4.spv"),
    include_bytes!("../shaders/delta5.spv"),
    include_bytes!("../shaders/delta6.spv"),
    include_bytes!("../shaders/delta7.spv"),
    include_bytes!("../shaders/delta8.spv"),
    include_bytes!("../shaders/delta9.spv"),
];
#[cfg(feature = "lsfg")]
pub const GENERATE: &[u8] = include_bytes!("../shaders/generate.spv");

/// The `tiny` network's modules (`fgi::pass::tiny`), by entry point name.
pub const TINY: [(&std::ffi::CStr, &[u8]); 28] = [
    (
        c"tiny_e2_down",
        include_bytes!("../shaders/tiny_e2_down.spv"),
    ),
    (c"tiny_e2_res", include_bytes!("../shaders/tiny_e2_res.spv")),
    (
        c"tiny_e3_down",
        include_bytes!("../shaders/tiny_e3_down.spv"),
    ),
    (c"tiny_e3_res", include_bytes!("../shaders/tiny_e3_res.spv")),
    (
        c"tiny_e4_down",
        include_bytes!("../shaders/tiny_e4_down.spv"),
    ),
    (c"tiny_e4_res", include_bytes!("../shaders/tiny_e4_res.spv")),
    (
        c"tiny_e5_down",
        include_bytes!("../shaders/tiny_e5_down.spv"),
    ),
    (c"tiny_e5_res", include_bytes!("../shaders/tiny_e5_res.spv")),
    (c"tiny_prep0", include_bytes!("../shaders/tiny_prep0.spv")),
    (c"tiny_prep", include_bytes!("../shaders/tiny_prep.spv")),
    (
        c"tiny_b0_down",
        include_bytes!("../shaders/tiny_b0_down.spv"),
    ),
    (
        c"tiny_b0_res0",
        include_bytes!("../shaders/tiny_b0_res0.spv"),
    ),
    (
        c"tiny_b0_res1",
        include_bytes!("../shaders/tiny_b0_res1.spv"),
    ),
    (c"tiny_b0_up", include_bytes!("../shaders/tiny_b0_up.spv")),
    (
        c"tiny_b1_down",
        include_bytes!("../shaders/tiny_b1_down.spv"),
    ),
    (
        c"tiny_b1_res0",
        include_bytes!("../shaders/tiny_b1_res0.spv"),
    ),
    (
        c"tiny_b1_res1",
        include_bytes!("../shaders/tiny_b1_res1.spv"),
    ),
    (c"tiny_b1_up", include_bytes!("../shaders/tiny_b1_up.spv")),
    (
        c"tiny_b2_down",
        include_bytes!("../shaders/tiny_b2_down.spv"),
    ),
    (
        c"tiny_b2_res0",
        include_bytes!("../shaders/tiny_b2_res0.spv"),
    ),
    (
        c"tiny_b2_res1",
        include_bytes!("../shaders/tiny_b2_res1.spv"),
    ),
    (c"tiny_b2_up", include_bytes!("../shaders/tiny_b2_up.spv")),
    (
        c"tiny_b3_down",
        include_bytes!("../shaders/tiny_b3_down.spv"),
    ),
    (
        c"tiny_b3_res0",
        include_bytes!("../shaders/tiny_b3_res0.spv"),
    ),
    (
        c"tiny_b3_res1",
        include_bytes!("../shaders/tiny_b3_res1.spv"),
    ),
    (c"tiny_b3_up", include_bytes!("../shaders/tiny_b3_up.spv")),
    (c"tiny_still", include_bytes!("../shaders/tiny_still.spv")),
    (c"tiny_blend", include_bytes!("../shaders/tiny_blend.spv")),
];

/// The `tiny` module named `name`.
fn tiny(name: &str) -> Option<(&'static std::ffi::CStr, &'static [u8])> {
    TINY.iter()
        .copied()
        .find(|(entry, _)| entry.to_bytes() == name.as_bytes())
}

/// Split a `<family><index>` name into its family and index.
#[cfg(feature = "lsfg")]
fn indexed(name: &str) -> Option<(&str, usize)> {
    let last = name.char_indices().next_back()?;
    if !last.1.is_ascii_digit() {
        return None;
    }
    let (kind, idx) = name.split_at(name.len() - 1);
    Some((kind, idx.parse::<usize>().ok()?))
}

#[cfg(feature = "lsfg")]
fn entry_table(family: &str) -> &'static [&'static std::ffi::CStr] {
    if family.eq_ignore_ascii_case("alpha") {
        &ALPHA_ENTRY
    } else if family.eq_ignore_ascii_case("beta") {
        &BETA_ENTRY
    } else if family.eq_ignore_ascii_case("gamma") {
        &GAMMA_ENTRY
    } else if family.eq_ignore_ascii_case("delta") {
        &DELTA_ENTRY
    } else {
        &[]
    }
}

pub fn blob(name: &str) -> Option<&'static [u8]> {
    match name {
        #[cfg(feature = "lsfg")]
        "mipmaps" => Some(MIPMAPS),
        #[cfg(feature = "lsfg")]
        "generate" => Some(GENERATE),
        _ if name.starts_with("tiny_") => tiny(name).map(|(_, blob)| blob),
        #[cfg(feature = "lsfg")]
        _ => {
            let (kind, idx) = indexed(name)?;
            let data: &[&[u8]] = if kind.eq_ignore_ascii_case("alpha") {
                &ALPHA
            } else if kind.eq_ignore_ascii_case("beta") {
                &BETA
            } else if kind.eq_ignore_ascii_case("gamma") {
                &GAMMA
            } else if kind.eq_ignore_ascii_case("delta") {
                &DELTA
            } else {
                return None;
            };
            data.get(idx).copied()
        }
        #[cfg(not(feature = "lsfg"))]
        _ => None,
    }
}

#[cfg(all(test, feature = "lsfg"))]
mod tests {
    use super::*;

    const _: () = assert!(ALPHA.len() == 4);
    const _: () = assert!(BETA.len() == 5);
    const _: () = assert!(GAMMA.len() == 5);
    const _: () = assert!(DELTA.len() == 10);

    #[test]
    fn blobs_have_magic() {
        let all = [MIPMAPS, GENERATE]
            .into_iter()
            .chain(TINY.map(|(_, blob)| blob))
            .chain(ALPHA)
            .chain(BETA)
            .chain(GAMMA)
            .chain(DELTA);
        for b in all {
            assert!(b.len() >= 4);
            assert_eq!(&b[..4], &[0x03, 0x02, 0x23, 0x07]);
        }
    }

    #[test]
    fn blob_lookup_single_names() {
        assert!(blob("mipmaps") == Some(MIPMAPS));
        assert!(blob("generate") == Some(GENERATE));
    }

    #[test]
    fn blob_lookup_indices() {
        for (i, expected) in ALPHA.iter().enumerate() {
            let name = format!("alpha{i}");
            assert!(blob(&name) == Some(*expected));
        }
        for i in 0..5 {
            let name = format!("beta{i}");
            assert!(blob(&name) == Some(BETA[i]));
            let name = format!("gamma{i}");
            assert!(blob(&name) == Some(GAMMA[i]));
        }
        for (i, expected) in DELTA.iter().enumerate() {
            let name = format!("delta{i}");
            assert!(blob(&name) == Some(*expected));
        }
    }

    #[test]
    fn blob_lookup_unknown_is_none() {
        assert!(blob("alpha4").is_none());
        assert!(blob("beta5").is_none());
        assert!(blob("gamma5").is_none());
        assert!(blob("delta10").is_none());
        assert!(blob("nonsense0").is_none());
        assert!(blob("mipmaps0").is_none());
        assert!(blob("").is_none());
        assert!(blob("alphax").is_none());
    }

    #[test]
    fn blob_lookup_case_insensitive_kind() {
        assert!(blob("ALPHA0") == Some(ALPHA[0]));
        assert!(blob("Delta7") == Some(DELTA[7]));
    }

    #[test]
    fn entry_lookup() {
        assert_eq!(entry("mipmaps"), Some(c"mipmaps"));
        assert_eq!(entry("generate"), Some(c"generate"));
        assert_eq!(entry("alpha0"), Some(c"alpha0"));
        assert_eq!(entry("beta4"), Some(c"beta4"));
        assert_eq!(entry("BETA4"), Some(c"beta4"));
        assert_eq!(entry("gamma2"), Some(c"gamma2"));
        assert_eq!(entry("delta9"), Some(c"delta9"));
        assert_eq!(entry("alpha4"), None);
        assert_eq!(entry("delta10"), None);
        assert_eq!(entry("nonsense0"), None);
        assert_eq!(entry(""), None);
        // every blob the engine can load also has an entry point name
        for name in names() {
            assert!(blob(&name).is_some(), "{name} has no blob");
            assert!(entry(&name).is_some(), "{name} has no entry point");
        }
    }
}

/// Every shader name the engine can load, in the order the tables list them.
#[cfg(test)]
fn names() -> Vec<String> {
    let mut names = Vec::new();
    #[cfg(feature = "lsfg")]
    {
        names.extend(["mipmaps".to_owned(), "generate".to_owned()]);
        for (family, count) in [("alpha", 4), ("beta", 5), ("gamma", 5), ("delta", 10)] {
            names.extend((0..count).map(|i| format!("{family}{i}")));
        }
    }
    names.extend(
        TINY.iter()
            .map(|(entry, _)| entry.to_string_lossy().into_owned()),
    );
    names
}

/// Ground-truth check of the hand-written descriptor tables in `fgi::pass`:
/// a minimal SPIR-V reflection of each shipped module (set 0 bindings and
/// their descriptor kinds) must match the table the pass builds its set
/// layout from. A mismatch is a GPU-side bug (wrong layout binding type).
#[cfg(test)]
mod reflect {
    use std::collections::{BTreeMap, HashMap};

    use ash::vk::DescriptorType as D;

    use super::*;

    const OP_TYPE_IMAGE: u16 = 25;
    const OP_TYPE_SAMPLER: u16 = 26;
    const OP_TYPE_SAMPLED_IMAGE: u16 = 27;
    const OP_TYPE_ARRAY: u16 = 28;
    const OP_TYPE_RUNTIME_ARRAY: u16 = 29;
    const OP_TYPE_STRUCT: u16 = 30;
    const OP_VARIABLE: u16 = 59;
    const OP_DECORATE: u16 = 71;
    const DECORATION_BINDING: u32 = 33;
    const DECORATION_DESCRIPTOR_SET: u32 = 34;
    const STORAGE_CLASS_UNIFORM: u32 = 2;

    /// binding -> descriptor type for every decorated resource variable
    fn reflect(blob: &[u8]) -> BTreeMap<u32, D> {
        let words: Vec<u32> = blob
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        let mut bindings = HashMap::new();
        let mut sets = HashMap::new();
        let mut types: HashMap<u32, (u16, Vec<u32>)> = HashMap::new();
        let mut vars = Vec::new(); // (variable id, pointer type id)
        let mut i = 5; // skip the header
        while i < words.len() {
            let (len, op) = ((words[i] >> 16) as usize, (words[i] & 0xffff) as u16);
            let args = &words[i + 1..i + len];
            match op {
                OP_DECORATE if args[1] == DECORATION_BINDING => {
                    bindings.insert(args[0], args[2]);
                }
                OP_DECORATE if args[1] == DECORATION_DESCRIPTOR_SET => {
                    sets.insert(args[0], args[2]);
                }
                OP_VARIABLE => vars.push((args[1], args[0])),
                19..=39 => {
                    types.insert(args[0], (op, args[1..].to_vec()));
                }
                _ => {}
            }
            i += len;
        }
        let mut out = BTreeMap::new();
        for (id, ptr) in vars {
            let Some(&binding) = bindings.get(&id) else {
                continue;
            };
            assert_eq!(sets.get(&id).copied().unwrap_or(0), 0, "only set 0 is used");
            // OpTypePointer operands: storage class, pointee type
            let (storage_class, mut ty) = (types[&ptr].1[0], types[&ptr].1[1]);
            while matches!(types[&ty].0, OP_TYPE_ARRAY | OP_TYPE_RUNTIME_ARRAY) {
                ty = types[&ty].1[0];
            }
            let (op, operands) = &types[&ty];
            let kind = match *op {
                OP_TYPE_SAMPLER => D::SAMPLER,
                OP_TYPE_SAMPLED_IMAGE => D::COMBINED_IMAGE_SAMPLER,
                // OpTypeImage operand 5 = Sampled: 1 sampled, 2 storage
                OP_TYPE_IMAGE if operands[5] == 2 => D::STORAGE_IMAGE,
                OP_TYPE_IMAGE => D::SAMPLED_IMAGE,
                OP_TYPE_STRUCT if storage_class == STORAGE_CLASS_UNIFORM => D::UNIFORM_BUFFER,
                OP_TYPE_STRUCT => D::STORAGE_BUFFER,
                other => panic!("unhandled resource type opcode {other}"),
            };
            out.insert(binding, kind);
        }
        out
    }

    fn check(name: &str, blob: &[u8], table: &[(usize, D)]) -> Vec<String> {
        let want: Vec<D> = table
            .iter()
            .flat_map(|&(n, d)| std::iter::repeat_n(d, n))
            .collect();
        let got = reflect(blob);
        let mut errs: Vec<String> = got
            .iter()
            .filter(|&(&b, &ty)| want.get(b as usize) != Some(&ty))
            .map(|(b, ty)| {
                format!(
                    "{name}: binding {b} is {ty:?} in SPIR-V, table has {:?}",
                    want.get(*b as usize)
                )
            })
            .collect();
        if got.len() != want.len() {
            errs.push(format!(
                "{name}: SPIR-V declares {} bindings, table {}",
                got.len(),
                want.len()
            ));
        }
        errs
    }

    #[test]
    fn descriptor_tables_match_spirv() {
        let mut errs = Vec::new();
        #[cfg(feature = "lsfg")]
        {
            use crate::fgi::pass::{alpha, beta, delta, gamma, generate, mipmaps};
            errs.extend(check("mipmaps", MIPMAPS, mipmaps::mipmaps_shader_table()));
            errs.extend(check(
                "generate",
                GENERATE,
                generate::generate_shader_table(),
            ));
            for (i, b) in ALPHA.iter().enumerate() {
                errs.extend(check(&format!("alpha{i}"), b, alpha::alpha_shader_table(i)));
            }
            for (i, b) in BETA.iter().enumerate() {
                errs.extend(check(&format!("beta{i}"), b, beta::beta_shader_table(i)));
            }
            for (i, b) in GAMMA.iter().enumerate() {
                errs.extend(check(&format!("gamma{i}"), b, gamma::gamma_shader_table(i)));
            }
            for (i, b) in DELTA.iter().enumerate() {
                errs.extend(check(&format!("delta{i}"), b, delta::delta_shader_table(i)));
            }
        }
        for (entry, b) in TINY {
            let name = entry.to_string_lossy();
            let table = crate::fgi::pass::tiny::tiny_shader_table(&name).expect("table");
            errs.extend(check(&name, b, &table));
        }
        assert!(errs.is_empty(), "{}", errs.join("\n"));
    }

    /// The string table above must equal what each shipped module actually
    /// declares: a shader whose entry point moved would otherwise fail only
    /// at pipeline creation, on the GPU.
    #[test]
    fn entry_points_match_spirv() {
        let mut errs = Vec::new();
        for name in names() {
            let bytes = blob(&name).expect("blob for a listed name");
            let got = entries(bytes);
            let want = entry(&name).expect("entry point for a listed name");
            if got != [want.to_string_lossy().into_owned()] {
                errs.push(format!(
                    "{name}: module declares {got:?}, table has {want:?}"
                ));
            }
        }
        assert!(errs.is_empty(), "{}", errs.join("\n"));
    }

    /// Entry point names declared by a module, in order.
    fn entries(blob: &[u8]) -> Vec<String> {
        const OP_ENTRY_POINT: u16 = 15;
        let words: Vec<u32> = blob
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        let mut out = Vec::new();
        let mut i = 5;
        while i < words.len() {
            let (len, op) = ((words[i] >> 16) as usize, (words[i] & 0xffff) as u16);
            if op == OP_ENTRY_POINT {
                // [ExecutionModel, EntryPoint id, name...]
                let start = i + 3;
                let name: Vec<u8> = words[start..i + len]
                    .iter()
                    .flat_map(|w| w.to_le_bytes())
                    .take_while(|b| *b != 0)
                    .collect();
                out.push(String::from_utf8_lossy(&name).into_owned());
            }
            i += len;
        }
        out
    }
}
