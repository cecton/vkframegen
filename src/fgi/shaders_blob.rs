/// Entry point name of every committed reference blob: the DXBC translation
/// wraps its body in a `main` that calls `cs_main`, so all 26 modules share
/// it. A rust-gpu build of the same shader names its entry after the shader
/// instead, which is why `Pipeline::new` takes the name as a parameter.
pub const REFERENCE_ENTRY: &std::ffi::CStr = c"main";

pub const MIPMAPS: &[u8] = include_bytes!("../shaders/mipmaps.spv");
pub const ALPHA: [&[u8]; 4] = [
    include_bytes!("../shaders/alpha0.spv"),
    include_bytes!("../shaders/alpha1.spv"),
    include_bytes!("../shaders/alpha2.spv"),
    include_bytes!("../shaders/alpha3.spv"),
];
pub const BETA: [&[u8]; 5] = [
    include_bytes!("../shaders/beta0.spv"),
    include_bytes!("../shaders/beta1.spv"),
    include_bytes!("../shaders/beta2.spv"),
    include_bytes!("../shaders/beta3.spv"),
    include_bytes!("../shaders/beta4.spv"),
];
pub const GAMMA: [&[u8]; 5] = [
    include_bytes!("../shaders/gamma0.spv"),
    include_bytes!("../shaders/gamma1.spv"),
    include_bytes!("../shaders/gamma2.spv"),
    include_bytes!("../shaders/gamma3.spv"),
    include_bytes!("../shaders/gamma4.spv"),
];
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
pub const GENERATE: &[u8] = include_bytes!("../shaders/generate.spv");

pub fn blob(name: &str) -> Option<&'static [u8]> {
    match name {
        "mipmaps" => Some(MIPMAPS),
        "generate" => Some(GENERATE),
        _ => {
            let last = name.char_indices().next_back()?;
            if !last.1.is_ascii_digit() {
                return None;
            }
            let (kind, idx) = name.split_at(name.len() - 1);
            let idx = idx.parse::<usize>().ok()?;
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
    }
}

#[cfg(test)]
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
}

/// Ground-truth check of the hand-written descriptor tables in `fgi::pass`:
/// a minimal SPIR-V reflection of each committed blob (set 0 bindings and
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
        let words: Vec<u32> = blob.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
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
            .map(|(b, ty)| format!("{name}: binding {b} is {ty:?} in SPIR-V, table has {:?}", want.get(*b as usize)))
            .collect();
        if got.len() != want.len() {
            errs.push(format!("{name}: SPIR-V declares {} bindings, table {}", got.len(), want.len()));
        }
        errs
    }

    #[test]
    fn descriptor_tables_match_spirv() {
        use crate::fgi::pass::{alpha, beta, delta, gamma, generate, mipmaps};
        let mut errs = check("mipmaps", MIPMAPS, mipmaps::mipmaps_shader_table());
        errs.extend(check("generate", GENERATE, generate::generate_shader_table()));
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
        assert!(errs.is_empty(), "{}", errs.join("\n"));
    }
}
