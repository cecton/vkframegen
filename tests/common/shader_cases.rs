//! Per-shader descriptor layout for the parity harness, derived from the
//! reference blobs instead of typed by hand.
//!
//! `bindings(<blob>)` parses a module and reports, per binding, what the
//! shader declares it uses. The harness builds its descriptor sets from that,
//! so a case cannot drift from the shader it drives.

use std::collections::BTreeMap;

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

/// What a binding points at, as far as the harness needs to distinguish it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    Sampler,
    SampledImage,
    StorageImage,
    UniformBuffer,
}

/// binding -> kind, for descriptor set 0.
pub fn bindings(blob: &[u8]) -> BTreeMap<u32, Kind> {
    use std::collections::HashMap;

    let words: Vec<u32> = blob
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    let mut bindings = HashMap::new();
    let mut sets = HashMap::new();
    let mut types: HashMap<u32, (u16, Vec<u32>)> = HashMap::new();
    let mut vars = Vec::new();
    let mut i = 5;
    while i < words.len() {
        let (len, op) = ((words[i] >> 16) as usize, (words[i] & 0xffff) as u16);
        // `len` counts the opcode word itself
        let args = &words[i + 1..i + len];
        match op {
            OP_DECORATE if args[1] == DECORATION_BINDING => {
                bindings.insert(args[0], args[2]);
            }
            OP_DECORATE if args[1] == DECORATION_DESCRIPTOR_SET => {
                sets.insert(args[0], args[2]);
            }
            // OpVariable: [result type, result id, storage class]
            OP_VARIABLE => vars.push((args[0], args[1])),
            19..=39 => {
                types.insert(args[0], (op, args[1..].to_vec()));
            }
            _ => {}
        }
        i += len;
    }
    let mut out = BTreeMap::new();
    for (ptr, id) in vars {
        let Some(&binding) = bindings.get(&id) else {
            continue;
        };
        assert_eq!(sets.get(&id).copied().unwrap_or(0), 0, "only set 0 is used");
        let (storage_class, mut ty) = (types[&ptr].1[0], types[&ptr].1[1]);
        while matches!(types[&ty].0, OP_TYPE_ARRAY | OP_TYPE_RUNTIME_ARRAY) {
            ty = types[&ty].1[0];
        }
        let (op, operands) = &types[&ty];
        let kind = match *op {
            OP_TYPE_SAMPLER => Kind::Sampler,
            OP_TYPE_SAMPLED_IMAGE => Kind::SampledImage,
            // OpTypeImage operand 5 = Sampled: 1 sampled, 2 storage
            OP_TYPE_IMAGE if operands[5] == 2 => Kind::StorageImage,
            OP_TYPE_IMAGE => Kind::SampledImage,
            OP_TYPE_STRUCT if storage_class == STORAGE_CLASS_UNIFORM => Kind::UniformBuffer,
            other => panic!("unhandled resource type opcode {other}"),
        };
        out.insert(binding, kind);
    }
    out
}
