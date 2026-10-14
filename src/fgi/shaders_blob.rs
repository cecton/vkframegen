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
