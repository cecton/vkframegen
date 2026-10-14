#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Config {
    pub enabled: bool,
    pub flow_scale: f32,
    pub hdr: bool,
}

impl Config {
    pub fn parse(
        enabled_raw: Option<&str>,
        disable_raw: Option<&str>,
        flow_raw: Option<&str>,
        hdr_raw: Option<&str>,
    ) -> Config {
        let mut enabled = enabled_raw == Some("1") && disable_raw != Some("1");
        let mut flow_scale = 1.0_f32;
        if let Some(raw) = flow_raw {
            match raw.parse::<f32>() {
                Ok(v) if (0.25..=1.0).contains(&v) => flow_scale = v,
                _ => {
                    enabled = false;
                    crate::log_error!(
                        "VKFRAMEGEN_FLOW_SCALE={raw:?} rejected: need float in [0.25,1.0]"
                    );
                }
            }
        }
        Config {
            enabled,
            flow_scale,
            hdr: hdr_raw == Some("1"),
        }
    }

    pub fn from_env() -> Config {
        Config::parse(
            std::env::var("VKFRAMEGEN").ok().as_deref(),
            std::env::var("VKFRAMEGEN_DISABLE").ok().as_deref(),
            std::env::var("VKFRAMEGEN_FLOW_SCALE").ok().as_deref(),
            std::env::var("VKFRAMEGEN_HDR").ok().as_deref(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inert_unless_activated() {
        let c = Config::parse(None, None, None, None);
        assert!(!c.enabled);
    }

    #[test]
    fn activate_and_validate() {
        let c = Config::parse(Some("1"), None, None, None);
        assert!(c.enabled);
        assert_eq!(c.flow_scale, 1.0);
        assert!(!c.hdr);
    }

    #[test]
    fn disable_overrides_enable() {
        let c = Config::parse(Some("1"), Some("1"), None, None);
        assert!(!c.enabled);
    }

    #[test]
    fn bad_flow_scale_rejected() {
        let c = Config::parse(Some("1"), None, Some("0.1"), None);
        assert!(!c.enabled);
        let c = Config::parse(Some("1"), None, Some("2.0"), None);
        assert!(!c.enabled);
    }
}
