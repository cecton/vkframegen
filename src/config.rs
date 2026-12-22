use std::sync::atomic::{AtomicBool, Ordering};

use crate::fgi::Model;

/// Process-level framegen enable latch (`force_2x`). The engine path is only
/// taken while this is `true`; the first FGI initialization failure flips it
/// to `false` permanently for the process (AGENTS contract: no retry storm).
static FORCE_2X: AtomicBool = AtomicBool::new(true);

/// Whether framegen may still initialize for fresh swapchains.
pub fn force_2x() -> bool {
    FORCE_2X.load(Ordering::Relaxed)
}

/// One-shot process-level degradation: flip `force_2x` to `false` and log
/// exactly once, no matter how many call sites report failures afterwards.
pub fn disable_force_2x(reason: &str) {
    if FORCE_2X.swap(false, Ordering::Relaxed) {
        crate::log_error!(
            "config: framegen degraded for process (force_2x=false): {reason}; \
             all swapchains present passthrough from now on"
        );
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Config {
    pub enabled: bool,
    pub flow_scale: f32,
    pub hdr: bool,
    pub model: Model,
    /// Frames presented per real frame: 1 (present pacing only, no frame
    /// generation) to 4, the real frame plus `multiplier - 1` generated ones.
    pub multiplier: u32,
}

impl Config {
    pub fn parse(
        disable_raw: Option<&str>,
        flow_raw: Option<&str>,
        hdr_raw: Option<&str>,
        model_raw: Option<&str>,
        multiplier_raw: Option<&str>,
    ) -> Config {
        // loading the layer is the activation (explicit instance layer);
        // the disable variable is the escape hatch for a loaded layer
        let mut enabled = disable_raw != Some("1");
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
        let model = match model_raw {
            None | Some("tiny") => Model::Tiny,
            #[cfg(feature = "lsfg")]
            Some("lsfg") => Model::Lsfg,
            // asking for lsfg and silently getting tiny would hide that the
            // build cannot give what was asked for
            #[cfg(not(feature = "lsfg"))]
            Some(raw @ "lsfg") => {
                enabled = false;
                crate::log_error!(
                    "VKFRAMEGEN_MODEL={raw:?} rejected: this build has no lsfg (built without the `lsfg` feature)"
                );
                Model::Tiny
            }
            Some(raw) => {
                enabled = false;
                crate::log_error!("VKFRAMEGEN_MODEL={raw:?} rejected: need lsfg or tiny");
                Model::Tiny
            }
        };
        let mut multiplier = 2;
        if let Some(raw) = multiplier_raw {
            match raw.parse::<u32>() {
                Ok(v) if (1..=4).contains(&v) => multiplier = v,
                _ => {
                    enabled = false;
                    crate::log_error!(
                        "VKFRAMEGEN_MULTIPLIER={raw:?} rejected: need integer in [1,4]"
                    );
                }
            }
        }
        Config {
            enabled,
            flow_scale,
            hdr: hdr_raw == Some("1"),
            model,
            multiplier,
        }
    }

    pub fn from_env() -> Config {
        Config::parse(
            std::env::var("VKFRAMEGEN_DISABLE").ok().as_deref(),
            std::env::var("VKFRAMEGEN_FLOW_SCALE").ok().as_deref(),
            std::env::var("VKFRAMEGEN_HDR").ok().as_deref(),
            std::env::var("VKFRAMEGEN_MODEL").ok().as_deref(),
            std::env::var("VKFRAMEGEN_MULTIPLIER").ok().as_deref(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enabled_when_loaded() {
        let c = Config::parse(None, None, None, None, None);
        assert!(c.enabled);
        assert_eq!(c.flow_scale, 1.0);
        assert!(!c.hdr);
        assert_eq!(c.model, Model::Tiny);
        assert_eq!(c.multiplier, 2);
    }

    #[test]
    fn disable_is_the_escape_hatch() {
        let c = Config::parse(Some("1"), None, None, None, None);
        assert!(!c.enabled);
    }

    #[test]
    fn force2x_latch() {
        assert!(force_2x());
        disable_force_2x("config test");
        assert!(!force_2x());
        // flipping again must stay off and must not log again
        disable_force_2x("config test again");
        assert!(!force_2x());
    }

    #[test]
    fn bad_flow_scale_rejected() {
        let c = Config::parse(None, Some("0.1"), None, None, None);
        assert!(!c.enabled);
        let c = Config::parse(None, Some("2.0"), None, None, None);
        assert!(!c.enabled);
    }

    #[test]
    fn model_selection() {
        let c = Config::parse(None, None, None, Some("lsfg"), None);
        #[cfg(feature = "lsfg")]
        {
            assert!(c.enabled);
            assert_eq!(c.model, Model::Lsfg);
        }
        #[cfg(not(feature = "lsfg"))]
        assert!(!c.enabled);
        let c = Config::parse(None, None, None, Some("tiny"), None);
        assert!(c.enabled);
        assert_eq!(c.model, Model::Tiny);
        assert!(!Config::parse(None, None, None, Some("rife"), None).enabled);
    }

    #[test]
    fn multiplier_selection() {
        for (raw, want) in [("1", 1), ("2", 2), ("3", 3), ("4", 4)] {
            let c = Config::parse(None, None, None, None, Some(raw));
            assert!(c.enabled, "{raw}");
            assert_eq!(c.multiplier, want);
        }
        for raw in ["0", "5", "-1", "2.0", "x2", ""] {
            assert!(
                !Config::parse(None, None, None, None, Some(raw)).enabled,
                "{raw:?}"
            );
        }
    }

    #[test]
    fn tiny_takes_every_multiplier() {
        for raw in ["1", "2", "3", "4"] {
            assert!(Config::parse(None, None, None, Some("tiny"), Some(raw)).enabled);
        }
    }
}
