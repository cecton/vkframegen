//! Own test binary: the guard flips a process-global flag, which would race
//! the unit tests running in parallel threads of the lib test binary.

use vkframegen_x2::hooks::{EngineInstanceGuard, env_disabled};

#[test]
fn engine_instance_guard_scopes_passthrough() {
    assert!(!env_disabled());

    // inside the guard: the hooks pass through, the environment is untouched
    {
        let _guard = EngineInstanceGuard::enter();
        assert!(env_disabled());
    }
    assert!(!env_disabled());

    // a user-set escape hatch is neither read per call nor rewritten
    unsafe { std::env::set_var("VKFRAMEGEN_DISABLE", "0") };
    {
        let _guard = EngineInstanceGuard::enter();
        assert_eq!(std::env::var("VKFRAMEGEN_DISABLE").as_deref(), Ok("0"));
    }
    assert_eq!(std::env::var("VKFRAMEGEN_DISABLE").as_deref(), Ok("0"));
    assert!(!env_disabled());
}
