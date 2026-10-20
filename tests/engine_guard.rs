//! Own test binary: the guard writes the process environment and flips a
//! process-global flag, which would race the unit tests running in
//! parallel threads of the lib test binary.

use vkframegen_x2::hooks::{EngineInstanceGuard, env_disabled};

#[test]
fn engine_instance_guard_scopes_disable() {
    // the hooks never read VKFRAMEGEN_DISABLE per call (a user-set value is
    // folded into Config::enabled at load)
    unsafe { std::env::remove_var("VKFRAMEGEN_DISABLE") };
    assert!(!env_disabled());

    // inside the guard: the loader sees the variable, the hooks pass through
    {
        let _guard = EngineInstanceGuard::enter();
        assert!(env_disabled());
        assert_eq!(std::env::var("VKFRAMEGEN_DISABLE").as_deref(), Ok("1"));
    }
    assert!(!env_disabled());
    assert!(
        std::env::var_os("VKFRAMEGEN_DISABLE").is_none(),
        "guard left the variable set"
    );

    unsafe { std::env::set_var("VKFRAMEGEN_DISABLE", "1") };
    assert!(
        !env_disabled(),
        "hooks must not read the environment per call"
    );

    // a pre-existing value is restored as it was, not removed or forced to 1
    unsafe { std::env::set_var("VKFRAMEGEN_DISABLE", "0") };
    {
        let _guard = EngineInstanceGuard::enter();
        assert_eq!(std::env::var("VKFRAMEGEN_DISABLE").as_deref(), Ok("1"));
    }
    assert_eq!(std::env::var("VKFRAMEGEN_DISABLE").as_deref(), Ok("0"));
    assert!(!env_disabled());
}
