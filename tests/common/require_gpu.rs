//! Skip handling shared by the GPU test binaries.
//!
//! A GPU test that cannot run returns early and is reported as passed, which
//! is right on a machine without a device but hides a broken Vulkan setup on
//! the one that should have it. `VKFRAMEGEN_REQUIRE_GPU=1` turns every skip
//! into a failure, for verifying on real hardware.

/// Report why the test cannot run: a panic when `VKFRAMEGEN_REQUIRE_GPU=1`,
/// otherwise a message on stderr, after which the caller returns.
pub fn skip(reason: &str) {
    if std::env::var("VKFRAMEGEN_REQUIRE_GPU").as_deref() == Ok("1") {
        panic!("{reason} (VKFRAMEGEN_REQUIRE_GPU=1 forbids skipping)");
    }
    eprintln!("{reason}");
}
