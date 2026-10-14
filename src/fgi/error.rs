use std::fmt;

use ash::vk;

/// Vulkan-specific error, mirroring `LSFG::vulkan_error`: carries the failing
/// result code plus a contextual message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VulkanError {
    pub result: vk::Result,
    pub msg: String,
}

impl VulkanError {
    pub fn new(result: vk::Result, msg: impl Into<String>) -> Self {
        Self {
            result,
            msg: msg.into(),
        }
    }
}

impl fmt::Display for VulkanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} (error {})",
            self.msg,
            self.result.as_raw()
        )
    }
}

impl std::error::Error for VulkanError {}

/// Stacked error, mirroring `LSFG::rethrowable_error`: wraps an inner error
/// with additional context on top.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RethrowableError {
    pub msg: String,
    pub inner: String,
}

impl RethrowableError {
    pub fn new(msg: impl Into<String>, inner: &(impl std::error::Error + ?Sized)) -> Self {
        let msg = msg.into();
        let inner = format!("{msg}\n- {inner}");
        Self { msg, inner }
    }
}

impl fmt::Display for RethrowableError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.inner)
    }
}

impl std::error::Error for RethrowableError {}

pub type Result<T> = std::result::Result<T, VulkanError>;
