pub mod resource;
pub mod shader;

use std::sync::{Mutex, MutexGuard};

use ash::vk;

use crate::fgi::error::{Result, VulkanError};

/// Shared pool-lock helper: turns a poisoned pool mutex into a VulkanError
/// instead of panicking (host must never crash).
pub(crate) fn lock<T>(lock: &Mutex<T>) -> Result<MutexGuard<'_, T>> {
    lock.lock().map_err(|e| {
        VulkanError::new(
            vk::Result::ERROR_UNKNOWN,
            format!("Pool mutex poisoned: {e}"),
        )
    })
}
