// Parts ported from lsfg-vk (MIT);
// see THIRD-PARTY-NOTICES.md.

use std::ffi::CStr;
use std::os::raw::c_char;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

use ash::vk::{self, Handle as _};

use crate::config::Config;

static CFG: OnceLock<Config> = OnceLock::new();
static PANIC_LOGGED: AtomicBool = AtomicBool::new(false);

pub fn read() -> &'static Config {
    CFG.get_or_init(|| {
        crate::log::init();
        let cfg = Config::from_env();
        if cfg.enabled {
            crate::log_info!(
                "config: active (flow_scale={:?}, hdr={:?}, model={:?}, multiplier={})",
                cfg.flow_scale,
                cfg.hdr,
                cfg.model,
                cfg.multiplier
            );
            // clear the MESA present-mode override so our FIFO enforcement
            // is not fought; once per process, like the reference ctor
            crate::log_debug!("config: unsafe entry: remove_var MESA_VK_WSI_PRESENT_MODE");
            unsafe { std::env::remove_var("MESA_VK_WSI_PRESENT_MODE") };
            crate::log_info!("MESA_VK_WSI_PRESENT_MODE removed");
        } else {
            crate::log_info!("config: inert");
        }
        cfg
    })
}

/// Log the first recovered panic only (a panicking proc-addr lookup would
/// otherwise log on every call); returns whether this call logged.
fn log_panic_once(ctx: &str) -> bool {
    log_panic_once_in(&PANIC_LOGGED, ctx)
}

fn log_panic_once_in(logged: &AtomicBool, ctx: &str) -> bool {
    let first = !logged.swap(true, Ordering::Relaxed);
    if first {
        crate::log_error!("panic recovered in {ctx}; returning null/0, continuing passthrough");
    }
    first
}

#[unsafe(no_mangle)]
pub extern "system" fn layer_vkGetInstanceProcAddr(
    instance: vk::Instance,
    name: *const c_char,
) -> *const std::ffi::c_void {
    let un = std::panic::catch_unwind(|| layer_get_instance_proc_addr(instance, name));
    match un {
        Ok(f) => f,
        Err(_) => {
            log_panic_once("layer_vkGetInstanceProcAddr");
            std::ptr::null()
        }
    }
}

fn layer_get_instance_proc_addr(
    instance: vk::Instance,
    name: *const c_char,
) -> *const std::ffi::c_void {
    if name.is_null() {
        crate::log_warn!("layer_vkGetInstanceProcAddr: null pName");
        return std::ptr::null();
    }
    if instance.as_raw() == 0 {
        crate::log_debug!(
            "layer_vkGetInstanceProcAddr: null instance for {name:?} (pre-instance query, valid per spec)"
        );
    }
    let lookup = unsafe { CStr::from_ptr(name) }
        .to_string_lossy()
        .into_owned();
    crate::log_trace!("layer_vkGetInstanceProcAddr({instance:?}, {name:?})");
    let forward = |f: Option<usize>| {
        let addr = f.unwrap_or_else(|| unsafe { crate::hooks::next_gipa_for(instance, name) });
        addr as isize as *const std::ffi::c_void
    };
    forward(crate::hooks::instance_fn(&lookup))
}

#[unsafe(no_mangle)]
pub extern "system" fn layer_vkGetDeviceProcAddr(
    device: vk::Device,
    name: *const c_char,
) -> *const std::ffi::c_void {
    let un = std::panic::catch_unwind(|| layer_get_device_proc_addr(device, name));
    match un {
        Ok(f) => f,
        Err(_) => {
            log_panic_once("layer_vkGetDeviceProcAddr");
            std::ptr::null()
        }
    }
}

fn layer_get_device_proc_addr(device: vk::Device, name: *const c_char) -> *const std::ffi::c_void {
    if name.is_null() {
        crate::log_warn!("layer_vkGetDeviceProcAddr: null pName");
        return std::ptr::null();
    }
    if device.as_raw() == 0 {
        crate::log_warn!(
            "layer_vkGetDeviceProcAddr: null device querying {:?}",
            unsafe { CStr::from_ptr(name) }
        );
    }
    let lookup = unsafe { CStr::from_ptr(name) }
        .to_string_lossy()
        .into_owned();
    crate::log_trace!("layer_vkGetDeviceProcAddr({device:?}, {name:?})");
    let forward = |f: Option<usize>| {
        let addr = f.unwrap_or_else(|| unsafe { crate::hooks::next_gpa_for(device, name) });
        addr as isize as *const std::ffi::c_void
    };
    if let Some(f) = crate::hooks::destroy_fn(&lookup) {
        return forward(Some(f));
    }
    forward(crate::hooks::device_fn(&lookup))
}

#[cfg(test)]
mod tests {
    use super::*;

    // own flag, not PANIC_LOGGED: another test in this binary reaching a
    // recovered proc-addr panic first must not make this one fail
    #[test]
    fn panic_logged_once() {
        let logged = AtomicBool::new(false);
        assert!(log_panic_once_in(&logged, "first"));
        assert!(!log_panic_once_in(&logged, "second"));
        assert!(!log_panic_once_in(&logged, "third"));
    }
}
