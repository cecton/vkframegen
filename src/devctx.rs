// Parts ported from lsfg-vk (MIT);
// see THIRD-PARTY-NOTICES.md.

use std::ffi::CString;
use std::sync::OnceLock;

use ash::vk::{self, Handle as _};

use crate::fgi::FgiResult as Result;
use crate::fgi::VulkanError;
use crate::hooks::{DevCtx, NextDevice, device_map, insert_dev_ctx};
use crate::{log_debug, log_info};

/// Images a frame-generating swapchain is created with: the app's request,
/// plus one per generated frame (each waits in the FIFO queue while present
/// pacing holds the game back), plus the graphics family index (exact port
/// of the reference `+ deviceInfo.queue.first` offset). Clamped to the
/// surface maximum by the caller.
pub fn swapchain_image_count(requested: u32, multiplier: u32, graphics_family: u32) -> u32 {
    requested
        .saturating_add(multiplier.saturating_sub(1))
        .saturating_add(graphics_family)
}

/// `(vendorID, deviceID)` composite uuid, mirror of reference
/// `Utils::getDeviceUUID`.
pub fn device_uuid(vendor_id: u32, device_id: u32) -> u64 {
    (u64::from(vendor_id) << 32) | u64::from(device_id)
}

/// Engine-facing flow scale: the reference consistently inverts the user
/// configuration (`1.0F / conf.flowScale`) when calling the engine.
pub fn engine_flow_scale(conf_flow_scale: f32) -> f32 {
    1.0 / conf_flow_scale
}

type PfnGetPdQueueProps =
    unsafe extern "system" fn(vk::PhysicalDevice, *mut u32, *mut vk::QueueFamilyProperties);
type PfnGetPdProps =
    unsafe extern "system" fn(vk::PhysicalDevice, *mut vk::PhysicalDeviceProperties);
type PfnGetPdMemProps =
    unsafe extern "system" fn(vk::PhysicalDevice, *mut vk::PhysicalDeviceMemoryProperties);
type PfnGetPdSurfaceCaps = unsafe extern "system" fn(
    vk::PhysicalDevice,
    vk::SurfaceKHR,
    *mut vk::SurfaceCapabilitiesKHR,
) -> vk::Result;
type PfnEnumDeviceExts = unsafe extern "system" fn(
    vk::PhysicalDevice,
    *const std::ffi::c_char,
    *mut u32,
    *mut vk::ExtensionProperties,
) -> vk::Result;
type PfnGetPdFeatures2 =
    unsafe extern "system" fn(vk::PhysicalDevice, *mut vk::PhysicalDeviceFeatures2<'_>);
type PfnGipa =
    unsafe extern "system" fn(vk::Instance, *const std::ffi::c_char) -> *const std::ffi::c_void;

static GLOBAL_PD_QUEUE_PROPS: OnceLock<usize> = OnceLock::new();
static GLOBAL_PD_PROPS: OnceLock<usize> = OnceLock::new();
static GLOBAL_PD_MEM_PROPS: OnceLock<usize> = OnceLock::new();
static GLOBAL_PD_SURFACE_CAPS: OnceLock<usize> = OnceLock::new();
static GLOBAL_PD_ENUM_DEVICE_EXTS: OnceLock<usize> = OnceLock::new();
static GLOBAL_PD_FEATURES2: OnceLock<usize> = OnceLock::new();

fn resolve_gipa<T: Copy>(gipa: PfnGipa, instance: vk::Instance, name: &str) -> Option<T> {
    let cname = CString::new(name).ok()?;
    let p = unsafe { gipa(instance, cname.as_ptr()) };
    if p.is_null() {
        return None;
    }
    Some(unsafe { std::mem::transmute_copy::<*const std::ffi::c_void, T>(&p) })
}

fn resolve_global<T: Copy>(store: &OnceLock<usize>) -> Option<T> {
    let addr = store.get().copied().unwrap_or(0);
    if addr == 0 {
        return None;
    }
    Some(unsafe { std::mem::transmute_copy::<usize, T>(&addr) })
}

/// Stash the instance-level resolvers the DevCtx build needs (queue family
/// properties, physical device properties, memory properties). These are not
/// resolvable through a device GPA, so they are frozen at instance-create
/// time from the captured chain.
///
/// # Safety
/// `gipa_addr` must be the captured next-layer chain GIPA; `instance` the
/// freshly created (valid) instance.
pub unsafe fn capture_pd_fns(gipa_addr: usize, instance: vk::Instance) {
    if gipa_addr == 0 || instance.as_raw() == 0 {
        return;
    }
    let gipa: PfnGipa = unsafe { std::mem::transmute::<usize, PfnGipa>(gipa_addr) };

    if let Some(f) = resolve_gipa::<PfnGetPdQueueProps>(
        gipa,
        instance,
        "vkGetPhysicalDeviceQueueFamilyProperties",
    ) {
        let _ = GLOBAL_PD_QUEUE_PROPS.set(f as usize);
    }
    if let Some(f) = resolve_gipa::<PfnGetPdProps>(gipa, instance, "vkGetPhysicalDeviceProperties")
    {
        let _ = GLOBAL_PD_PROPS.set(f as usize);
    }
    if let Some(f) =
        resolve_gipa::<PfnGetPdMemProps>(gipa, instance, "vkGetPhysicalDeviceMemoryProperties")
    {
        let _ = GLOBAL_PD_MEM_PROPS.set(f as usize);
    }
    if let Some(f) = resolve_gipa::<PfnGetPdSurfaceCaps>(
        gipa,
        instance,
        "vkGetPhysicalDeviceSurfaceCapabilitiesKHR",
    ) {
        let _ = GLOBAL_PD_SURFACE_CAPS.set(f as usize);
    }
    if let Some(f) =
        resolve_gipa::<PfnEnumDeviceExts>(gipa, instance, "vkEnumerateDeviceExtensionProperties")
    {
        let _ = GLOBAL_PD_ENUM_DEVICE_EXTS.set(f as usize);
    }
    if let Some(f) =
        resolve_gipa::<PfnGetPdFeatures2>(gipa, instance, "vkGetPhysicalDeviceFeatures2").or_else(
            || resolve_gipa::<PfnGetPdFeatures2>(gipa, instance, "vkGetPhysicalDeviceFeatures2KHR"),
        )
    {
        let _ = GLOBAL_PD_FEATURES2.set(f as usize);
    }
}

/// Device extensions present pacing needs (`VK_KHR_present_wait` requires
/// `VK_KHR_present_id`).
pub const PACING_EXTS: [&std::ffi::CStr; 2] = [c"VK_KHR_present_id", c"VK_KHR_present_wait"];

/// Whether the device below us supports present pacing: both
/// [`PACING_EXTS`] advertised, and the `presentId` and `presentWait`
/// features reported. `false` whenever the chain cannot answer.
pub fn pacing_supported(pd: vk::PhysicalDevice) -> bool {
    let (Some(enum_exts), Some(features2)) = (
        resolve_global::<PfnEnumDeviceExts>(&GLOBAL_PD_ENUM_DEVICE_EXTS),
        resolve_global::<PfnGetPdFeatures2>(&GLOBAL_PD_FEATURES2),
    ) else {
        log_debug!("devctx: pacing: extension/feature queries not captured");
        return false;
    };
    let mut count: u32 = 0;
    let res = unsafe { enum_exts(pd, std::ptr::null(), &mut count, std::ptr::null_mut()) };
    if res != vk::Result::SUCCESS {
        log_debug!("devctx: pacing: extension count query failed: {res:?}");
        return false;
    }
    let mut props = vec![vk::ExtensionProperties::default(); count as usize];
    let res = unsafe { enum_exts(pd, std::ptr::null(), &mut count, props.as_mut_ptr()) };
    if res != vk::Result::SUCCESS && res != vk::Result::INCOMPLETE {
        log_debug!("devctx: pacing: extension query failed: {res:?}");
        return false;
    }
    props.truncate(count as usize);
    let advertised = |name: &std::ffi::CStr| {
        props
            .iter()
            .any(|p| p.extension_name_as_c_str().is_ok_and(|n| n == name))
    };
    if !PACING_EXTS.iter().all(|n| advertised(n)) {
        log_debug!("devctx: pacing: present_id/present_wait not advertised");
        return false;
    }
    let mut present_id = vk::PhysicalDevicePresentIdFeaturesKHR::default();
    let mut present_wait = vk::PhysicalDevicePresentWaitFeaturesKHR::default();
    let mut features = vk::PhysicalDeviceFeatures2::default()
        .push_next(&mut present_id)
        .push_next(&mut present_wait);
    unsafe { features2(pd, &mut features) };
    let supported = present_id.present_id == vk::TRUE && present_wait.present_wait == vk::TRUE;
    if !supported {
        log_debug!("devctx: pacing: presentId/presentWait features not reported");
    }
    supported
}

/// Max swapchain image count for a surface, resolved through the captured
/// instance chain (reference `Utils::getMaxImageCount`): `0` means unlimited
/// and is reported as 999. `None` when the chain cannot answer (callers then
/// proceed without clamping).
pub fn max_image_count(pd: vk::PhysicalDevice, surface: vk::SurfaceKHR) -> Option<u32> {
    let f_addr = GLOBAL_PD_SURFACE_CAPS.get().copied().unwrap_or(0);
    if f_addr == 0 || surface.as_raw() == 0 {
        return None;
    }
    let f: PfnGetPdSurfaceCaps =
        unsafe { std::mem::transmute_copy::<usize, PfnGetPdSurfaceCaps>(&f_addr) };
    let mut caps = vk::SurfaceCapabilitiesKHR::default();
    let res = unsafe { f(pd, surface, &mut caps) };
    if res != vk::Result::SUCCESS {
        crate::log_debug!("devctx: surface caps query failed: {res:?}; no clamp");
        return None;
    }
    Some(if caps.max_image_count == 0 {
        999
    } else {
        caps.max_image_count
    })
}

fn missing_instance_resolver(res: &str) -> VulkanError {
    VulkanError::new(
        vk::Result::ERROR_INITIALIZATION_FAILED,
        format!("no instance-chain {res} captured"),
    )
}

pub fn pd_queue_family_props(pd: vk::PhysicalDevice) -> Result<Vec<vk::QueueFamilyProperties>> {
    let Some(get_queue_props) = resolve_global::<PfnGetPdQueueProps>(&GLOBAL_PD_QUEUE_PROPS) else {
        return Err(missing_instance_resolver(
            "vkGetPhysicalDeviceQueueFamilyProperties",
        ));
    };
    let mut count: u32 = 0;
    unsafe { get_queue_props(pd, &mut count, std::ptr::null_mut()) };
    let mut families = vec![vk::QueueFamilyProperties::default(); count as usize];
    if count > 0 {
        unsafe { get_queue_props(pd, &mut count, families.as_mut_ptr()) };
    }
    Ok(families)
}

pub fn pd_props(pd: vk::PhysicalDevice) -> Result<vk::PhysicalDeviceProperties> {
    let Some(get_pd_props) = resolve_global::<PfnGetPdProps>(&GLOBAL_PD_PROPS) else {
        return Err(missing_instance_resolver("vkGetPhysicalDeviceProperties"));
    };
    let mut props = vk::PhysicalDeviceProperties::default();
    unsafe { get_pd_props(pd, &mut props) };
    Ok(props)
}

pub fn pd_mem_props(pd: vk::PhysicalDevice) -> Result<vk::PhysicalDeviceMemoryProperties> {
    let Some(get_mem_props) = resolve_global::<PfnGetPdMemProps>(&GLOBAL_PD_MEM_PROPS) else {
        return Err(missing_instance_resolver(
            "vkGetPhysicalDeviceMemoryProperties",
        ));
    };
    let mut mem_props = vk::PhysicalDeviceMemoryProperties::default();
    unsafe { get_mem_props(pd, &mut mem_props) };
    Ok(mem_props)
}

pub fn device_uuid_for(pd: vk::PhysicalDevice) -> Result<u64> {
    let props = pd_props(pd)?;
    let uuid = device_uuid(props.vendor_id, props.device_id);
    log_debug!(
        "devctx: uuid={uuid:#x} from vendor={:#x} device={:#x}",
        props.vendor_id,
        props.device_id
    );
    Ok(uuid)
}

/// Find the graphics-capable family among the queue create infos the app
/// actually enabled (reference `findQueue` port, graphics flag).
pub fn find_graphics_family(
    families: &[vk::QueueFamilyProperties],
    enabled_infos: &[vk::DeviceQueueCreateInfo<'_>],
) -> Option<u32> {
    for info in enabled_infos {
        let idx = info.queue_family_index as usize;
        if idx < families.len() && families[idx].queue_flags.contains(vk::QueueFlags::GRAPHICS) {
            return Some(info.queue_family_index);
        }
    }
    None
}

/// Build the per-device context after successful device creation: resolve the
/// full next-layer function table via the captured GPA, find the graphics
/// queue among the enabled queue create infos, fetch it through the chain,
/// and register the DevCtx.
///
/// # Safety
/// `device` must be the freshly created (valid) device; `physical_device` its
/// parent; `info` the creation info that succeeded for it.
pub unsafe fn build_dev_ctx(
    device: vk::Device,
    physical_device: vk::PhysicalDevice,
    info: &vk::DeviceCreateInfo<'_>,
    pacing: bool,
) -> Result<DevCtx> {
    log_debug!("devctx: building for device {:#x}", device.as_raw());
    let raw = device.as_raw() as isize;
    let table = device_map()
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .get(&raw)
        .copied()
        .ok_or_else(|| {
            VulkanError::new(
                vk::Result::ERROR_INITIALIZATION_FAILED,
                "no captured next-device table for fresh device",
            )
        })?;
    let Some(gpa) = table.gpa else {
        return Err(VulkanError::new(
            vk::Result::ERROR_INITIALIZATION_FAILED,
            "captured next-device table has no GPA",
        ));
    };
    let mut next = NextDevice::resolve_all(device, gpa);
    if pacing {
        next.resolve_pacing(device, gpa);
    }
    // latch the chain present for queue-domain passthrough paths
    crate::hooks::set_chain_queue_present(next.queue_present);

    let Some(get_device_queue) = next.get_device_queue else {
        return Err(VulkanError::new(
            vk::Result::ERROR_INITIALIZATION_FAILED,
            "no chain vkGetDeviceQueue captured",
        ));
    };
    let Some(set_loader_data) = next.set_device_loader_data else {
        return Err(VulkanError::new(
            vk::Result::ERROR_INITIALIZATION_FAILED,
            "no chain vkSetDeviceLoaderData captured",
        ));
    };

    let families = pd_queue_family_props(physical_device)?;
    let mem_props = pd_mem_props(physical_device)?;
    let create_infos = unsafe {
        std::slice::from_raw_parts(
            info.p_queue_create_infos,
            info.queue_create_info_count as usize,
        )
    };
    let graphics_family = find_graphics_family(&families, create_infos).ok_or_else(|| {
        VulkanError::new(
            vk::Result::ERROR_INITIALIZATION_FAILED,
            "No suitable graphics queue found",
        )
    })?;

    let mut queue = vk::Queue::null();
    // vkGetDeviceQueue is a void command: the loader never returns an error,
    // so the only observable failure is a null queue handle.
    unsafe { get_device_queue(device, graphics_family, 0, &mut queue) };
    if queue == vk::Queue::null() {
        return Err(VulkanError::new(
            vk::Result::ERROR_INITIALIZATION_FAILED,
            "vkGetDeviceQueue returned a null graphics queue",
        ));
    }
    let res = unsafe { set_loader_data(device, queue.as_raw() as *mut std::ffi::c_void) };
    if res != vk::Result::SUCCESS {
        return Err(VulkanError::new(
            res,
            "Unable to set device loader data for graphics queue",
        ));
    }

    let dev_ctx = DevCtx {
        device,
        next,
        physical_device,
        graphics_queue: queue,
        graphics_family,
        pd_mem_props: mem_props,
        pacing,
    };
    insert_dev_ctx(raw, dev_ctx);
    log_info!("devctx: device {raw:#x} built (family {graphics_family})");
    log_debug!("devctx: {dev_ctx:?}");
    Ok(dev_ctx)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uuid_composes_vendor_and_device() {
        assert_eq!(
            device_uuid(0x1463, 0xABAC),
            (u64::from(0x1463_u32) << 32) | u64::from(0xABAC_u32)
        );
    }

    #[test]
    fn uuid_zero_is_zero() {
        assert_eq!(device_uuid(0, 0), 0);
    }

    #[test]
    fn engine_flow_scale_inverts_config() {
        // reference passes 1.0F / conf.flowScale to initialize
        assert!((engine_flow_scale(1.0) - 1.0).abs() < f32::EPSILON);
        assert!((engine_flow_scale(0.5) - 2.0).abs() < f32::EPSILON);
        assert!((engine_flow_scale(1.0_f32) * 0.25_f32 - 0.25_f32).abs() < f32::EPSILON);
    }

    #[test]
    fn engine_flow_scale_max_rangelimit_factor() {
        // 0.25 lowest allowed → 4x engine-side
        assert!((engine_flow_scale(0.25) - 4.0).abs() < f32::EPSILON);
    }

    fn fam(flags: u32) -> vk::QueueFamilyProperties {
        vk::QueueFamilyProperties {
            queue_flags: vk::QueueFlags::from_raw(flags),
            queue_count: 1,
            timestamp_valid_bits: 0,
            min_image_transfer_granularity: vk::Extent3D::default(),
        }
    }

    #[test]
    fn find_graphics_returns_first_enabled_graphics() {
        let families = [fam(0x2), fam(0x1 | 0x4)];
        let infos = [
            vk::DeviceQueueCreateInfo::default().queue_family_index(1),
            vk::DeviceQueueCreateInfo::default().queue_family_index(0),
        ];
        assert_eq!(find_graphics_family(&families, &infos), Some(1));
    }

    #[test]
    fn find_graphics_falls_back_to_graphics_family() {
        let families = [fam(0x1 | 0x4), fam(0x1 | 0x4)];
        let infos = [vk::DeviceQueueCreateInfo::default().queue_family_index(1)];
        assert_eq!(find_graphics_family(&families, &infos), Some(1));
    }

    #[test]
    fn find_graphics_none_when_only_compute() {
        let families = [fam(0x2)];
        let infos = [vk::DeviceQueueCreateInfo::default().queue_family_index(0)];
        assert_eq!(find_graphics_family(&families, &infos), None);
    }

    #[test]
    fn find_graphics_none_when_family_disabled() {
        let families = [fam(0x1 | 0x4), fam(0x2)];
        let infos = [vk::DeviceQueueCreateInfo::default().queue_family_index(5)];
        assert_eq!(find_graphics_family(&families, &infos), None);
    }

    #[test]
    fn image_count_adds_one_per_generated_frame() {
        assert_eq!(swapchain_image_count(3, 2, 0), 4);
        assert_eq!(swapchain_image_count(3, 4, 0), 6);
        assert_eq!(
            swapchain_image_count(3, 3, 1),
            6,
            "plus the graphics family"
        );
        assert_eq!(swapchain_image_count(u32::MAX, 4, 2), u32::MAX);
    }
}
