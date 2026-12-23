// Parts ported from lsfg-vk (MIT);
// see THIRD-PARTY-NOTICES.md.

use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use crate::layer;
use crate::{log_debug, log_error, log_info, log_trace, log_warn};
use ash::vk::{self, AllocationCallbacks, BaseInStructure, Handle};

use crate::swapctx::{PacedSwapchain, SwapState};

type PfnGipa = unsafe extern "system" fn(vk::Instance, *const c_char) -> *const std::ffi::c_void;
type PfnGdpa = unsafe extern "system" fn(vk::Device, *const c_char) -> *const std::ffi::c_void;
type PfnCreateInstance = unsafe extern "system" fn(
    *const vk::InstanceCreateInfo<'_>,
    *const AllocationCallbacks<'_>,
    *mut vk::Instance,
) -> vk::Result;
type PfnCreateDevice = unsafe extern "system" fn(
    vk::PhysicalDevice,
    *const vk::DeviceCreateInfo<'_>,
    *const AllocationCallbacks<'_>,
    *mut vk::Device,
) -> vk::Result;
type PfnCreateSwapchain = unsafe extern "system" fn(
    vk::Device,
    *const vk::SwapchainCreateInfoKHR<'_>,
    *const AllocationCallbacks<'_>,
    *mut vk::SwapchainKHR,
) -> vk::Result;
type PfnDestroySwapchain =
    unsafe extern "system" fn(vk::Device, vk::SwapchainKHR, *const AllocationCallbacks<'_>);
type PfnDestroyInstance = unsafe extern "system" fn(vk::Instance, *const AllocationCallbacks<'_>);
type PfnDestroyDevice = unsafe extern "system" fn(vk::Device, *const AllocationCallbacks<'_>);
type PfnQueuePresent =
    unsafe extern "system" fn(vk::Queue, *const vk::PresentInfoKHR<'_>) -> vk::Result;

#[derive(Clone, Copy)]
pub struct NextInstance {
    pub gipa:
        Option<unsafe extern "system" fn(vk::Instance, *const c_char) -> *const std::ffi::c_void>,
    pub create_instance: Option<
        unsafe extern "system" fn(
            *const vk::InstanceCreateInfo<'_>,
            *const AllocationCallbacks<'_>,
            *mut vk::Instance,
        ) -> vk::Result,
    >,
    pub destroy_instance:
        Option<unsafe extern "system" fn(vk::Instance, *const AllocationCallbacks<'_>)>,
    pub create_device: Option<
        unsafe extern "system" fn(
            vk::PhysicalDevice,
            *const vk::DeviceCreateInfo<'_>,
            *const AllocationCallbacks<'_>,
            *mut vk::Device,
        ) -> vk::Result,
    >,
    pub get_pd_queue_props: Option<
        unsafe extern "system" fn(vk::PhysicalDevice, *mut u32, *mut vk::QueueFamilyProperties),
    >,
    pub get_pd_mem_props: Option<
        unsafe extern "system" fn(vk::PhysicalDevice, *mut vk::PhysicalDeviceMemoryProperties),
    >,
    pub get_pd_props:
        Option<unsafe extern "system" fn(vk::PhysicalDevice, *mut vk::PhysicalDeviceProperties)>,
    pub get_pd_surface_caps: Option<
        unsafe extern "system" fn(
            vk::PhysicalDevice,
            vk::SurfaceKHR,
            *mut vk::SurfaceCapabilitiesKHR,
        ) -> vk::Result,
    >,
}

impl NextInstance {
    fn unresolved() -> Self {
        Self {
            gipa: None,
            create_instance: None,
            destroy_instance: None,
            create_device: None,
            get_pd_queue_props: None,
            get_pd_mem_props: None,
            get_pd_props: None,
            get_pd_surface_caps: None,
        }
    }
}

#[derive(Clone, Copy)]
pub struct NextDevice {
    pub gpa:
        Option<unsafe extern "system" fn(vk::Device, *const c_char) -> *const std::ffi::c_void>,
    pub create_swapchain: Option<
        unsafe extern "system" fn(
            vk::Device,
            *const vk::SwapchainCreateInfoKHR<'_>,
            *const AllocationCallbacks<'_>,
            *mut vk::SwapchainKHR,
        ) -> vk::Result,
    >,
    pub queue_present:
        Option<unsafe extern "system" fn(vk::Queue, *const vk::PresentInfoKHR<'_>) -> vk::Result>,
    pub destroy_swapchain: Option<
        unsafe extern "system" fn(vk::Device, vk::SwapchainKHR, *const AllocationCallbacks<'_>),
    >,
    pub get_swapchain_images: Option<
        unsafe extern "system" fn(
            vk::Device,
            vk::SwapchainKHR,
            *mut u32,
            *mut vk::Image,
        ) -> vk::Result,
    >,
    pub allocate_cmd: Option<
        unsafe extern "system" fn(
            vk::Device,
            *const vk::CommandBufferAllocateInfo<'_>,
            *mut vk::CommandBuffer,
        ) -> vk::Result,
    >,
    pub free_cmd: Option<
        unsafe extern "system" fn(vk::Device, vk::CommandPool, u32, *const vk::CommandBuffer),
    >,
    pub begin_cmd: Option<
        unsafe extern "system" fn(
            vk::CommandBuffer,
            *const vk::CommandBufferBeginInfo<'_>,
        ) -> vk::Result,
    >,
    pub end_cmd: Option<unsafe extern "system" fn(vk::CommandBuffer) -> vk::Result>,
    pub create_cmd_pool: Option<
        unsafe extern "system" fn(
            vk::Device,
            *const vk::CommandPoolCreateInfo<'_>,
            *const AllocationCallbacks<'_>,
            *mut vk::CommandPool,
        ) -> vk::Result,
    >,
    pub destroy_cmd_pool: Option<
        unsafe extern "system" fn(vk::Device, vk::CommandPool, *const AllocationCallbacks<'_>),
    >,
    pub create_image: Option<
        unsafe extern "system" fn(
            vk::Device,
            *const vk::ImageCreateInfo<'_>,
            *const AllocationCallbacks<'_>,
            *mut vk::Image,
        ) -> vk::Result,
    >,
    pub destroy_image:
        Option<unsafe extern "system" fn(vk::Device, vk::Image, *const AllocationCallbacks<'_>)>,
    pub image_mem_reqs:
        Option<unsafe extern "system" fn(vk::Device, vk::Image, *mut vk::MemoryRequirements)>,
    pub bind_image_mem: Option<
        unsafe extern "system" fn(
            vk::Device,
            vk::Image,
            vk::DeviceMemory,
            vk::DeviceSize,
        ) -> vk::Result,
    >,
    pub allocate_memory: Option<
        unsafe extern "system" fn(
            vk::Device,
            *const vk::MemoryAllocateInfo<'_>,
            *const AllocationCallbacks<'_>,
            *mut vk::DeviceMemory,
        ) -> vk::Result,
    >,
    pub free_memory: Option<
        unsafe extern "system" fn(vk::Device, vk::DeviceMemory, *const AllocationCallbacks<'_>),
    >,
    pub get_memory_fd: Option<
        unsafe extern "system" fn(
            vk::Device,
            *const vk::MemoryGetFdInfoKHR<'_>,
            *mut std::ffi::c_int,
        ) -> vk::Result,
    >,
    pub create_semaphore: Option<
        unsafe extern "system" fn(
            vk::Device,
            *const vk::SemaphoreCreateInfo<'_>,
            *const AllocationCallbacks<'_>,
            *mut vk::Semaphore,
        ) -> vk::Result,
    >,
    pub destroy_semaphore: Option<
        unsafe extern "system" fn(vk::Device, vk::Semaphore, *const AllocationCallbacks<'_>),
    >,
    pub get_semaphore_fd: Option<
        unsafe extern "system" fn(
            vk::Device,
            *const vk::SemaphoreGetFdInfoKHR<'_>,
            *mut std::ffi::c_int,
        ) -> vk::Result,
    >,
    pub get_device_queue: Option<unsafe extern "system" fn(vk::Device, u32, u32, *mut vk::Queue)>,
    pub queue_submit: Option<
        unsafe extern "system" fn(
            vk::Queue,
            u32,
            *const vk::SubmitInfo<'_>,
            vk::Fence,
        ) -> vk::Result,
    >,
    pub cmd_pipeline_barrier: Option<
        unsafe extern "system" fn(
            vk::CommandBuffer,
            vk::PipelineStageFlags,
            vk::PipelineStageFlags,
            vk::DependencyFlags,
            u32,
            *const vk::MemoryBarrier<'_>,
            u32,
            *const vk::BufferMemoryBarrier<'_>,
            u32,
            *const vk::ImageMemoryBarrier<'_>,
        ),
    >,
    pub cmd_blit_image: Option<
        unsafe extern "system" fn(
            vk::CommandBuffer,
            vk::Image,
            vk::ImageLayout,
            vk::Image,
            vk::ImageLayout,
            u32,
            *const vk::ImageBlit,
            vk::Filter,
        ),
    >,
    pub acquire_next_image: Option<
        unsafe extern "system" fn(
            vk::Device,
            vk::SwapchainKHR,
            u64,
            vk::Semaphore,
            vk::Fence,
            *mut u32,
        ) -> vk::Result,
    >,
    pub device_wait_idle: Option<unsafe extern "system" fn(vk::Device) -> vk::Result>,
    pub destroy_device:
        Option<unsafe extern "system" fn(vk::Device, *const AllocationCallbacks<'_>)>,
    pub set_device_loader_data:
        Option<unsafe extern "system" fn(vk::Device, *mut std::ffi::c_void) -> vk::Result>,
    pub wait_for_present:
        Option<unsafe extern "system" fn(vk::Device, vk::SwapchainKHR, u64, u64) -> vk::Result>,
}

impl NextDevice {
    fn unresolved() -> Self {
        Self {
            gpa: None,
            create_swapchain: None,
            queue_present: None,
            destroy_swapchain: None,
            get_swapchain_images: None,
            allocate_cmd: None,
            free_cmd: None,
            begin_cmd: None,
            end_cmd: None,
            create_cmd_pool: None,
            destroy_cmd_pool: None,
            create_image: None,
            destroy_image: None,
            image_mem_reqs: None,
            bind_image_mem: None,
            allocate_memory: None,
            free_memory: None,
            get_memory_fd: None,
            create_semaphore: None,
            destroy_semaphore: None,
            get_semaphore_fd: None,
            get_device_queue: None,
            queue_submit: None,
            cmd_pipeline_barrier: None,
            cmd_blit_image: None,
            acquire_next_image: None,
            device_wait_idle: None,
            destroy_device: None,
            set_device_loader_data: None,
            wait_for_present: None,
        }
    }
}

#[derive(Clone, Copy)]
pub struct DevCtx {
    pub device: vk::Device,
    pub next: NextDevice,
    pub physical_device: vk::PhysicalDevice,
    pub graphics_queue: vk::Queue,
    pub graphics_family: u32,
    /// frozen physical-device memory properties (instance-level query, snapshotted
    /// at device-create time); used by the mini image allocator
    pub pd_mem_props: vk::PhysicalDeviceMemoryProperties,
    /// `VK_KHR_present_id`/`present_wait` and their features were enabled
    /// on this device by the layer, so its swapchains can pace presents
    pub pacing: bool,
}

impl std::fmt::Debug for DevCtx {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut ds = f.debug_struct("DevCtx");
        ds.field("device_raw", &self.device.as_raw())
            .field("physical_device_raw", &self.physical_device.as_raw())
            .field("graphics_family", &self.graphics_family)
            .field("graphics_queue_raw", &self.graphics_queue.as_raw())
            .field("pacing", &self.pacing);
        ds.finish()
    }
}

impl std::fmt::Debug for NextDevice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let fields = [
            ("gpa", self.gpa.is_some()),
            ("create_swapchain", self.create_swapchain.is_some()),
            ("queue_present", self.queue_present.is_some()),
            ("destroy_swapchain", self.destroy_swapchain.is_some()),
            ("get_swapchain_images", self.get_swapchain_images.is_some()),
            ("allocate_cmd", self.allocate_cmd.is_some()),
            ("free_cmd", self.free_cmd.is_some()),
            ("begin_cmd", self.begin_cmd.is_some()),
            ("end_cmd", self.end_cmd.is_some()),
            ("create_cmd_pool", self.create_cmd_pool.is_some()),
            ("destroy_cmd_pool", self.destroy_cmd_pool.is_some()),
            ("create_image", self.create_image.is_some()),
            ("destroy_image", self.destroy_image.is_some()),
            ("image_mem_reqs", self.image_mem_reqs.is_some()),
            ("bind_image_mem", self.bind_image_mem.is_some()),
            ("allocate_memory", self.allocate_memory.is_some()),
            ("free_memory", self.free_memory.is_some()),
            ("get_memory_fd", self.get_memory_fd.is_some()),
            ("create_semaphore", self.create_semaphore.is_some()),
            ("destroy_semaphore", self.destroy_semaphore.is_some()),
            ("get_semaphore_fd", self.get_semaphore_fd.is_some()),
            ("get_device_queue", self.get_device_queue.is_some()),
            ("queue_submit", self.queue_submit.is_some()),
            ("cmd_pipeline_barrier", self.cmd_pipeline_barrier.is_some()),
            ("cmd_blit_image", self.cmd_blit_image.is_some()),
            ("acquire_next_image", self.acquire_next_image.is_some()),
            ("device_wait_idle", self.device_wait_idle.is_some()),
            (
                "set_device_loader_data",
                self.set_device_loader_data.is_some(),
            ),
            ("wait_for_present", self.wait_for_present.is_some()),
        ];
        f.debug_struct("NextDevice")
            .field("resolved", &fields)
            .finish()
    }
}

fn dev_proc(gpa: PfnGdpa, device: vk::Device, name: &str) -> *const std::ffi::c_void {
    let cname = match CString::new(name) {
        Ok(c) => c,
        Err(_) => return std::ptr::null(),
    };
    let p = unsafe { gpa(device, cname.as_ptr()) };
    if p.is_null() {
        log_warn!("NextDevice: no function pointer for {name}");
    }
    p
}

/// True when `p` points into an executable memory mapping of this process
/// (per /proc/self/maps). Used to sanity-check captured loader callbacks;
/// unreadable maps means we cannot tell, so we assume the pointer is valid.
fn fn_ptr_mapped(p: *const ()) -> bool {
    if p.is_null() {
        return false;
    }
    let addr = p as usize;
    let Ok(maps) = std::fs::read_to_string("/proc/self/maps") else {
        return true;
    };
    for line in maps.lines() {
        let Some(sp) = line.find(' ') else {
            continue;
        };
        let range = &line[..sp];
        let Some((start, end)) = range.split_once('-') else {
            continue;
        };
        let (Ok(start), Ok(end)) = (
            usize::from_str_radix(start, 16),
            usize::from_str_radix(end, 16),
        ) else {
            continue;
        };
        if start <= addr && addr < end {
            let fields = line.split(' ').collect::<Vec<_>>();
            return fields.get(1).is_some_and(|perms| perms.contains('x'));
        }
    }
    false
}

impl NextDevice {
    /// Resolve the full next-layer device function table through the captured
    /// `vkGetDeviceProcAddress` for a device. Missing pointers stay `None`
    /// and every consumer must guard for them.
    pub fn resolve_all(device: vk::Device, gpa: PfnGdpa) -> NextDevice {
        // Seed from the already-captured table (registered during vkCreateDevice)
        // so values that only exist in the pNext chain survive: the loader returns
        // NULL for "vkSetDeviceLoaderData" via vkGetDeviceProcAddress — that
        // function pointer is only handed out through the VK_LOADER_DATA_CALLBACK
        // node — and a fresh GPA lookup here would destroy the capture.
        let mut next = crate::hooks::lock_tracked(device_map(), "NEXT_DEVICE")
            .get(&(device.as_raw() as isize))
            .copied()
            .unwrap_or_else(NextDevice::unresolved);
        macro_rules! f {
            ($field:ident, $name:literal) => {
                let p = dev_proc(gpa, device, $name);
                next.$field = if p.is_null() {
                    None
                } else {
                    Some(unsafe { std::mem::transmute_copy::<*const std::ffi::c_void, _>(&p) })
                };
            };
        }
        f! { gpa, "vkGetDeviceProcAddr" }
        f! { create_swapchain, "vkCreateSwapchainKHR" }
        f! { queue_present, "vkQueuePresentKHR" }
        f! { destroy_swapchain, "vkDestroySwapchainKHR" }
        f! { get_swapchain_images, "vkGetSwapchainImagesKHR" }
        f! { allocate_cmd, "vkAllocateCommandBuffers" }
        f! { free_cmd, "vkFreeCommandBuffers" }
        f! { begin_cmd, "vkBeginCommandBuffer" }
        f! { end_cmd, "vkEndCommandBuffer" }
        f! { create_cmd_pool, "vkCreateCommandPool" }
        f! { destroy_cmd_pool, "vkDestroyCommandPool" }
        f! { create_image, "vkCreateImage" }
        f! { destroy_image, "vkDestroyImage" }
        f! { image_mem_reqs, "vkGetImageMemoryRequirements" }
        f! { bind_image_mem, "vkBindImageMemory" }
        f! { allocate_memory, "vkAllocateMemory" }
        f! { free_memory, "vkFreeMemory" }
        f! { get_memory_fd, "vkGetMemoryFdKHR" }
        f! { create_semaphore, "vkCreateSemaphore" }
        f! { destroy_semaphore, "vkDestroySemaphore" }
        f! { get_semaphore_fd, "vkGetSemaphoreFdKHR" }
        f! { get_device_queue, "vkGetDeviceQueue" }
        f! { queue_submit, "vkQueueSubmit" }
        f! { cmd_pipeline_barrier, "vkCmdPipelineBarrier" }
        f! { cmd_blit_image, "vkCmdBlitImage" }
        f! { acquire_next_image, "vkAcquireNextImageKHR" }
        f! { device_wait_idle, "vkDeviceWaitIdle" }
        // SetDeviceLoaderData is captured from the pNext VK_LOADER_DATA_CALLBACK
        // node (see capture_device_link); seeds via device_map above. Never
        // overwrite an existing capture — GPA lookup for this name returns NULL.
        // Validate the capture: a pointer that is not in an executable mapping
        // cannot be called (e.g. a malformed or corrupted chain); fall back to
        // the GPA path instead of risking an unmapped-call crash.
        if next
            .set_device_loader_data
            .is_none_or(|f| !fn_ptr_mapped(f as *const ()))
        {
            next.set_device_loader_data = None;
            f! { set_device_loader_data, "vkSetDeviceLoaderData" }
        }
        next
    }

    /// Resolve the present pacing entry point. Only for a device that
    /// enabled `VK_KHR_present_wait`: elsewhere it is legitimately absent,
    /// and the lookup would warn about it.
    pub fn resolve_pacing(&mut self, device: vk::Device, gpa: PfnGdpa) {
        self.wait_for_present = resolve_device_fn(gpa, device, "vkWaitForPresentKHR");
    }
}

#[derive(Clone, Copy)]
pub struct SwapchainCtx {
    pub device: isize,
    pub image_count: u32,
    pub width: u32,
    pub height: u32,
}

/// Registry entry per live swapchain (reference trio of maps folded together):
/// owning device, enforced present mode, the engine-backed context (or `None`
/// while degraded or with a multiplier of 1), the present pacing of a
/// multiplier-1 swapchain (which has no context), and the per-swapchain
/// failure ladder state.
#[derive(Clone)]
pub struct SwapStates {
    pub device: isize,
    pub present_mode: vk::PresentModeKHR,
    pub ctx: Option<Arc<Mutex<SwapState>>>,
    pub paced: Option<Arc<Mutex<PacedSwapchain>>>,
    pub consecutive_failures: u32,
    pub passthrough: bool,
}

pub static SWAP_STATES: OnceLock<Mutex<HashMap<isize, SwapStates>>> = OnceLock::new();

pub static GLOBAL_CHAIN_QUEUE_PRESENT: OnceLock<usize> = OnceLock::new();

pub fn swap_states_map() -> &'static Mutex<HashMap<isize, SwapStates>> {
    SWAP_STATES.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Latch the chain `vkQueuePresentKHR` for queue-domain fallback paths where
/// the owning device is unknown. Latched from the first successfully built
/// DevCtx.
pub fn set_chain_queue_present(
    f: Option<unsafe extern "system" fn(vk::Queue, *const vk::PresentInfoKHR<'_>) -> vk::Result>,
) {
    if let Some(f) = f {
        let _ = GLOBAL_CHAIN_QUEUE_PRESENT.set(f as usize);
    }
}

fn chain_queue_present() -> Option<PfnQueuePresent> {
    let addr = GLOBAL_CHAIN_QUEUE_PRESENT.get().copied().unwrap_or(0);
    if addr == 0 {
        return None;
    }
    Some(unsafe {
        std::mem::transmute::<
            usize,
            unsafe extern "system" fn(vk::Queue, *const vk::PresentInfoKHR<'_>) -> vk::Result,
        >(addr)
    })
}

pub fn insert_swap_states(raw: isize, states: SwapStates) {
    let mut guard = swap_states_map().lock().unwrap_or_else(|p| p.into_inner());
    if guard.insert(raw, states).is_some() {
        log_warn!("swapchain states {raw:#x} replaced");
    }
}

pub fn remove_swap_states(raw: isize) -> Option<SwapStates> {
    let mut guard = swap_states_map().lock().unwrap_or_else(|p| p.into_inner());
    guard.remove(&raw)
}

/// Evict every registry entry whose owning device is `raw`, deleting each
/// engine context first (reference device-destroy order).
fn evict_swap_states_for_device(raw: isize) {
    let owned: Vec<isize> = {
        let guard = swap_states_map().lock().unwrap_or_else(|p| p.into_inner());
        guard
            .iter()
            .filter(|(swap_raw, s)| s.device == raw && **swap_raw != 0)
            .map(|(swap_raw, _)| *swap_raw)
            .collect()
    };
    for key in owned {
        retire_swapstates(key);
    }
}

/// Remove one swapchain's registry entry and delete its engine context
/// (rate-limited swallow with a log; never prevents the chain destroy).
fn retire_swapstates(raw: isize) {
    let Some(states) = remove_swap_states(raw) else {
        return;
    };
    // Wait for device idle BEFORE the engine-context delete and the Arc drops
    // (the SwapState teardown frees mini command buffers/semaphores/pool that
    // the last present may still have queued on this device). One wait for
    // the whole entry, keyed on the owning device.
    if let Some(ctx) = &states.ctx {
        let dev = ctx.lock().unwrap_or_else(|p| p.into_inner()).dev_ctx();
        if let Err(e) = crate::swapctx::wait_device_idle(&dev)
            && rate_limit("hooks.teardown_wait_idle", 10)
        {
            log_warn!(
                "swapchain {:#x}: teardown device-idle wait failed: {e}",
                raw as usize
            );
        }
    }
    if let Some(ctx) = states.ctx {
        let ctx_id = {
            let guard = ctx.lock().unwrap_or_else(|p| p.into_inner());
            guard.ctx_id()
        };
        match crate::fgi::delete_context(ctx_id) {
            Ok(()) => log_debug!("swapchain {:#x}: engine ctx {ctx_id} deleted", raw as usize),
            Err(e) => {
                if rate_limit("hooks.delete_ctx", 10) {
                    log_warn!("swapchain {:#x}: delete_context failed: {e}", raw as usize);
                }
            }
        }
    }
    log_debug!("swapchain {:#x} registry evicted", raw as usize);
}

/// Chained-through call for a present: per-device registry entry first
/// (`NextDevice.queue_present` for the swapchain's owning device), then the
/// process-global latch as fallback, which is set from the first built DevCtx.
fn passthrough_queue_present(
    queue: vk::Queue,
    p_present_info: *const vk::PresentInfoKHR<'_>,
    device_raw: Option<isize>,
) -> vk::Result {
    let chain = device_raw.and_then(|d| {
        crate::hooks::lock_tracked(device_map(), "NEXT_DEVICE")
            .get(&d)
            .and_then(|n| n.queue_present)
    });
    let Some(chain) = chain.or_else(chain_queue_present) else {
        if rate_limit("hooks.no_chainpresent", 5) {
            log_error!("no chain vkQueuePresentKHR available; dropping present");
        }
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    unsafe { chain(queue, p_present_info) }
}

fn chain_create_swapchain(device: vk::Device) -> Option<PfnCreateSwapchain> {
    let raw = device.as_raw() as isize;
    let via_table = crate::hooks::lock_tracked(device_map(), "NEXT_DEVICE")
        .get(&raw)
        .and_then(|n| n.create_swapchain);
    via_table
        .or_else(|| resolve_destroy_via_gpa::<PfnCreateSwapchain>(device, "vkCreateSwapchainKHR"))
}

/// Tags of every tracked lock currently held, across threads and nesting
/// (a single slot was cleared by the first release, losing locks still
/// held, and overwritten by a second holder).
static HELD_NOW: std::sync::Mutex<Vec<&'static str>> = std::sync::Mutex::new(Vec::new());

pub(crate) struct TrackedGuard<T: 'static>(std::sync::MutexGuard<'static, T>, &'static str);

impl<T: 'static> Drop for TrackedGuard<T> {
    fn drop(&mut self) {
        if let Ok(mut held) = HELD_NOW.lock()
            && let Some(i) = held.iter().position(|t| *t == self.1)
        {
            held.swap_remove(i);
        }
        crate::log_trace!("locks: released {}", self.1);
    }
}

impl<T: 'static> std::ops::Deref for TrackedGuard<T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.0
    }
}

impl<T: 'static> std::ops::DerefMut for TrackedGuard<T> {
    fn deref_mut(&mut self) -> &mut T {
        &mut self.0
    }
}

pub(crate) fn lock_tracked<T: 'static>(m: &'static Mutex<T>, tag: &'static str) -> TrackedGuard<T> {
    let g = match m.try_lock() {
        Ok(g) => g,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => {
            let holder = HELD_NOW
                .lock()
                .map(|h| format!("{:?}", *h))
                .unwrap_or_else(|_| "(held-now lock poisoned)".to_string());
            crate::log_error!("locks: waiting on {tag}; held by {holder}");
            m.lock().unwrap_or_else(|p| p.into_inner())
        }
    };
    if let Ok(mut held) = HELD_NOW.lock() {
        held.push(tag);
    }
    TrackedGuard(g, tag)
}

pub static GLOBAL_NEXT_GIPA: OnceLock<usize> = OnceLock::new();
pub static GLOBAL_NEXT_GDPA: OnceLock<usize> = OnceLock::new();
pub static GLOBAL_NEXT_CREATE_DEVICE: OnceLock<usize> = OnceLock::new();
pub static NEXT_INSTANCE: OnceLock<Mutex<HashMap<isize, NextInstance>>> = OnceLock::new();
pub static NEXT_DEVICE: OnceLock<Mutex<HashMap<isize, NextDevice>>> = OnceLock::new();
pub static DEV_CTX: OnceLock<Mutex<HashMap<isize, DevCtx>>> = OnceLock::new();
pub static SWAPCHAIN_CTX: OnceLock<Mutex<HashMap<isize, SwapchainCtx>>> = OnceLock::new();

fn instance_map() -> &'static Mutex<HashMap<isize, NextInstance>> {
    NEXT_INSTANCE.get_or_init(|| Mutex::new(HashMap::new()))
}

pub fn device_map() -> &'static Mutex<HashMap<isize, NextDevice>> {
    NEXT_DEVICE.get_or_init(|| Mutex::new(HashMap::new()))
}

pub fn dev_ctx_map() -> &'static Mutex<HashMap<isize, DevCtx>> {
    DEV_CTX.get_or_init(|| Mutex::new(HashMap::new()))
}

pub fn swapchain_ctx_map() -> &'static Mutex<HashMap<isize, SwapchainCtx>> {
    SWAPCHAIN_CTX.get_or_init(|| Mutex::new(HashMap::new()))
}

pub struct RateLimiter {
    seen: HashMap<&'static str, u32>,
}

static LIMITER: OnceLock<Mutex<RateLimiter>> = OnceLock::new();

fn limiter() -> &'static Mutex<RateLimiter> {
    LIMITER.get_or_init(|| {
        Mutex::new(RateLimiter {
            seen: HashMap::new(),
        })
    })
}

/// Sampled log gate for repeating failures: fire on the 1st occurrence and
/// again on every `every`-th occurrence thereafter; a success resets the
/// counter so the next failure burst starts logging fresh.
pub fn rate_limit(name: &'static str, every: u32) -> bool {
    let mut guard = match limiter().lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    let count = guard
        .seen
        .entry(name)
        .and_modify(|c| *c = c.wrapping_add(1))
        .or_insert(0);
    let n = *count;
    n == 0 || n % every == 0
}

/// Success-path companion of `rate_limit`: zero the counter for `name`, so
/// the next failure burst starts counting fresh.
pub fn rate_limit_success(name: &'static str) {
    let mut guard = match limiter().lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    guard.seen.remove(name);
}

pub fn instance_fn(name: &str) -> Option<usize> {
    match name {
        "vkGetInstanceProcAddr" => Some(layer::layer_vkGetInstanceProcAddr as PfnGipa as usize),
        "vkGetDeviceProcAddr" => Some(layer::layer_vkGetDeviceProcAddr as PfnGdpa as usize),
        "vkCreateInstance" => Some(hook_vkCreateInstance_inner as PfnCreateInstance as usize),
        "vkCreateDevice" => Some(hook_vkCreateDevice_inner as PfnCreateDevice as usize),
        "vkDestroyInstance" => Some(hook_vkDestroyInstance_inner as PfnDestroyInstance as usize),
        _ => None,
    }
}

pub fn device_fn(name: &str) -> Option<usize> {
    if !layer::read().enabled || env_disabled() {
        return None;
    }
    match name {
        "vkCreateSwapchainKHR" => {
            Some(hook_vkCreateSwapchainKHR_inner as PfnCreateSwapchain as usize)
        }
        "vkQueuePresentKHR" => Some(hook_vkQueuePresentKHR_inner as PfnQueuePresent as usize),
        "vkDestroySwapchainKHR" => {
            Some(hook_vkDestroySwapchainKHR_inner as PfnDestroySwapchain as usize)
        }
        _ => None,
    }
}

pub fn destroy_fn(name: &str) -> Option<usize> {
    match name {
        "vkDestroyDevice" => Some(hook_vkDestroyDevice_inner as PfnDestroyDevice as usize),
        _ => None,
    }
}

static ENGINE_INSTANCE_GUARD: AtomicBool = AtomicBool::new(false);

/// Re-entrancy guard: true while the fgi engine creates its private Vulkan
/// instance and device (see `EngineInstanceGuard`); every hook path then falls back to
/// passthrough. A user-set `VKFRAMEGEN_DISABLE=1` is already folded into
/// `Config::enabled`, so the hooks never read the environment per call
/// (reading it races with the guard's write on other threads).
pub fn env_disabled() -> bool {
    ENGINE_INSTANCE_GUARD.load(Ordering::Acquire)
}

/// Scope in which the engine creates its private instance and device. The
/// layer is loaded into them too when it is requested through the
/// environment (`VK_INSTANCE_LAYERS` applies to every instance), so while
/// this lives the hooks fall back to passthrough instead of re-entering the
/// engine. No environment write is needed: the guard is a flag.
pub struct EngineInstanceGuard;

impl EngineInstanceGuard {
    pub fn enter() -> Self {
        ENGINE_INSTANCE_GUARD.store(true, Ordering::Release);
        Self
    }
}

impl Drop for EngineInstanceGuard {
    fn drop(&mut self) {
        ENGINE_INSTANCE_GUARD.store(false, Ordering::Release);
    }
}

/// Display form of a queried name for the lookup logs.
fn lookup_name(name: *const c_char) -> String {
    if name.is_null() {
        "<null>".to_owned()
    } else {
        format!("{:?}", name_cstr(name))
    }
}

/// Resolves `name` through the next layer's GIPA captured for `raw`. A null
/// from that GIPA is the chain's answer (the command is not exposed) and is
/// returned as is; the global GIPA is only a fallback for an instance with
/// no captured entry.
#[allow(clippy::missing_safety_doc)]
pub unsafe fn next_gipa_for(raw: vk::Instance, name: *const c_char) -> usize {
    let key = raw.as_raw() as isize;
    let captured = crate::hooks::lock_tracked(instance_map(), "NEXT_INSTANCE")
        .get(&key)
        .and_then(|next| next.gipa);
    if let Some(gipa) = captured {
        let addr = unsafe { gipa(raw, name) } as usize;
        if addr == 0 {
            log_trace!(
                "instance {key:#x}: chain GIPA returned null for {}",
                lookup_name(name)
            );
        }
        return addr;
    }
    let global = GLOBAL_NEXT_GIPA.get().copied().unwrap_or(0);
    if global != 0 {
        let gipa = unsafe {
            std::mem::transmute::<
                usize,
                unsafe extern "system" fn(vk::Instance, *const c_char) -> *const std::ffi::c_void,
            >(global)
        };
        let addr = unsafe { gipa(raw, name) } as usize;
        if addr != 0 {
            log_debug!(
                "instance {key:#x}: no captured chain GIPA; {} resolved via global GIPA",
                lookup_name(name)
            );
            return addr;
        }
    }
    log_debug!(
        "next_gipa_for: no captured chain GIPA for instance {key:#x} and no global result for {}; returning null",
        lookup_name(name)
    );
    0
}

/// Resolves `name` through the next layer's GPA captured for `raw`. A null
/// from that GPA is the chain's answer (the command is not exposed) and is
/// returned as is; the global GPA is only a fallback for a device with no
/// captured entry.
#[allow(clippy::missing_safety_doc)]
pub unsafe fn next_gpa_for(raw: vk::Device, name: *const c_char) -> usize {
    let key = raw.as_raw() as isize;
    let captured = crate::hooks::lock_tracked(device_map(), "NEXT_DEVICE")
        .get(&key)
        .and_then(|next| next.gpa);
    if let Some(gpa) = captured {
        let addr = unsafe { gpa(raw, name) } as usize;
        if addr == 0 {
            log_trace!(
                "device {key:#x}: chain GPA returned null for {}",
                lookup_name(name)
            );
        }
        return addr;
    }
    let global = GLOBAL_NEXT_GDPA.get().copied().unwrap_or(0);
    if global != 0 {
        let gpa = unsafe {
            std::mem::transmute::<
                usize,
                unsafe extern "system" fn(vk::Device, *const c_char) -> *const std::ffi::c_void,
            >(global)
        };
        let addr = unsafe { gpa(raw, name) } as usize;
        if addr != 0 {
            log_debug!(
                "device {key:#x}: no captured chain GPA; {} resolved via global GPA",
                lookup_name(name)
            );
            return addr;
        }
    }
    log_debug!(
        "next_gpa_for: no captured chain GPA for device {key:#x} and no global result for {}; returning null",
        lookup_name(name)
    );
    0
}

pub fn register_instance(raw: isize, next: NextInstance) {
    let mut guard = instance_map().lock().unwrap_or_else(|p| p.into_inner());
    if guard.insert(raw, next).is_some() {
        log_warn!("instance {raw:#x} already registered; replacing captured next-pointer table");
    }
}

pub fn register_device(raw: isize, next: NextDevice) {
    let mut guard = device_map().lock().unwrap_or_else(|p| p.into_inner());
    if guard.insert(raw, next).is_some() {
        log_warn!("device {raw:#x} already registered; replacing captured next-pointer table");
    }
}

pub fn insert_dev_ctx(raw: isize, ctx: DevCtx) {
    let mut guard = dev_ctx_map().lock().unwrap_or_else(|p| p.into_inner());
    if guard.insert(raw, ctx).is_some() {
        log_warn!("device ctx {raw:#x} replaced");
    }
}

pub fn insert_swapchain_ctx(raw: isize, ctx: SwapchainCtx) {
    let mut guard = crate::hooks::lock_tracked(swapchain_ctx_map(), "SWAPCHAIN_CTX");
    if guard.insert(raw, ctx).is_some() {
        log_warn!("swapchain ctx {raw:#x} replaced");
    }
}

pub fn remove_dev_ctx(raw: isize) {
    let mut guard = dev_ctx_map().lock().unwrap_or_else(|p| p.into_inner());
    guard.remove(&raw);
}

pub fn remove_swapchain_ctx(raw: isize) {
    let mut guard = crate::hooks::lock_tracked(swapchain_ctx_map(), "SWAPCHAIN_CTX");
    guard.remove(&raw);
}

pub fn hook_table_len() -> usize {
    crate::hooks::lock_tracked(instance_map(), "NEXT_INSTANCE").len()
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RawLinkHeader {
    s_type: vk::StructureType,
    p_next: *const std::ffi::c_void,
    function: std::ffi::c_int,
    _pad: u32,
    u: *const std::ffi::c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RawInstanceLink {
    p_next: *const RawInstanceLink,
    pfn_next_gipa: *const std::ffi::c_void,
    pfn_next_gpda: *const std::ffi::c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RawDeviceLink {
    p_next: *const RawDeviceLink,
    pfn_next_gipa: *const std::ffi::c_void,
    pfn_next_gpa: *const std::ffi::c_void,
}

const VK_LAYER_LINK_INFO: std::ffi::c_int = 0;
const VK_LOADER_DATA_CALLBACK: std::ffi::c_int = 1;

/// Instance extensions we must request for the engine path (reference
/// `myvkCreateInstance` list): pd-props2 (graphics queue discovery) and the
/// external *capabilities* filters.
const INSTANCE_EXTS: &[*const c_char] = &[
    c"VK_KHR_get_physical_device_properties2".as_ptr(),
    c"VK_KHR_external_memory_capabilities".as_ptr(),
    c"VK_KHR_external_semaphore_capabilities".as_ptr(),
];

/// Device extensions we must request on the engine path (reference
/// `myvkCreateDevicePre` list): the fd/fence handoff machinery.
const DEVICE_EXTS: &[*const c_char] = &[
    c"VK_KHR_external_memory".as_ptr(),
    c"VK_KHR_external_memory_fd".as_ptr(),
    c"VK_KHR_external_semaphore".as_ptr(),
    c"VK_KHR_external_semaphore_fd".as_ptr(),
];

/// Extend an enabled-extension list with the required names, deduplicating by
/// byte content (reference `Utils::addExtensions`: an extension the app already
/// requested must not appear twice).
fn add_extensions(
    src: *const *const c_char,
    count: u32,
    required: &[*const c_char],
) -> Vec<*const c_char> {
    let mut exts: Vec<*const c_char> = if src.is_null() || count == 0 {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(src, count as usize) }.to_vec()
    };
    for &req in required {
        if !exts
            .iter()
            .any(|e| unsafe { CStr::from_ptr(*e) } == unsafe { CStr::from_ptr(req) })
        {
            exts.push(req);
        }
    }
    exts
}

/// Whether an enabled-extension list names `name`.
fn has_extension(src: *const *const c_char, count: u32, name: &CStr) -> bool {
    if src.is_null() || count == 0 {
        return false;
    }
    unsafe { std::slice::from_raw_parts(src, count as usize) }
        .iter()
        .any(|&e| unsafe { CStr::from_ptr(e) } == name)
}

/// Whether a pNext chain holds a structure of type `s_type`.
fn chain_has(p_next: *const std::ffi::c_void, s_type: vk::StructureType) -> bool {
    let mut node = p_next.cast::<BaseInStructure>();
    while !node.is_null() {
        let cur = unsafe { &*node };
        if cur.s_type == s_type {
            return true;
        }
        node = cur.p_next;
    }
    false
}

/// Whether the layer may enable present pacing on a device the app is
/// creating: the app presents (`VK_KHR_swapchain`), does not use present ids
/// itself (its ids and ours would share each swapchain's increasing
/// sequence), and the device supports it.
fn want_pacing(physical_device: vk::PhysicalDevice, info: &vk::DeviceCreateInfo<'_>) -> bool {
    let (names, count) = (
        info.pp_enabled_extension_names,
        info.enabled_extension_count,
    );
    if !has_extension(names, count, c"VK_KHR_swapchain") {
        return false;
    }
    let app_uses_present_ids = crate::devctx::PACING_EXTS
        .iter()
        .any(|n| has_extension(names, count, n))
        || chain_has(
            info.p_next,
            vk::StructureType::PHYSICAL_DEVICE_PRESENT_ID_FEATURES_KHR,
        )
        || chain_has(
            info.p_next,
            vk::StructureType::PHYSICAL_DEVICE_PRESENT_WAIT_FEATURES_KHR,
        );
    if app_uses_present_ids {
        log_info!("vkCreateDevice: app uses present ids itself; no present pacing");
        return false;
    }
    crate::devctx::pacing_supported(physical_device)
}

pub fn capture_instance_link(info: &vk::InstanceCreateInfo<'_>) -> Option<NextInstance> {
    let mut p = info.p_next.cast::<BaseInStructure>();
    while !p.is_null() {
        let node = unsafe { &*p };
        if node.s_type == vk::StructureType::LOADER_INSTANCE_CREATE_INFO {
            let hdr = unsafe { p.cast::<RawLinkHeader>().read() };
            if hdr.function == VK_LAYER_LINK_INFO {
                log_debug!(
                    "link node: s_type={} function={} u={:p}",
                    hdr.s_type.as_raw(),
                    hdr.function,
                    hdr.u
                );
                let link = hdr.u.cast::<RawInstanceLink>();
                if link.is_null() {
                    return None;
                }
                let raw = unsafe { &*link };
                let mp = p.cast::<RawLinkHeader>().cast_mut();
                unsafe { (*mp).u = raw.p_next.cast() };
                if raw.pfn_next_gipa.is_null() {
                    return Some(NextInstance::unresolved());
                }
                let gipa = unsafe {
                    std::mem::transmute::<
                        *const std::ffi::c_void,
                        unsafe extern "system" fn(
                            vk::Instance,
                            *const c_char,
                        )
                            -> *const std::ffi::c_void,
                    >(raw.pfn_next_gipa)
                };
                let _ = GLOBAL_NEXT_GIPA.set(gipa as usize);
                return Some(NextInstance {
                    gipa: Some(gipa),
                    ..NextInstance::unresolved()
                });
            }
        }
        p = node.p_next;
    }
    None
}

pub fn capture_device_link(info: &vk::DeviceCreateInfo<'_>) -> Option<NextDevice> {
    let mut p = info.p_next.cast::<BaseInStructure>();
    let mut next: Option<NextDevice> = None;
    let mut set_loader_data: Option<
        unsafe extern "system" fn(vk::Device, *mut std::ffi::c_void) -> vk::Result,
    > = None;
    while !p.is_null() {
        let node = unsafe { &*p };
        if node.s_type == vk::StructureType::LOADER_DEVICE_CREATE_INFO {
            let hdr = unsafe { p.cast::<RawLinkHeader>().read() };
            log_debug!(
                "capture_device_link: node s_type={} function={} u={:#x}",
                node.s_type.as_raw(),
                hdr.function,
                hdr.u as usize
            );
            if hdr.function == VK_LAYER_LINK_INFO {
                let link = hdr.u.cast::<RawDeviceLink>();
                if link.is_null() {
                    break;
                }
                let raw = unsafe { &*link };
                let mp = p.cast::<RawLinkHeader>().cast_mut();
                unsafe { (*mp).u = raw.p_next.cast() };
                if raw.pfn_next_gpa.is_null() {
                    next = Some(NextDevice::unresolved());
                } else {
                    let gpa = unsafe {
                        std::mem::transmute::<
                            *const std::ffi::c_void,
                            unsafe extern "system" fn(
                                vk::Device,
                                *const c_char,
                            )
                                -> *const std::ffi::c_void,
                        >(raw.pfn_next_gpa)
                    };
                    let _ = GLOBAL_NEXT_GDPA.set(gpa as usize);
                    next = Some(NextDevice {
                        gpa: Some(gpa),
                        ..NextDevice::unresolved()
                    });
                }
            } else if hdr.function == VK_LOADER_DATA_CALLBACK {
                // The union in VK_LAYER_DEVICE_CREATE_INFO(VK_LOADER_DATA_CALLBACK)
                // holds the pfnSetDeviceLoaderData pointer directly; it must not
                // be dereferenced (reference reader loads the member as-is).
                if !hdr.u.is_null() {
                    set_loader_data = Some(unsafe {
                        std::mem::transmute::<
                            *const std::ffi::c_void,
                            unsafe extern "system" fn(
                                vk::Device,
                                *mut std::ffi::c_void,
                            ) -> vk::Result,
                        >(hdr.u)
                    });
                }
            }
            if next.is_some() && set_loader_data.is_some() {
                break;
            }
        }
        p = node.p_next;
    }
    match (next, set_loader_data) {
        (Some(mut n), Some(f)) => {
            n.set_device_loader_data = Some(f);
            Some(n)
        }
        (Some(n), None) => Some(n),
        (None, _) => None,
    }
}

#[allow(non_snake_case)]
extern "system" fn hook_vkCreateInstance_inner(
    p_create_info: *const vk::InstanceCreateInfo<'_>,
    p_allocator: *const AllocationCallbacks<'_>,
    p_instance: *mut vk::Instance,
) -> vk::Result {
    let body = || unsafe { hook_vkCreateInstance_body(p_create_info, p_allocator, p_instance) };
    match std::panic::catch_unwind(body) {
        Ok(res) => res,
        Err(_) => {
            log_error!("panic in hook_vkCreateInstance; returning ERROR_INITIALIZATION_FAILED");
            vk::Result::ERROR_INITIALIZATION_FAILED
        }
    }
}

#[allow(non_snake_case)]
#[allow(clippy::missing_safety_doc)]
pub unsafe fn hook_vkCreateInstance_body(
    p_create_info: *const vk::InstanceCreateInfo<'_>,
    p_allocator: *const AllocationCallbacks<'_>,
    p_instance: *mut vk::Instance,
) -> vk::Result {
    let info = unsafe { &*p_create_info };
    let next = match capture_instance_link(info) {
        Some(next) => next,
        None => {
            log_error!("vkCreateInstance: no VK_LAYER_LINK_INFO found in pNext chain");
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
    };
    let gipa = match next.gipa {
        Some(f) => f,
        None => {
            log_error!("vkCreateInstance: next chain GIPA pointer missing");
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
    };
    let create_next = resolve_instance_fn::<PfnCreateInstance>(
        gipa,
        vk::Instance::from_raw(0),
        "vkCreateInstance",
    );
    let create_next = match create_next {
        Some(f) => f,
        None => {
            log_error!("vkCreateInstance: chain could not supply vkCreateInstance");
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
    };

    // Active path: request the instance extensions the engine needs
    // (reference `myvkCreateInstance`); the MESA present-mode override is
    // cleared once at config load (reference ctor), not per instance.
    // Inert: forward the app's create info untouched.
    let enabled = layer::read().enabled;
    let active = enabled && !env_disabled();
    let ext_buf: Vec<*const c_char>;
    let mut modified_info: vk::InstanceCreateInfo<'_> = unsafe { *p_create_info };
    // the engine's own instance (guard) is forwarded untouched too
    let info_to_use: *const vk::InstanceCreateInfo<'_> = if active {
        ext_buf = add_extensions(
            info.pp_enabled_extension_names,
            info.enabled_extension_count,
            INSTANCE_EXTS,
        );
        let before = modified_info.enabled_extension_count;
        modified_info.enabled_extension_count = ext_buf.len() as u32;
        modified_info.pp_enabled_extension_names = ext_buf.as_ptr();
        let added = ext_buf.len() as u32 - before;
        if added > 0 {
            log_info!("vkCreateInstance: added {added} instance extension(s)");
        }
        &modified_info
    } else {
        p_create_info
    };

    let res = unsafe { create_next(info_to_use, p_allocator, p_instance) };
    if res == vk::Result::ERROR_EXTENSION_NOT_PRESENT {
        log_error!(
            "vkCreateInstance: required Vulkan instance extensions are not present; \
             GPU driver is not supported"
        );
    }
    if res == vk::Result::SUCCESS && !p_instance.is_null() {
        let instance = unsafe { *p_instance };
        let raw = instance.as_raw();
        let mut table = next;
        table.create_instance = Some(create_next);
        table.destroy_instance =
            resolve_instance_fn::<PfnDestroyInstance>(gipa, instance, "vkDestroyInstance");
        let create_device_next =
            resolve_instance_fn::<PfnCreateDevice>(gipa, instance, "vkCreateDevice");
        table.create_device = create_device_next;
        if let Some(f) = create_device_next {
            let _ = GLOBAL_NEXT_CREATE_DEVICE.set(
                f as unsafe extern "system" fn(
                    vk::PhysicalDevice,
                    *const vk::DeviceCreateInfo<'_>,
                    *const AllocationCallbacks<'_>,
                    *mut vk::Device,
                ) -> vk::Result as usize,
            );
        }
        if active {
            log_info!("instance {raw:#x} created active");
        } else {
            log_info!("instance {raw:#x} created inert");
        }
        if active {
            unsafe { crate::devctx::capture_pd_fns(gipa as usize, instance) };
        }
        register_instance(raw as isize, table);
    }
    res
}

#[allow(non_snake_case)]
#[allow(dead_code)]
extern "system" fn hook_vkCreateDevice_inner(
    physical_device: vk::PhysicalDevice,
    p_create_info: *const vk::DeviceCreateInfo<'_>,
    p_allocator: *const AllocationCallbacks<'_>,
    p_device: *mut vk::Device,
) -> vk::Result {
    let body = || hook_vkCreateDevice_body(physical_device, p_create_info, p_allocator, p_device);
    match std::panic::catch_unwind(body) {
        Ok(res) => res,
        Err(_) => {
            log_error!("panic in hook_vkCreateDevice; returning ERROR_INITIALIZATION_FAILED");
            vk::Result::ERROR_INITIALIZATION_FAILED
        }
    }
}

#[allow(non_snake_case)]
#[allow(dead_code)]
fn hook_vkCreateDevice_body(
    physical_device: vk::PhysicalDevice,
    p_create_info: *const vk::DeviceCreateInfo<'_>,
    p_allocator: *const AllocationCallbacks<'_>,
    p_device: *mut vk::Device,
) -> vk::Result {
    let info = unsafe { &*p_create_info };
    let next = match capture_device_link(info) {
        Some(next) => next,
        None => {
            log_error!("vkCreateDevice: no VK_LAYER_LINK_INFO found in pNext chain");
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
    };
    let create_next = match global_next_create_device() {
        Some(f) => f,
        None => {
            log_error!("vkCreateDevice: chain could not supply vkCreateDevice");
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
    };
    let enabled = layer::read().enabled;
    let active = enabled && !env_disabled();
    let mut pacing = active && want_pacing(physical_device, info);

    // Active path: request the device extensions the engine needs (reference
    // `myvkCreateDevicePre`), deduplicated against the app's list, plus the
    // present pacing extensions and features when `pacing`. Inert: forward
    // the app's create info untouched.
    let mut ext_buf: Vec<*const c_char> = Vec::new();
    let mut pacing_wait = vk::PhysicalDevicePresentWaitFeaturesKHR::default().present_wait(true);
    let mut pacing_id = vk::PhysicalDevicePresentIdFeaturesKHR::default().present_id(true);
    let mut modified_info: vk::DeviceCreateInfo<'_> = unsafe { *p_create_info };
    let mut build_info = |pacing: bool| {
        let mut required = DEVICE_EXTS.to_vec();
        if pacing {
            required.extend(crate::devctx::PACING_EXTS.iter().map(|n| n.as_ptr()));
        }
        ext_buf = add_extensions(
            info.pp_enabled_extension_names,
            info.enabled_extension_count,
            &required,
        );
        modified_info = unsafe { *p_create_info };
        modified_info.enabled_extension_count = ext_buf.len() as u32;
        modified_info.pp_enabled_extension_names = ext_buf.as_ptr();
        if pacing {
            // prepend the feature structs (`want_pacing` checked the app
            // chains neither, so no sType appears twice)
            pacing_wait.p_next = info.p_next.cast_mut();
            pacing_id.p_next = (&raw mut pacing_wait).cast();
            modified_info.p_next = (&raw const pacing_id).cast();
        }
        let added = ext_buf.len() as u32 - info.enabled_extension_count;
        if added > 0 {
            log_info!("vkCreateDevice: added {added} device extension(s)");
        }
        &raw const modified_info
    };
    // the engine's own device (guard) is forwarded untouched too
    let info_to_use: *const vk::DeviceCreateInfo<'_> = if active {
        build_info(pacing)
    } else {
        p_create_info
    };

    let mut res = unsafe { create_next(physical_device, info_to_use, p_allocator, p_device) };
    if pacing
        && (res == vk::Result::ERROR_EXTENSION_NOT_PRESENT
            || res == vk::Result::ERROR_FEATURE_NOT_PRESENT)
    {
        log_warn!(
            "vkCreateDevice: creation with present pacing failed ({res:?}); retrying without"
        );
        pacing = false;
        let retry_info = build_info(false);
        res = unsafe { create_next(physical_device, retry_info, p_allocator, p_device) };
    }
    if res == vk::Result::ERROR_EXTENSION_NOT_PRESENT {
        log_error!(
            "vkCreateDevice: required Vulkan device extensions are not present; \
             GPU driver is not supported"
        );
    }
    if res == vk::Result::SUCCESS && !p_device.is_null() {
        let raw = unsafe { *p_device }.as_raw();
        let mut table = next;
        if let Some(gpa) = table.gpa {
            table.destroy_device =
                resolve_device_fn::<PfnDestroyDevice>(gpa, unsafe { *p_device }, "vkDestroyDevice");
        }
        register_device(raw as isize, table);
        if active {
            log_info!("device {raw:#x} created active");
        } else {
            log_info!("device {raw:#x} created inert");
        }
        if active {
            let device = unsafe { *p_device };
            if pacing {
                log_info!("vkCreateDevice: present pacing enabled for {raw:#x}");
            }
            if unsafe { crate::devctx::build_dev_ctx(device, physical_device, info, pacing) }
                .is_err()
            {
                log_error!(
                    "vkCreateDevice: devctx build failed for {raw:#x}; no framegen on this device"
                );
            }
        }
    }
    res
}

#[allow(dead_code)]
fn global_next_create_device() -> Option<PfnCreateDeviceNext> {
    if GLOBAL_NEXT_CREATE_DEVICE
        .get()
        .copied()
        .is_some_and(|addr| addr != 0)
    {
        return Some(unsafe {
            std::mem::transmute::<usize, PfnCreateDeviceNext>(
                GLOBAL_NEXT_CREATE_DEVICE.get().copied().unwrap(),
            )
        });
    }
    let gipa_addr = GLOBAL_NEXT_GIPA.get().copied().unwrap_or(0);
    if gipa_addr == 0 {
        return None;
    }
    let gipa: PfnGipa = unsafe {
        std::mem::transmute::<
            usize,
            unsafe extern "system" fn(vk::Instance, *const c_char) -> *const std::ffi::c_void,
        >(gipa_addr)
    };
    resolve_instance_fn::<PfnCreateDeviceNext>(gipa, vk::Instance::from_raw(0), "vkCreateDevice")
}

fn resolve_instance_fn<T: Copy>(gipa: PfnGipa, instance: vk::Instance, name: &str) -> Option<T> {
    let cname = std::ffi::CString::new(name).ok()?;
    let p = unsafe { gipa(instance, cname.as_ptr()) };
    if p.is_null() {
        log_warn!("no function pointer for {name}");
        None
    } else {
        Some(unsafe { std::mem::transmute_copy::<*const std::ffi::c_void, T>(&p) })
    }
}

#[allow(dead_code)]
fn resolve_device_fn<T: Copy>(gpa: PfnGdpa, device: vk::Device, name: &str) -> Option<T> {
    let cname = std::ffi::CString::new(name).ok()?;
    let p = unsafe { gpa(device, cname.as_ptr()) };
    if p.is_null() {
        log_warn!("no function pointer for {name}");
        None
    } else {
        Some(unsafe { std::mem::transmute_copy::<*const std::ffi::c_void, T>(&p) })
    }
}

#[allow(dead_code)]
type PfnCreateDeviceNext = unsafe extern "system" fn(
    vk::PhysicalDevice,
    *const vk::DeviceCreateInfo<'_>,
    *const AllocationCallbacks<'_>,
    *mut vk::Device,
) -> vk::Result;

#[allow(non_snake_case)]
extern "system" fn hook_vkCreateSwapchainKHR_inner(
    device: vk::Device,
    p_create_info: *const vk::SwapchainCreateInfoKHR<'_>,
    p_allocator: *const AllocationCallbacks<'_>,
    p_swapchain: *mut vk::SwapchainKHR,
) -> vk::Result {
    let body = || unsafe {
        hook_vkCreateSwapchainKHR_body(device, p_create_info, p_allocator, p_swapchain)
    };
    match std::panic::catch_unwind(body) {
        Ok(res) => res,
        Err(_) => {
            log_error!("panic in hook_vkCreateSwapchainKHR; returning ERROR_INITIALIZATION_FAILED");
            vk::Result::ERROR_INITIALIZATION_FAILED
        }
    }
}

#[allow(non_snake_case)]
#[allow(clippy::missing_safety_doc)]
pub unsafe fn hook_vkCreateSwapchainKHR_body(
    device: vk::Device,
    p_create_info: *const vk::SwapchainCreateInfoKHR<'_>,
    p_allocator: *const AllocationCallbacks<'_>,
    p_swapchain: *mut vk::SwapchainKHR,
) -> vk::Result {
    let cfg = layer::read();
    let active = cfg.enabled && !env_disabled() && crate::config::force_2x();
    let raw = device.as_raw() as isize;

    // Always need the chain create; without it we cannot forward at all.
    let Some(create_next) = chain_create_swapchain(device) else {
        log_error!("vkCreateSwapchainKHR: no chain vkCreateSwapchainKHR for device {raw:#x}");
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };

    // DevCtx from device creation; missing it means no framegen for this
    // device — chained create passthrough (rate-limited note).
    let dev = crate::hooks::lock_tracked(dev_ctx_map(), "DEV_CTX")
        .get(&raw)
        .copied();
    if !active || dev.is_none() {
        if active && dev.is_none() && rate_limit("swapchain.swapMap", 5) {
            log_warn!("vkCreateSwapchainKHR: no DevCtx for device {raw:#x}; passthrough create");
        }
        return unsafe { create_next(device, p_create_info, p_allocator, p_swapchain) };
    }
    let dev = dev.unwrap();
    log_debug!("vkCreateSwapchainKHR: device {raw:#x} active");

    // Adjust creation parameters (reference myvkCreateSwapchainKHR order):
    // mutable copy of the app info, all fields preserved otherwise.
    let settings = unsafe { *p_create_info };
    let mut create_info = settings;
    // multiplier 1: no frame generation, the swapchain is only paced; the
    // app's image count and usage stay as they are
    let framegen = cfg.multiplier >= 2;

    if framegen {
        // one more image per generated frame (+ graphics family index),
        // clamped to the surface maximum obtained through the chain
        let requested_count = create_info.min_image_count;
        create_info.min_image_count = crate::devctx::swapchain_image_count(
            requested_count,
            cfg.multiplier,
            dev.graphics_family,
        );
        if let Some(max_images) =
            crate::devctx::max_image_count(dev.physical_device, settings.surface)
            && create_info.min_image_count > max_images
        {
            create_info.min_image_count = max_images;
            if rate_limit("swapchain.swapCount", 10) {
                log_warn!(
                    "requested image count ({requested_count}) exceeds maximum allowed \
                     ({max_images}); continuing with maximum allowed image count. \
                     This might lead to performance degradation."
                );
            }
        }

        // allow copy operations on swapchain images (feed + blit-back)
        create_info.image_usage |= vk::ImageUsageFlags::TRANSFER_DST;
        create_info.image_usage |= vk::ImageUsageFlags::TRANSFER_SRC;
    }

    // performance-mode semantics: FIFO everywhere (with present pacing, it
    // is what limits the game to refresh / multiplier)
    create_info.present_mode = vk::PresentModeKHR::FIFO;

    // retire potential old swapchain BEFORE creating the new one
    if settings.old_swapchain.as_raw() != 0 {
        retire_swapstates(settings.old_swapchain.as_raw() as isize);
    }

    let res = unsafe { create_next(device, &create_info, p_allocator, p_swapchain) };
    if res != vk::Result::SUCCESS {
        // can't be caused by vkframegen (yet)
        return res;
    }
    if p_swapchain.is_null() || unsafe { *p_swapchain }.is_null() {
        log_error!("vkCreateSwapchainKHR: chain returned null swapchain handle with VK_SUCCESS");
        return vk::Result::SUCCESS;
    }
    let swapchain = unsafe { *p_swapchain };
    let sraw = swapchain.as_raw() as isize;

    if !framegen {
        insert_swap_states(
            sraw,
            SwapStates {
                device: raw,
                present_mode: vk::PresentModeKHR::FIFO,
                ctx: None,
                paced: Some(Arc::new(Mutex::new(PacedSwapchain::new(dev, swapchain)))),
                consecutive_failures: 0,
                passthrough: false,
            },
        );
        log_info!("swapchain {sraw:#x} created without frame generation (multiplier 1)");
        rate_limit_success("swapchain.swapMap");
        return vk::Result::SUCCESS;
    }

    // Context build guarded: on ANY failure the swapchain itself must still be
    // delivered to the app; it is simply registered degraded (passthrough
    // forever for that swapchain).
    let degraded_marker = |why: &str| {
        if rate_limit("swapchain.swapCtxCreate", 5) {
            log_error!("vkCreateSwapchainKHR: swapchain {sraw:#x} degraded (passthrough): {why}");
        }
        insert_swap_states(
            sraw,
            SwapStates {
                device: raw,
                present_mode: vk::PresentModeKHR::FIFO,
                ctx: None,
                paced: None,
                consecutive_failures: 0,
                passthrough: true,
            },
        );
        rate_limit_success("swapchain.swapMap");
        vk::Result::SUCCESS
    };

    // enqueue images through the chain
    let Some(get_images) = dev.next.get_swapchain_images else {
        return degraded_marker("no chain vkGetSwapchainImagesKHR");
    };
    let mut image_count: u32 = 0;
    let count_res =
        unsafe { get_images(device, swapchain, &mut image_count, std::ptr::null_mut()) };
    if count_res != vk::Result::SUCCESS || image_count == 0 {
        return degraded_marker(&format!(
            "swapchain image count query failed: {count_res:?} (count {image_count})"
        ));
    }
    let mut swapchain_images = vec![vk::Image::null(); image_count as usize];
    let data_res = unsafe {
        get_images(
            device,
            swapchain,
            &mut image_count,
            swapchain_images.as_mut_ptr(),
        )
    };
    if data_res != vk::Result::SUCCESS {
        return degraded_marker(&format!("swapchain image enumeration failed: {data_res:?}"));
    }
    if swapchain_images.iter().any(|img| img.is_null()) {
        return degraded_marker("some swapchain images are null");
    }

    // build the swapchain context (own catch: a panic here must not surface
    // as an app-visible error for a swapchain that was created fine)
    let build =
        || unsafe { SwapState::new(dev, swapchain, create_info.image_extent, swapchain_images) };
    let ctx = match std::panic::catch_unwind(build) {
        Ok(Ok(ctx)) => Some(ctx),
        Ok(Err(e)) => {
            // engine init failure already latched force_2x; mark swapchain only
            if rate_limit("swapchain.swapCtxCreate", 5) {
                log_error!("vkCreateSwapchainKHR: failed to build swapchain context: {e}");
            }
            None
        }
        Err(_) => {
            log_error!("panic in swapchain context build; swapchain degraded (passthrough)");
            None
        }
    };

    match ctx {
        Some(ctx) => {
            insert_swap_states(
                sraw,
                SwapStates {
                    device: raw,
                    present_mode: vk::PresentModeKHR::FIFO,
                    ctx: Some(ctx),
                    paced: None,
                    consecutive_failures: 0,
                    passthrough: false,
                },
            );
            log_info!(
                "swapchain context {} (using {image_count} images).",
                if settings.old_swapchain.as_raw() != 0 {
                    "recreated"
                } else {
                    "created"
                }
            );
            rate_limit_success("swapchain.swapMap");
        }
        None => {
            return degraded_marker("no engine context");
        }
    }
    vk::Result::SUCCESS
}

#[allow(non_snake_case)]
extern "system" fn hook_vkQueuePresentKHR_inner(
    queue: vk::Queue,
    p_present_info: *const vk::PresentInfoKHR<'_>,
) -> vk::Result {
    let body = || unsafe { hook_vkQueuePresentKHR_body(queue, p_present_info) };
    match std::panic::catch_unwind(body) {
        Ok(res) => res,
        Err(_) => {
            log_error!("panic in hook_vkQueuePresentKHR; returning ERROR_INITIALIZATION_FAILED");
            vk::Result::ERROR_INITIALIZATION_FAILED
        }
    }
}

#[allow(non_snake_case)]
#[allow(clippy::missing_safety_doc)]
pub unsafe fn hook_vkQueuePresentKHR_body(
    queue: vk::Queue,
    p_present_info: *const vk::PresentInfoKHR<'_>,
) -> vk::Result {
    // Re-entrancy / inert gates: during engine creation (guard) and when the
    // layer is inert the present must simply go through the chain.
    let info = unsafe { &*p_present_info };
    if !layer::read().enabled || env_disabled() {
        return passthrough_queue_present(queue, p_present_info, None);
    }
    let sraw = if info.swapchain_count > 0 && !info.p_swapchains.is_null() {
        unsafe { std::slice::from_raw_parts(info.p_swapchains, 1)[0].as_raw() as isize }
    } else {
        0
    };
    if sraw == 0 {
        log_warn!("vkQueuePresentKHR: no swapchain targets; chained passthrough");
        return passthrough_queue_present(queue, p_present_info, None);
    }

    // Registry entry for the swapchain; on miss the swapchain is unknown
    // (never created/enumerated here) — chained passthrough.
    let Some(states) = swap_states_for(sraw) else {
        if rate_limit("swapchain.swapMap", 5) {
            log_warn!("vkQueuePresentKHR: swapchain {sraw:#x} not found in map; passthrough");
        }
        return passthrough_queue_present(queue, p_present_info, None);
    };
    // multiplier 1: the app's own present, FIFO and paced, no framegen
    if let Some(paced) = &states.paced {
        unsafe { force_fifo_present_modes(info.p_next) };
        let mut guard = paced.lock().unwrap_or_else(|p| p.into_inner());
        return unsafe { guard.present(queue, info) };
    }
    let Some(ctx) = states.ctx else {
        // degraded at create time: permanent passthrough for this swapchain
        return passthrough_queue_present(queue, p_present_info, Some(states.device));
    };

    // Enforce present mode in the app's pNext chain BEFORE handing control
    // onwards: every VkSwapchainPresentModeInfoEXT entry is forced to FIFO
    // (the mode we created the swapchain with; protocol-exact rewrite).
    unsafe { force_fifo_present_modes(info.p_next) };

    // Process-level or per-swapchain degradation: chained present.
    if states.passthrough || !crate::config::force_2x() {
        if states.passthrough && rate_limit("swapchain.degradedPresent", 5) {
            log_debug!("vkQueuePresentKHR: swapchain {sraw:#x} degraded; passthrough");
        }
        return passthrough_queue_present(queue, p_present_info, Some(states.device));
    }

    // The framegen present drives exactly one swapchain; the reference
    // presents only the first entry and silently drops the others, whose
    // images then never return to the app. Present several swapchains at
    // once through the chain instead, without framegen (the FIFO rewrite
    // above still applies; frame_idx and engine slots are left as they are).
    if info.swapchain_count != 1 {
        if rate_limit("swapchain.multiPresent", 5) {
            log_warn!(
                "vkQueuePresentKHR: {} swapchains in one present; framegen supports one, passthrough",
                info.swapchain_count
            );
        }
        return passthrough_queue_present(queue, p_present_info, Some(states.device));
    }

    // collect the app's wait semaphores (owned copy, reference protocol)
    if info.wait_semaphore_count > 0 && info.p_wait_semaphores.is_null() {
        log_error!("vkQueuePresentKHR: wait semaphores null-ptr with non-zero count");
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    let semaphores: Vec<vk::Semaphore> = unsafe {
        std::slice::from_raw_parts(info.p_wait_semaphores, info.wait_semaphore_count as usize)
    }
    .to_vec();
    if info.p_image_indices.is_null() {
        log_error!("vkQueuePresentKHR: null pImageIndices; cannot present");
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    let image_index = unsafe { *info.p_image_indices };

    // present the next frame(s)
    let mut guard = ctx.lock().unwrap_or_else(|p| p.into_inner());
    let present = unsafe { guard.present(info.p_next, queue, &semaphores, image_index) };
    drop(guard);

    let result = match present {
        Ok(res) => {
            if let Some(entry) =
                crate::hooks::lock_tracked(swap_states_map(), "SWAP_STATES").get_mut(&sraw)
            {
                entry.consecutive_failures = 0;
            }
            rate_limit_success("swapchain.swapPresent");
            res
        }
        Err(e) => {
            // Failure ladder (per-swapchain): count consecutive failures;
            // at >= 3 degrade this swapchain permanently and retire the
            // engine context. Reference never re-presents on failure, so no
            // chained fallback present here (re-presenting could double-wait
            // on app semaphores already consumed by the precopy submit).
            let mut degraded = false;
            {
                let mut guard = swap_states_map().lock().unwrap_or_else(|p| p.into_inner());
                if let Some(entry) = guard.get_mut(&sraw) {
                    entry.consecutive_failures += 1;
                    if entry.consecutive_failures >= 3 {
                        entry.passthrough = true;
                        degraded = true;
                    }
                }
            }
            if rate_limit("swapchain.swapPresent", 5) {
                log_error!(
                    "vkQueuePresentKHR: failed to present swapchain {sraw:#x} ({}): {e}",
                    if degraded {
                        ">= 3 consecutive failures, degrading permanently"
                    } else {
                        "failure recorded"
                    }
                );
            }
            if degraded {
                let dev = ctx.lock().unwrap_or_else(|p| p.into_inner()).dev_ctx();
                if let Err(e) = crate::swapctx::wait_device_idle(&dev)
                    && rate_limit("hooks.degrade_wait_idle", 10)
                {
                    log_warn!("vkQueuePresentKHR: degrade device-idle wait failed: {e}");
                }
                let ctx_id = ctx.lock().unwrap_or_else(|p| p.into_inner()).ctx_id();
                if let Err(del) = crate::fgi::delete_context(ctx_id) {
                    if rate_limit("hooks.delete_ctx", 10) {
                        log_warn!("vkQueuePresentKHR: delete_context failed: {del}");
                    }
                } else {
                    log_debug!("swapchain {sraw:#x}: engine ctx {ctx_id} deleted");
                }
                // keep the ctx slot but the passthrough flag above short-circuits
                let mut guard = swap_states_map().lock().unwrap_or_else(|p| p.into_inner());
                if let Some(entry) = guard.get_mut(&sraw) {
                    entry.ctx = None;
                }
            }
            translate_present_error(e)
        }
    };
    // our own chained presents carry no pResults, so report the outcome
    // for the app's (single) swapchain ourselves
    unsafe { report_present_result(info, result) }
}

/// Write `result` to the app's `pResults[0]` when it asked for per-swapchain
/// results (`pResults` is optional; only called for single-swapchain
/// presents).
///
/// # Safety
/// `info.p_results`, when non-null, must point to `swapchain_count` writable
/// results (Vulkan valid usage).
unsafe fn report_present_result(info: &vk::PresentInfoKHR<'_>, result: vk::Result) -> vk::Result {
    if !info.p_results.is_null() && info.swapchain_count > 0 {
        unsafe { *info.p_results = result };
    }
    result
}

/// Map a SwapState::present failure to an app-visible vk::Result: real Vulkan
/// results from the engine chain are forwarded verbatim; internal/unknown
/// errors surface as ERROR_INITIALIZATION_FAILED.
fn translate_present_error(e: crate::fgi::VulkanError) -> vk::Result {
    if e.result == vk::Result::ERROR_UNKNOWN {
        vk::Result::ERROR_INITIALIZATION_FAILED
    } else {
        e.result
    }
}

/// Force every `VkSwapchainPresentModeInfoEXT` node in a pNext chain to
/// declare FIFO for all its swapchain entries (reference myvkQueuePresentKHR
/// rewrite loop; const-cast write into the app-owned chain, protocol-exact).
unsafe fn force_fifo_present_modes(p_next: *const std::ffi::c_void) {
    let mut node = p_next.cast::<BaseInStructure>();
    while !node.is_null() {
        let cur = unsafe { &*node };
        if cur.s_type == vk::StructureType::SWAPCHAIN_PRESENT_MODE_INFO_EXT {
            let pm = node.cast::<vk::SwapchainPresentModeInfoEXT>();
            let (count, ptr) = unsafe {
                let s = &*pm;
                (
                    s.swapchain_count,
                    s.p_present_modes.cast_mut().cast::<vk::PresentModeKHR>(),
                )
            };
            if !ptr.is_null() {
                for i in 0..count as usize {
                    unsafe { *ptr.add(i) = vk::PresentModeKHR::FIFO };
                }
                log_trace!("present-mode info rewritten to FIFO ({} entries)", count);
            }
        }
        node = cur.p_next;
    }
}

/// Present-path lookup: clone of the registry entry under one lock.
fn swap_states_for(raw: isize) -> Option<SwapStates> {
    crate::hooks::lock_tracked(swap_states_map(), "SWAP_STATES")
        .get(&raw)
        .cloned()
}

#[allow(non_snake_case)]
extern "system" fn hook_vkDestroySwapchainKHR_inner(
    device: vk::Device,
    swapchain: vk::SwapchainKHR,
    p_allocator: *const AllocationCallbacks<'_>,
) {
    let body = || unsafe { hook_vkDestroySwapchainKHR_body(device, swapchain, p_allocator) };
    if std::panic::catch_unwind(body).is_err() {
        log_error!("panic in hook_vkDestroySwapchainKHR; registry may be stale");
    }
}

#[allow(non_snake_case)]
#[allow(clippy::missing_safety_doc)]
pub unsafe fn hook_vkDestroySwapchainKHR_body(
    device: vk::Device,
    swapchain: vk::SwapchainKHR,
    p_allocator: *const AllocationCallbacks<'_>,
) {
    // Wait for device idle BEFORE the eviction + chain destroy: our mini
    // command buffers/semaphores may still be queued on this device when the
    // last present's engine work is in flight.
    if swapchain.as_raw() != 0 {
        let dev = crate::hooks::lock_tracked(dev_ctx_map(), "DEV_CTX")
            .get(&(device.as_raw() as isize))
            .copied();
        let wait_err = dev
            .map(|d| crate::swapctx::wait_device_idle(&d))
            .unwrap_or(Ok(()));
        if let Err(e) = wait_err
            && rate_limit("hooks.destroy_wait_idle", 10)
        {
            log_warn!("vkDestroySwapchainKHR: pre-destroy device idle wait failed: {e}");
        }
        if dev.is_none() && rate_limit("hooks.destroy_no_wait_idle", 10) {
            log_warn!(
                "vkDestroySwapchainKHR: no DevCtx for device {:#x}; skipping pre-destroy idle wait",
                device.as_raw()
            );
        }
    }
    // Evict registry + engine context BEFORE the chain destroy (use-after-free
    // prevention order, reference myvkDestroySwapchainKHR).
    if swapchain.as_raw() != 0 {
        retire_swapstates(swapchain.as_raw() as isize);
    }
    let raw = device.as_raw() as isize;
    let table_next = crate::hooks::lock_tracked(device_map(), "NEXT_DEVICE")
        .get(&raw)
        .and_then(|n| n.destroy_swapchain);
    let destroy = table_next.or_else(|| {
        resolve_destroy_via_gpa::<PfnDestroySwapchain>(device, "vkDestroySwapchainKHR")
    });
    match destroy {
        Some(f) => unsafe { f(device, swapchain, p_allocator) },
        None => {
            log_error!(
                "vkDestroySwapchainKHR: no chain vkDestroySwapchainKHR for {raw:#x}; forwarding impossible"
            )
        }
    }
}

#[allow(non_snake_case)]
extern "system" fn hook_vkDestroyInstance_inner(
    instance: vk::Instance,
    p_allocator: *const AllocationCallbacks<'_>,
) {
    let body = || unsafe { hook_vkDestroyInstance_body(instance, p_allocator) };
    if std::panic::catch_unwind(body).is_err() {
        log_error!("panic in hook_vkDestroyInstance; instance destroy may be incomplete");
    }
}

#[allow(non_snake_case)]
#[allow(clippy::missing_safety_doc)]
pub unsafe fn hook_vkDestroyInstance_body(
    instance: vk::Instance,
    p_allocator: *const AllocationCallbacks<'_>,
) {
    let raw = instance.as_raw() as isize;
    let removed = {
        let mut guard = instance_map().lock().unwrap_or_else(|p| p.into_inner());
        guard.remove(&raw)
    };
    let destroy = match removed.and_then(|n| n.destroy_instance) {
        Some(f) => Some(f),
        None => {
            log_debug!(
                "vkDestroyInstance: no captured destroy for instance {raw:#x}; resolving via chain"
            );
            resolve_destroy_via_gipa::<PfnDestroyInstance>(instance, "vkDestroyInstance")
        }
    };
    if let Some(f) = destroy {
        unsafe { f(instance, p_allocator) };
        log_debug!("instance {raw:#x} destroyed; registry evicted");
    } else {
        log_error!(
            "vkDestroyInstance: no chain vkDestroyInstance for {raw:#x}; forwarding impossible"
        );
    }
}

#[allow(non_snake_case)]
extern "system" fn hook_vkDestroyDevice_inner(
    device: vk::Device,
    p_allocator: *const AllocationCallbacks<'_>,
) {
    let body = || unsafe { hook_vkDestroyDevice_body(device, p_allocator) };
    if std::panic::catch_unwind(body).is_err() {
        log_error!("panic in hook_vkDestroyDevice; device destroy may be incomplete");
    }
}

#[allow(non_snake_case)]
#[allow(clippy::missing_safety_doc)]
pub unsafe fn hook_vkDestroyDevice_body(
    device: vk::Device,
    p_allocator: *const AllocationCallbacks<'_>,
) {
    let raw = device.as_raw() as isize;
    let removed = {
        let mut guard = device_map().lock().unwrap_or_else(|p| p.into_inner());
        guard.remove(&raw)
    };
    remove_dev_ctx(raw);
    // Evict every swapchain context owned by this device (registry entries +
    // engine contexts) BEFORE chaining the destroy (use-after-free order).
    evict_swap_states_for_device(raw);
    remove_swapchain_ctx(raw);
    let destroy = match removed.and_then(|n| n.destroy_device) {
        Some(f) => Some(f),
        None => {
            log_debug!(
                "vkDestroyDevice: no captured destroy for device {raw:#x}; resolving via chain"
            );
            resolve_destroy_via_gpa::<PfnDestroyDevice>(device, "vkDestroyDevice")
        }
    };
    if let Some(f) = destroy {
        unsafe { f(device, p_allocator) };
        log_debug!("device {raw:#x} destroyed; registry evicted");
    } else {
        log_error!("vkDestroyDevice: no chain vkDestroyDevice for {raw:#x}; forwarding impossible");
    }
}

fn resolve_destroy_via_gipa<T: Copy>(instance: vk::Instance, name: &str) -> Option<T> {
    let cname = std::ffi::CString::new(name).ok()?;
    let addr = unsafe { next_gipa_for(instance, cname.as_ptr()) };
    if addr == 0 {
        return None;
    }
    let f: T = unsafe { std::mem::transmute_copy::<usize, T>(&addr) };
    Some(f)
}

fn resolve_destroy_via_gpa<T: Copy>(device: vk::Device, name: &str) -> Option<T> {
    let cname = std::ffi::CString::new(name).ok()?;
    let addr = unsafe { next_gpa_for(device, cname.as_ptr()) };
    if addr == 0 {
        return None;
    }
    let f: T = unsafe { std::mem::transmute_copy::<usize, T>(&addr) };
    Some(f)
}

fn name_cstr(name: *const c_char) -> String {
    if name.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(name).to_string_lossy().into_owned() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn held(tag: &str) -> usize {
        HELD_NOW
            .lock()
            .unwrap()
            .iter()
            .filter(|t| **t == tag)
            .count()
    }

    #[test]
    fn lock_tracker_keeps_outer_lock_after_inner_release() {
        static OUTER: Mutex<()> = Mutex::new(());
        static INNER: Mutex<()> = Mutex::new(());
        let outer = lock_tracked(&OUTER, "test.tracker.outer");
        let inner = lock_tracked(&INNER, "test.tracker.inner");
        assert_eq!(
            (held("test.tracker.outer"), held("test.tracker.inner")),
            (1, 1)
        );
        drop(inner);
        assert_eq!(
            held("test.tracker.outer"),
            1,
            "releasing the inner lock forgot the outer one"
        );
        assert_eq!(held("test.tracker.inner"), 0);
        drop(outer);
        assert_eq!(held("test.tracker.outer"), 0);
    }

    #[test]
    fn present_result_reported_to_app() {
        let swapchains = [vk::SwapchainKHR::from_raw(1)];
        let indices = [0u32];
        let mut results = [vk::Result::ERROR_UNKNOWN];
        let info = vk::PresentInfoKHR::default()
            .swapchains(&swapchains)
            .image_indices(&indices)
            .results(&mut results);
        let got = unsafe { report_present_result(&info, vk::Result::SUBOPTIMAL_KHR) };
        assert_eq!(got, vk::Result::SUBOPTIMAL_KHR);
        assert_eq!(results[0], vk::Result::SUBOPTIMAL_KHR);

        // pResults is optional
        let info = vk::PresentInfoKHR::default()
            .swapchains(&swapchains)
            .image_indices(&indices);
        let got = unsafe { report_present_result(&info, vk::Result::ERROR_OUT_OF_DATE_KHR) };
        assert_eq!(got, vk::Result::ERROR_OUT_OF_DATE_KHR);
    }

    #[test]
    fn rate_limit_success_resets_shared_counter() {
        let name: &'static str = Box::leak(
            "rate_limit_success_resets_shared_counter"
                .to_string()
                .into_boxed_str(),
        );
        assert!(rate_limit(name, 5));
        assert!(!rate_limit(name, 5));
        assert!(!rate_limit(name, 5));
        rate_limit_success(name);
        assert!(rate_limit(name, 5));
        assert!(!rate_limit(name, 5));
    }
}
