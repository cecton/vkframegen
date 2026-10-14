use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char};
use std::sync::{Mutex, OnceLock};

use crate::layer;
use crate::{log_debug, log_error, log_info, log_warn};
use ash::vk::{self, AllocationCallbacks, BaseInStructure, Handle};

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
type PfnDestroyInstance =
    unsafe extern "system" fn(vk::Instance, *const AllocationCallbacks<'_>);
type PfnDestroyDevice =
    unsafe extern "system" fn(vk::Device, *const AllocationCallbacks<'_>);
type PfnQueuePresent =
    unsafe extern "system" fn(vk::Queue, *const vk::PresentInfoKHR<'_>) -> vk::Result;
type PfnAcquireNextImage = unsafe extern "system" fn(
    vk::Device,
    vk::SwapchainKHR,
    u64,
    vk::Semaphore,
    vk::Fence,
    *mut u32,
) -> vk::Result;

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
    pub get_device_queue:
        Option<unsafe extern "system" fn(vk::Device, u32, u32, *mut vk::Queue) -> vk::Result>,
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
    pub destroy_device:
        Option<unsafe extern "system" fn(vk::Device, *const AllocationCallbacks<'_>)>,
    pub set_device_loader_data:
        Option<unsafe extern "system" fn(vk::Device, *mut std::ffi::c_void) -> vk::Result>,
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
            destroy_device: None,
            set_device_loader_data: None,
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
}

impl std::fmt::Debug for DevCtx {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut ds = f.debug_struct("DevCtx");
        ds.field("device_raw", &self.device.as_raw())
            .field("physical_device_raw", &self.physical_device.as_raw())
            .field("graphics_family", &self.graphics_family)
            .field("graphics_queue_raw", &self.graphics_queue.as_raw());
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
            ("set_device_loader_data", self.set_device_loader_data.is_some()),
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

impl NextDevice {
    /// Resolve the full next-layer device function table through the captured
    /// `vkGetDeviceProcAddress` for a device. Missing pointers stay `None`
    /// and every consumer must guard for them.
    pub fn resolve_all(device: vk::Device, gpa: PfnGdpa) -> NextDevice {
        let mut next = NextDevice::unresolved();
        macro_rules! f {
            ($field:ident, $name:literal) => {
                let p = dev_proc(gpa, device, $name);
                next.$field = if p.is_null() {
                    None
                } else {
                    Some(unsafe {
                        std::mem::transmute_copy::<*const std::ffi::c_void, _>(&p)
                    })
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
        f! { set_device_loader_data, "vkSetDeviceLoaderData" }
        next
    }
}

#[derive(Clone, Copy)]
pub struct SwapchainCtx {
    pub device: isize,
    pub image_count: u32,
    pub width: u32,
    pub height: u32,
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

pub fn rate_limit(name: &'static str, every: u32) -> bool {
    static LIMITER: OnceLock<Mutex<RateLimiter>> = OnceLock::new();
    let limiter = LIMITER.get_or_init(|| {
        Mutex::new(RateLimiter {
            seen: HashMap::new(),
        })
    });
    let mut guard = match limiter.lock() {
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
        "vkAcquireNextImageKHR" => {
            Some(hook_vkAcquireNextImageKHR_inner as PfnAcquireNextImage as usize)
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

/// Re-entrancy guard: while the fgi engine is initializing/creating its
/// contexts it sets `VKFRAMEGEN_DISABLE=1` (reference protocol: `DISABLE_LSFG`);
/// every hook path then falls back to passthrough so the engine's own Vulkan
/// objects are never intercepted.
pub fn env_disabled() -> bool {
    std::env::var("VKFRAMEGEN_DISABLE").ok().as_deref() == Some("1")
}

#[allow(clippy::missing_safety_doc)]
pub unsafe fn next_gipa_for(raw: vk::Instance, name: *const c_char) -> usize {
    let key = raw.as_raw() as isize;
    let captured = instance_map()
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .get(&key)
        .and_then(|next| next.gipa);
    if let Some(gipa) = captured {
        let addr = unsafe { gipa(raw, name) } as usize;
        if addr != 0 {
            return addr;
        }
        log_debug!("instance {key:#x}: chain GIPA returned null; falling back to global");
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
            return addr;
        }
        log_debug!("instance {key:#x}: global chain GIPA returned null");
    }
    if !name.is_null() {
        log_debug!(
            "next_gipa_for: no captured chain GIPA for instance {key:#x} name {:?}; returning null",
            name_cstr(name)
        );
    } else {
        log_debug!(
            "next_gipa_for: no captured chain GIPA for instance {key:#x}; name null; returning null"
        );
    }
    0
}

#[allow(clippy::missing_safety_doc)]
pub unsafe fn next_gpa_for(raw: vk::Device, name: *const c_char) -> usize {
    let key = raw.as_raw() as isize;
    let captured = device_map()
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .get(&key)
        .and_then(|next| next.gpa);
    if let Some(gpa) = captured {
        let addr = unsafe { gpa(raw, name) } as usize;
        if addr != 0 {
            return addr;
        }
        log_debug!("device {key:#x}: chain GPA returned null; falling back to global");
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
            return addr;
        }
        log_debug!("device {key:#x}: global chain GPA returned null");
    }
    if !name.is_null() {
        log_debug!(
            "next_gpa_for: no captured chain GPA for device {key:#x} name {:?}; returning null",
            name_cstr(name)
        );
    } else {
        log_debug!(
            "next_gpa_for: no captured chain GPA for device {key:#x}; name null; returning null"
        );
    }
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
    let mut guard = swapchain_ctx_map()
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    if guard.insert(raw, ctx).is_some() {
        log_warn!("swapchain ctx {raw:#x} replaced");
    }
}

pub fn remove_dev_ctx(raw: isize) {
    let mut guard = dev_ctx_map().lock().unwrap_or_else(|p| p.into_inner());
    guard.remove(&raw);
}

pub fn remove_swapchain_ctx(raw: isize) {
    let mut guard = swapchain_ctx_map()
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    guard.remove(&raw);
}

pub fn hook_table_len() -> usize {
    instance_map()
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .len()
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
                let pfn = hdr.u.cast::<unsafe extern "system" fn(vk::Device, *mut std::ffi::c_void) -> vk::Result>();
                if !pfn.is_null() {
                    set_loader_data = Some(unsafe { *pfn });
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
    let res = unsafe { create_next(p_create_info, p_allocator, p_instance) };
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
        let enabled = layer::read().enabled;
        if enabled {
            log_info!("instance {raw:#x} created active");
        } else {
            log_info!("instance {raw:#x} created inert");
        }
        if enabled && !env_disabled() {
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
    let res = unsafe { create_next(physical_device, p_create_info, p_allocator, p_device) };
    if res == vk::Result::SUCCESS && !p_device.is_null() {
        let raw = unsafe { *p_device }.as_raw();
        let mut table = next;
        if let Some(gpa) = table.gpa {
            table.destroy_device =
                resolve_device_fn::<PfnDestroyDevice>(gpa, unsafe { *p_device }, "vkDestroyDevice");
        }
        register_device(raw as isize, table);
        if enabled {
            log_info!("device {raw:#x} created active");
        } else {
            log_info!("device {raw:#x} created inert");
        }
        if enabled && !env_disabled() {
            let device = unsafe { *p_device };
            if unsafe { crate::devctx::build_dev_ctx(device, physical_device, info) }.is_err() {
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
    let _ = (device, p_create_info, p_allocator, p_swapchain);
    vk::Result::ERROR_INITIALIZATION_FAILED
}

#[allow(non_snake_case)]
extern "system" fn hook_vkQueuePresentKHR_inner(
    queue: vk::Queue,
    p_present_info: *const vk::PresentInfoKHR<'_>,
) -> vk::Result {
    let _ = (queue, p_present_info);
    vk::Result::ERROR_INITIALIZATION_FAILED
}

#[allow(non_snake_case)]
extern "system" fn hook_vkAcquireNextImageKHR_inner(
    device: vk::Device,
    swapchain: vk::SwapchainKHR,
    timeout: u64,
    semaphore: vk::Semaphore,
    fence: vk::Fence,
    p_image_index: *mut u32,
) -> vk::Result {
    let _ = (device, swapchain, timeout, semaphore, fence, p_image_index);
    vk::Result::ERROR_INITIALIZATION_FAILED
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
