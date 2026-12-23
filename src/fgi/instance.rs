// Parts ported from lsfg-vk (MIT);
// see THIRD-PARTY-NOTICES.md.

use std::ffi::CStr;
use std::sync::Arc;

use ash::vk;
use ash::vk::Handle as _;

use crate::fgi::core::{Handle, handle};
use crate::fgi::error::{Result, VulkanError};
use crate::fgi::forward::Posts;

/// Vulkan instance wrapper, C++-reference mirror, plus the instance
/// dispatch snapshot it enables.
#[derive(Clone)]
pub struct Instance {
    instance: Handle<vk::Instance>,
    posts: Arc<Posts>,
    get_instance_proc_addr: vk::PFN_vkGetInstanceProcAddr,
}

impl Instance {
    /// Create a Vulkan 1.3 instance without extensions, mirroring the C++
    /// `requiredExtensions = {}` table and `VK_API_VERSION_1_3` request.
    pub fn new(get_instance_proc_addr: vk::PFN_vkGetInstanceProcAddr) -> Result<Self> {
        // invariant: `get_instance_proc_addr` must be a valid loader entry
        // point (e.g. from vkGetInstanceProcAddr chain resolution done by the
        // layer bootstrap); calling it with a null instance is legal per spec.
        let create_instance: Option<vk::PFN_vkCreateInstance> = proc_i(
            get_instance_proc_addr,
            vk::Instance::null(),
            c"vkCreateInstance",
        );
        let Some(create_instance) = create_instance else {
            return Err(VulkanError::new(
                vk::Result::ERROR_INITIALIZATION_FAILED,
                "Failed to resolve vkCreateInstance",
            ));
        };

        let name = c"vkframegen";
        let app_info = vk::ApplicationInfo {
            p_application_name: name.as_ptr(),
            application_version: vk::make_api_version(0, 0, 0, 1),
            p_engine_name: name.as_ptr(),
            engine_version: vk::make_api_version(0, 0, 0, 1),
            api_version: vk::API_VERSION_1_3,
            ..Default::default()
        };
        let create_info = vk::InstanceCreateInfo {
            p_application_info: &app_info,
            enabled_extension_count: 0,
            ..Default::default()
        };

        let mut instance = vk::Instance::null();
        // invariant: loader entry point from instance resolution; handle/pointer parameters are freshly created locals valid for the duration of this call.
        let res = unsafe { create_instance(&create_info, std::ptr::null(), &mut instance) };
        if res != vk::Result::SUCCESS || instance.is_null() {
            return Err(VulkanError::new(res, "Failed to create Vulkan instance"));
        }

        let posts = Posts::load_instance_level(get_instance_proc_addr, instance);
        let Some(destroy_instance) = posts.destroy_instance else {
            return Err(VulkanError::new(
                vk::Result::ERROR_INITIALIZATION_FAILED,
                "Failed to resolve vkDestroyInstance",
            ));
        };

        Ok(Self {
            instance: handle(instance, move |inst: vk::Instance| {
                // invariant: the deleter runs on the last owning clone drop;
                // `destroy_instance` is the pointer resolved for this very
                // instance, so it can destroy exactly that handle.
                unsafe { destroy_instance(inst, std::ptr::null()) };
            }),
            posts: Arc::new(posts),
            get_instance_proc_addr,
        })
    }

    /// Raw Vulkan instance handle.
    pub fn handle(&self) -> vk::Instance {
        // invariant: valid while any clone of this Instance (or a Device
        // wrapping it) is alive; HandleBox destroys on last drop.
        unsafe { self.instance.handle() }
    }

    pub fn posts(&self) -> Arc<Posts> {
        self.posts.clone()
    }

    pub fn get_instance_proc_addr(&self) -> vk::PFN_vkGetInstanceProcAddr {
        self.get_instance_proc_addr
    }

    pub fn get_device_proc_addr_pfn(&self) -> Result<vk::PFN_vkGetDeviceProcAddr> {
        let Some(pfn) = proc_i(
            self.get_instance_proc_addr,
            self.handle(),
            c"vkGetDeviceProcAddr",
        ) else {
            return Err(VulkanError::new(
                vk::Result::ERROR_INITIALIZATION_FAILED,
                "Failed to resolve vkGetDeviceProcAddr",
            ));
        };
        Ok(pfn)
    }
}

impl std::fmt::Debug for Instance {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Instance")
            .field("handle", &self.handle().as_raw())
            .finish()
    }
}

/// Resolve a typed function pointer from `vkGetInstanceProcAddr`, mirroring
/// the reinterpret casts the reference C++ code performs at every call site.
pub fn proc_i<F: Copy>(
    gipa: vk::PFN_vkGetInstanceProcAddr,
    instance: vk::Instance,
    name: &CStr,
) -> Option<F> {
    // invariant: loader entry point from instance resolution; handle/pointer parameters are freshly created locals valid for the duration of this call.
    let raw = unsafe { gipa(instance, name.as_ptr()) };
    crate::fgi::forward::proc_of(raw)
}
