use std::ffi::CStr;
use std::sync::Arc;

use ash::vk;
use ash::vk::Handle as _;

use crate::fgi::core::{Handle, handle};
use crate::fgi::error::{Result, VulkanError};
use crate::fgi::forward::Posts;
use crate::fgi::instance::Instance;

/// Logical device wrapper, C++-reference mirror: selects the physical
/// device by `(vendorID, deviceID)` uuid (with the `0x1463ABAC` "first" vibe
/// fallback), takes the last compute-capable queue family, enables the
/// exact features chain from the C++ (robustness2.nullDescriptor, 1.3
/// synchronization2, 1.2 timelineSemaphore + vulkanMemoryModel), and
/// resolves all device dispatch through `vkGetDeviceProcAddr`.
///
/// Drop order is protocol: Rust drops fields in declaration order, so the
/// device `Handle` (which runs `vkDestroyDevice`) is declared first and the
/// `Instance` (which runs `vkDestroyInstance`) last — the device must be
/// destroyed while its instance is still alive.
#[derive(Clone)]
pub struct Device {
    device: Handle<vk::Device>,
    posts: Arc<Posts>,
    physical_device: vk::PhysicalDevice,
    compute_family_idx: u32,
    compute_queue: vk::Queue,
    instance: Instance,
}

const REQUIRED_DEVICE_EXTENSIONS: &[&CStr] = &[
    c"VK_KHR_external_memory_fd",
    c"VK_KHR_external_semaphore_fd",
    c"VK_EXT_robustness2",
];

impl Device {
    pub fn new(instance: Instance, device_uuid: u64) -> Result<Self> {
        let vk_instance = instance.handle();
        let posts = instance.posts();

        let Some(enumerate_physical_devices) = posts.enumerate_physical_devices else {
            return Err(VulkanError::new(
                vk::Result::ERROR_INITIALIZATION_FAILED,
                "Failed to resolve vkEnumeratePhysicalDevices",
            ));
        };

        let mut device_count = 0u32;
        // invariant: fn pointer from posts (instance-level resolve); handle/pointer parameters are freshly created locals valid for the duration of this call.
        let res = unsafe {
            enumerate_physical_devices(vk_instance, &mut device_count, std::ptr::null_mut())
        };
        if res != vk::Result::SUCCESS || device_count == 0 {
            return Err(VulkanError::new(
                res,
                "Failed to enumerate physical devices",
            ));
        }

        let mut devices = vec![vk::PhysicalDevice::null(); device_count as usize];
        // invariant: fn pointer from posts (instance-level resolve); handle/pointer parameters are freshly created locals valid for the duration of this call.
        let res = unsafe {
            enumerate_physical_devices(vk_instance, &mut device_count, devices.as_mut_ptr())
        };
        if res != vk::Result::SUCCESS {
            return Err(VulkanError::new(res, "Failed to get physical devices"));
        }

        let Some(get_physical_device_properties) = posts.get_physical_device_properties else {
            return Err(VulkanError::new(
                vk::Result::ERROR_INITIALIZATION_FAILED,
                "Failed to resolve vkGetPhysicalDeviceProperties",
            ));
        };
        let Some(get_physical_device_queue_family_properties) =
            posts.get_physical_device_queue_family_properties
        else {
            return Err(VulkanError::new(
                vk::Result::ERROR_INITIALIZATION_FAILED,
                "Failed to resolve vkGetPhysicalDeviceQueueFamilyProperties",
            ));
        };

        let mut physical_device: Option<vk::PhysicalDevice> = None;
        for dev in devices {
            let mut properties = vk::PhysicalDeviceProperties::default();
            // invariant: fn pointer from posts (instance-level resolve); handle/pointer parameters are freshly created locals valid for the duration of this call.
            unsafe { get_physical_device_properties(dev, &mut properties) };

            let uuid = (u64::from(properties.vendor_id) << 32) | u64::from(properties.device_id);
            if device_uuid == uuid || device_uuid == 0x1463_ABAC {
                physical_device = Some(dev);
                break;
            }
        }
        let Some(physical_device) = physical_device else {
            return Err(VulkanError::new(
                vk::Result::ERROR_INITIALIZATION_FAILED,
                "Could not find physical device with UUID",
            ));
        };

        let mut family_count = 0u32;
        // invariant: fn pointer from posts (instance-level resolve); handle/pointer parameters are freshly created locals valid for the duration of this call.
        unsafe {
            get_physical_device_queue_family_properties(
                physical_device,
                &mut family_count,
                std::ptr::null_mut(),
            )
        };
        let mut queue_families = vec![vk::QueueFamilyProperties::default(); family_count as usize];
        // invariant: fn pointer from posts (instance-level resolve); handle/pointer parameters are freshly created locals valid for the duration of this call.
        unsafe {
            get_physical_device_queue_family_properties(
                physical_device,
                &mut family_count,
                queue_families.as_mut_ptr(),
            )
        };

        let mut compute_family_idx: Option<u32> = None;
        for (i, props) in queue_families.iter().enumerate() {
            if props.queue_flags.contains(vk::QueueFlags::COMPUTE) {
                compute_family_idx = Some(i as u32);
            }
        }
        let Some(compute_family_idx) = compute_family_idx else {
            return Err(VulkanError::new(
                vk::Result::ERROR_INITIALIZATION_FAILED,
                "No compute queue family found",
            ));
        };

        // highest priority, exactly one compute queue
        const QUEUE_PRIORITY: f32 = 1.0;
        let queue_create_info = vk::DeviceQueueCreateInfo {
            queue_family_index: compute_family_idx,
            queue_count: 1,
            p_queue_priorities: &QUEUE_PRIORITY,
            ..Default::default()
        };

        // feature pNext chain: device -> vulkan12 -> vulkan13 -> robustness2
        // (identical order to the C++ reference: robustness2 is the deepest
        // link, queried via 1.2/1.3 feature structs)
        let mut robustness2 = vk::PhysicalDeviceRobustness2FeaturesEXT {
            null_descriptor: vk::TRUE,
            ..Default::default()
        };
        let mut features13 = vk::PhysicalDeviceVulkan13Features {
            p_next: (&mut robustness2 as *mut vk::PhysicalDeviceRobustness2FeaturesEXT).cast(),
            synchronization2: vk::TRUE,
            ..Default::default()
        };
        let mut features12 = vk::PhysicalDeviceVulkan12Features {
            p_next: (&mut features13 as *mut vk::PhysicalDeviceVulkan13Features).cast(),
            timeline_semaphore: vk::TRUE,
            vulkan_memory_model: vk::TRUE,
            ..Default::default()
        };

        let extension_names: Vec<*const std::ffi::c_char> = REQUIRED_DEVICE_EXTENSIONS
            .iter()
            .map(|e| e.as_ptr())
            .collect();

        let create_info = vk::DeviceCreateInfo {
            p_next: (&mut features12 as *mut vk::PhysicalDeviceVulkan12Features).cast(),
            queue_create_info_count: 1,
            p_queue_create_infos: &queue_create_info,
            enabled_extension_count: extension_names.len() as u32,
            pp_enabled_extension_names: extension_names.as_ptr(),
            ..Default::default()
        };

        let Some(create_device) = posts.create_device else {
            return Err(VulkanError::new(
                vk::Result::ERROR_INITIALIZATION_FAILED,
                "Failed to resolve vkCreateDevice",
            ));
        };

        let mut device = vk::Device::null();
        // invariant: fn pointer from posts (instance-level resolve); handle/pointer parameters are freshly created locals valid for the duration of this call.
        let res =
            unsafe { create_device(physical_device, &create_info, std::ptr::null(), &mut device) };
        if res != vk::Result::SUCCESS || device.is_null() {
            return Err(VulkanError::new(res, "Failed to create logical device"));
        }

        let gdpa = instance.get_device_proc_addr_pfn()?;
        // merge: device-level slots layered on top of the instance-level
        // posts so physical-device queries survive into the engine dispatch
        let posts = Posts::load_device_level(*posts, gdpa, device);

        let Some(get_device_queue) = posts.get_device_queue else {
            return Err(VulkanError::new(
                vk::Result::ERROR_INITIALIZATION_FAILED,
                "Failed to resolve vkGetDeviceQueue",
            ));
        };
        let mut compute_queue = vk::Queue::null();
        // invariant: fn pointer from posts (instance-level resolve); handle/pointer parameters are freshly created locals valid for the duration of this call.
        unsafe { get_device_queue(device, compute_family_idx, 0, &mut compute_queue) };
        if compute_queue == vk::Queue::null() {
            return Err(VulkanError::new(
                vk::Result::ERROR_INITIALIZATION_FAILED,
                "vkGetDeviceQueue returned a null compute queue",
            ));
        }

        let Some(destroy_device) = posts.destroy_device else {
            return Err(VulkanError::new(
                vk::Result::ERROR_INITIALIZATION_FAILED,
                "Failed to resolve vkDestroyDevice",
            ));
        };

        Ok(Self {
            device: handle(device, move |dev: vk::Device| {
                // invariant: `destroy_device` was resolved via
                // vkGetDeviceProcAddr against this exact device; it can only
                // destroy that device. It does NOT capture the Instance: the
                // device outlives the instance through struct field order
                // instead — `device` is the first field and `instance` the
                // last, so `vkDestroyDevice` runs while the instance (and
                // its loader references) is still alive, then `posts`, and
                // only afterwards does the Instance drop with
                // vkDestroyInstance.
                // invariant: fn pointer from posts (instance-level resolve); handle/pointer parameters are freshly created locals valid for the duration of this call.
                unsafe { destroy_device(dev, std::ptr::null()) };
            }),
            posts: Arc::new(posts),
            physical_device,
            compute_family_idx,
            compute_queue,
            instance,
        })
    }

    /// Raw Vulkan logical device handle.
    pub fn handle(&self) -> vk::Device {
        // invariant: valid while any clone of this Device is alive; the same
        // reasoning as the C++ shared_ptr rows (deleter runs on last drop).
        unsafe { self.device.handle() }
    }

    pub const fn get_physical_device(&self) -> vk::PhysicalDevice {
        self.physical_device
    }

    pub const fn get_compute_family_idx(&self) -> u32 {
        self.compute_family_idx
    }

    pub const fn get_compute_queue(&self) -> vk::Queue {
        self.compute_queue
    }

    /// Dispatch table snapshot: instance-level entries were resolved against
    /// our instance, device-level entries against this device.
    pub fn posts(&self) -> &Arc<Posts> {
        &self.posts
    }

    pub fn instance(&self) -> &Instance {
        &self.instance
    }
}
