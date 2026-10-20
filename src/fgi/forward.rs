use std::ffi::c_void;

use ash::vk;

pub type RawFn = unsafe extern "system" fn();

/// All Vulkan entry points used by the fgi engine, resolved at construction:
/// instance-level ones via `vkGetInstanceProcAddr` on our own instance and
/// device-level ones via `vkGetDeviceProcAddr` on the created device. This is
/// the crate's answer to volk, per the design contract.
///
/// A `None` slot means the loader/driver refused the name; wrappers turn that
/// into a loud `VulkanError` (then passthrough at the engine layer) instead of
/// calling a null pointer. Every pointer here is valid to call with an
/// instance/device handle that outlives the wrapper that produced it.
#[derive(Clone, Copy, Default)]
pub struct Posts {
    // instance level
    pub enumerate_physical_devices: Option<vk::PFN_vkEnumeratePhysicalDevices>,
    pub get_physical_device_properties: Option<vk::PFN_vkGetPhysicalDeviceProperties>,
    pub get_physical_device_queue_family_properties:
        Option<vk::PFN_vkGetPhysicalDeviceQueueFamilyProperties>,
    pub get_physical_device_memory_properties: Option<vk::PFN_vkGetPhysicalDeviceMemoryProperties>,
    pub create_device: Option<vk::PFN_vkCreateDevice>,
    pub destroy_instance: Option<vk::PFN_vkDestroyInstance>,

    // device level
    pub create_image: Option<vk::PFN_vkCreateImage>,
    pub destroy_image: Option<vk::PFN_vkDestroyImage>,
    pub allocate_memory: Option<vk::PFN_vkAllocateMemory>,
    pub free_memory: Option<vk::PFN_vkFreeMemory>,
    pub bind_image_memory: Option<vk::PFN_vkBindImageMemory>,
    pub get_image_memory_requirements: Option<vk::PFN_vkGetImageMemoryRequirements>,
    pub create_image_view: Option<vk::PFN_vkCreateImageView>,
    pub destroy_image_view: Option<vk::PFN_vkDestroyImageView>,
    pub create_semaphore: Option<vk::PFN_vkCreateSemaphore>,
    pub destroy_semaphore: Option<vk::PFN_vkDestroySemaphore>,
    pub import_semaphore_fd_khr: Option<vk::PFN_vkImportSemaphoreFdKHR>,
    pub signal_semaphore: Option<vk::PFN_vkSignalSemaphore>,
    pub wait_semaphores: Option<vk::PFN_vkWaitSemaphores>,
    pub create_fence: Option<vk::PFN_vkCreateFence>,
    pub destroy_fence: Option<vk::PFN_vkDestroyFence>,
    pub reset_fences: Option<vk::PFN_vkResetFences>,
    pub wait_for_fences: Option<vk::PFN_vkWaitForFences>,
    pub create_command_pool: Option<vk::PFN_vkCreateCommandPool>,
    pub destroy_command_pool: Option<vk::PFN_vkDestroyCommandPool>,
    pub allocate_command_buffers: Option<vk::PFN_vkAllocateCommandBuffers>,
    pub free_command_buffers: Option<vk::PFN_vkFreeCommandBuffers>,
    pub begin_command_buffer: Option<vk::PFN_vkBeginCommandBuffer>,
    pub end_command_buffer: Option<vk::PFN_vkEndCommandBuffer>,
    pub cmd_dispatch: Option<vk::PFN_vkCmdDispatch>,
    pub cmd_bind_descriptor_sets: Option<vk::PFN_vkCmdBindDescriptorSets>,
    pub cmd_bind_pipeline: Option<vk::PFN_vkCmdBindPipeline>,
    pub cmd_pipeline_barrier2: Option<vk::PFN_vkCmdPipelineBarrier2>,
    pub queue_submit: Option<vk::PFN_vkQueueSubmit>,
    pub create_descriptor_pool: Option<vk::PFN_vkCreateDescriptorPool>,
    pub destroy_descriptor_pool: Option<vk::PFN_vkDestroyDescriptorPool>,
    pub allocate_descriptor_sets: Option<vk::PFN_vkAllocateDescriptorSets>,
    pub free_descriptor_sets: Option<vk::PFN_vkFreeDescriptorSets>,
    pub update_descriptor_sets: Option<vk::PFN_vkUpdateDescriptorSets>,
    pub create_buffer: Option<vk::PFN_vkCreateBuffer>,
    pub destroy_buffer: Option<vk::PFN_vkDestroyBuffer>,
    pub bind_buffer_memory: Option<vk::PFN_vkBindBufferMemory>,
    pub get_buffer_memory_requirements: Option<vk::PFN_vkGetBufferMemoryRequirements>,
    pub map_memory: Option<vk::PFN_vkMapMemory>,
    pub unmap_memory: Option<vk::PFN_vkUnmapMemory>,
    pub create_sampler: Option<vk::PFN_vkCreateSampler>,
    pub destroy_sampler: Option<vk::PFN_vkDestroySampler>,
    pub create_shader_module: Option<vk::PFN_vkCreateShaderModule>,
    pub destroy_shader_module: Option<vk::PFN_vkDestroyShaderModule>,
    pub create_descriptor_set_layout: Option<vk::PFN_vkCreateDescriptorSetLayout>,
    pub destroy_descriptor_set_layout: Option<vk::PFN_vkDestroyDescriptorSetLayout>,
    pub create_pipeline_layout: Option<vk::PFN_vkCreatePipelineLayout>,
    pub destroy_pipeline_layout: Option<vk::PFN_vkDestroyPipelineLayout>,
    pub create_compute_pipelines: Option<vk::PFN_vkCreateComputePipelines>,
    pub destroy_pipeline: Option<vk::PFN_vkDestroyPipeline>,
    pub get_device_queue: Option<vk::PFN_vkGetDeviceQueue>,
    pub device_wait_idle: Option<vk::PFN_vkDeviceWaitIdle>,
    pub destroy_device: Option<vk::PFN_vkDestroyDevice>,
}

/// Resolve a raw proc address into a typed function-pointer slot.
///
/// invariant: `raw` must come straight from `vkGetInstanceProcAddr` or
/// `vkGetDeviceProcAddr` with a name whose prototype exactly matches `F`;
/// mistyping here is the one unchecked violation possible, so changes to `F`
/// must track the Vulkan header the `ash::vk` re-export is built against.
pub fn proc_of<F: Copy>(raw: Option<RawFn>) -> Option<F> {
    let addr: *const c_void = raw.map_or(std::ptr::null(), |p| {
        // invariant: non-null proc address from the Vulkan loader chain; the
        // pointer is reinterpreted from its anonymous `fn()` form to `F` by
        // the caller-side signature, matching the C++ reinterpret_casts.
        p as *const c_void
    });
    if addr.is_null() {
        return None;
    }
    // invariant: non-null raw fn pointer obtained through the Vulkan proc
    // address chain; capacities/signatures asserted by the caller's use of the
    // canonical `CStr` name.
    // invariant: F names the exact prototype of the requested Vulkan command;
    // the raw proc address is reinterpreted 1:1 (same 64-bit layout) into F,
    // mirroring the C++ reinterpret_casts; mis-prototyping is checked only by
    // careful CStr/formal signature review.
    Some(unsafe { std::mem::transmute_copy::<*const c_void, F>(&addr) })
}

/// Demand a function pointer, turning a missing slot into a loud
/// `VulkanError` (which the engine layer maps to passthrough) instead of
/// calling through a null pointer.
pub fn need<F: Copy>(_posts: &Posts, slot: Option<F>, name: &str) -> crate::fgi::error::Result<F> {
    slot.ok_or_else(|| missing_fn(name))
}

pub fn missing_fn(name: &str) -> crate::fgi::error::VulkanError {
    crate::fgi::error::VulkanError::new(
        vk::Result::ERROR_EXTENSION_NOT_PRESENT,
        format!("Vulkan function pointer missing: {name}"),
    )
}

impl Posts {
    pub fn missing_fn(&self, name: &str) -> crate::fgi::error::VulkanError {
        missing_fn(name)
    }
}

impl Posts {
    /// Load the instance-level subset against `instance`.
    #[allow(clippy::field_reassign_with_default)]
    pub fn load_instance_level(
        gipa: vk::PFN_vkGetInstanceProcAddr,
        instance: vk::Instance,
    ) -> Self {
        // invariant: each slot's raw proc address comes from
        // vkGetInstanceProcAddr against our own instance (core commands are
        // always loader-visible); a null address resolves to a `None` slot
        // that `need()` turns into a loud error at use time.
        let mut f = Self::default();
        f.enumerate_physical_devices =
            proc_of(unsafe { gipa(instance, c"vkEnumeratePhysicalDevices".as_ptr()) });
        f.get_physical_device_properties =
            proc_of(unsafe { gipa(instance, c"vkGetPhysicalDeviceProperties".as_ptr()) });
        f.get_physical_device_queue_family_properties = proc_of(unsafe {
            gipa(
                instance,
                c"vkGetPhysicalDeviceQueueFamilyProperties".as_ptr(),
            )
        });
        f.get_physical_device_memory_properties =
            proc_of(unsafe { gipa(instance, c"vkGetPhysicalDeviceMemoryProperties".as_ptr()) });
        f.create_device = proc_of(unsafe { gipa(instance, c"vkCreateDevice".as_ptr()) });
        f.destroy_instance = proc_of(unsafe { gipa(instance, c"vkDestroyInstance".as_ptr()) });
        f
    }

    /// Load the device-level subset against `device`, layered on top of
    /// `instance_posts` (volk pattern): device resolution starts from the
    /// instance-level table so instance-level slots (physical-device queries,
    /// create/destroy device & instance) survive the merge; overlap resolves
    /// to the device-level pointer.
    pub fn load_device_level(
        instance_posts: Self,
        gdpa: vk::PFN_vkGetDeviceProcAddr,
        device: vk::Device,
    ) -> Self {
        // invariant: each slot's raw proc address comes from
        // vkGetDeviceProcAddr against the freshly created device; a null
        // address resolves to a `None` slot that `need()` turns into a loud
        // error at use time.
        let mut f = instance_posts;
        f.create_image = proc_of(unsafe { gdpa(device, c"vkCreateImage".as_ptr()) });
        f.destroy_image = proc_of(unsafe { gdpa(device, c"vkDestroyImage".as_ptr()) });
        f.allocate_memory = proc_of(unsafe { gdpa(device, c"vkAllocateMemory".as_ptr()) });
        f.free_memory = proc_of(unsafe { gdpa(device, c"vkFreeMemory".as_ptr()) });
        f.bind_image_memory = proc_of(unsafe { gdpa(device, c"vkBindImageMemory".as_ptr()) });
        f.get_image_memory_requirements =
            proc_of(unsafe { gdpa(device, c"vkGetImageMemoryRequirements".as_ptr()) });
        f.create_image_view = proc_of(unsafe { gdpa(device, c"vkCreateImageView".as_ptr()) });
        f.destroy_image_view = proc_of(unsafe { gdpa(device, c"vkDestroyImageView".as_ptr()) });
        f.create_semaphore = proc_of(unsafe { gdpa(device, c"vkCreateSemaphore".as_ptr()) });
        f.destroy_semaphore = proc_of(unsafe { gdpa(device, c"vkDestroySemaphore".as_ptr()) });
        f.import_semaphore_fd_khr =
            proc_of(unsafe { gdpa(device, c"vkImportSemaphoreFdKHR".as_ptr()) });
        f.signal_semaphore = proc_of(unsafe { gdpa(device, c"vkSignalSemaphore".as_ptr()) });
        f.wait_semaphores = proc_of(unsafe { gdpa(device, c"vkWaitSemaphores".as_ptr()) });
        f.create_fence = proc_of(unsafe { gdpa(device, c"vkCreateFence".as_ptr()) });
        f.destroy_fence = proc_of(unsafe { gdpa(device, c"vkDestroyFence".as_ptr()) });
        f.reset_fences = proc_of(unsafe { gdpa(device, c"vkResetFences".as_ptr()) });
        f.wait_for_fences = proc_of(unsafe { gdpa(device, c"vkWaitForFences".as_ptr()) });
        f.create_command_pool = proc_of(unsafe { gdpa(device, c"vkCreateCommandPool".as_ptr()) });
        f.destroy_command_pool = proc_of(unsafe { gdpa(device, c"vkDestroyCommandPool".as_ptr()) });
        f.allocate_command_buffers =
            proc_of(unsafe { gdpa(device, c"vkAllocateCommandBuffers".as_ptr()) });
        f.free_command_buffers = proc_of(unsafe { gdpa(device, c"vkFreeCommandBuffers".as_ptr()) });
        f.begin_command_buffer = proc_of(unsafe { gdpa(device, c"vkBeginCommandBuffer".as_ptr()) });
        f.end_command_buffer = proc_of(unsafe { gdpa(device, c"vkEndCommandBuffer".as_ptr()) });
        f.cmd_dispatch = proc_of(unsafe { gdpa(device, c"vkCmdDispatch".as_ptr()) });
        f.cmd_bind_descriptor_sets =
            proc_of(unsafe { gdpa(device, c"vkCmdBindDescriptorSets".as_ptr()) });
        f.cmd_bind_pipeline = proc_of(unsafe { gdpa(device, c"vkCmdBindPipeline".as_ptr()) });
        f.cmd_pipeline_barrier2 =
            proc_of(unsafe { gdpa(device, c"vkCmdPipelineBarrier2".as_ptr()) });
        f.queue_submit = proc_of(unsafe { gdpa(device, c"vkQueueSubmit".as_ptr()) });
        f.create_descriptor_pool =
            proc_of(unsafe { gdpa(device, c"vkCreateDescriptorPool".as_ptr()) });
        f.destroy_descriptor_pool =
            proc_of(unsafe { gdpa(device, c"vkDestroyDescriptorPool".as_ptr()) });
        f.allocate_descriptor_sets =
            proc_of(unsafe { gdpa(device, c"vkAllocateDescriptorSets".as_ptr()) });
        f.free_descriptor_sets = proc_of(unsafe { gdpa(device, c"vkFreeDescriptorSets".as_ptr()) });
        f.update_descriptor_sets =
            proc_of(unsafe { gdpa(device, c"vkUpdateDescriptorSets".as_ptr()) });
        f.create_buffer = proc_of(unsafe { gdpa(device, c"vkCreateBuffer".as_ptr()) });
        f.destroy_buffer = proc_of(unsafe { gdpa(device, c"vkDestroyBuffer".as_ptr()) });
        f.bind_buffer_memory = proc_of(unsafe { gdpa(device, c"vkBindBufferMemory".as_ptr()) });
        f.get_buffer_memory_requirements =
            proc_of(unsafe { gdpa(device, c"vkGetBufferMemoryRequirements".as_ptr()) });
        f.map_memory = proc_of(unsafe { gdpa(device, c"vkMapMemory".as_ptr()) });
        f.unmap_memory = proc_of(unsafe { gdpa(device, c"vkUnmapMemory".as_ptr()) });
        f.create_sampler = proc_of(unsafe { gdpa(device, c"vkCreateSampler".as_ptr()) });
        f.destroy_sampler = proc_of(unsafe { gdpa(device, c"vkDestroySampler".as_ptr()) });
        f.create_shader_module = proc_of(unsafe { gdpa(device, c"vkCreateShaderModule".as_ptr()) });
        f.destroy_shader_module =
            proc_of(unsafe { gdpa(device, c"vkDestroyShaderModule".as_ptr()) });
        f.create_descriptor_set_layout =
            proc_of(unsafe { gdpa(device, c"vkCreateDescriptorSetLayout".as_ptr()) });
        f.destroy_descriptor_set_layout =
            proc_of(unsafe { gdpa(device, c"vkDestroyDescriptorSetLayout".as_ptr()) });
        f.create_pipeline_layout =
            proc_of(unsafe { gdpa(device, c"vkCreatePipelineLayout".as_ptr()) });
        f.destroy_pipeline_layout =
            proc_of(unsafe { gdpa(device, c"vkDestroyPipelineLayout".as_ptr()) });
        f.create_compute_pipelines =
            proc_of(unsafe { gdpa(device, c"vkCreateComputePipelines".as_ptr()) });
        f.destroy_pipeline = proc_of(unsafe { gdpa(device, c"vkDestroyPipeline".as_ptr()) });
        f.get_device_queue = proc_of(unsafe { gdpa(device, c"vkGetDeviceQueue".as_ptr()) });
        f.device_wait_idle = proc_of(unsafe { gdpa(device, c"vkDeviceWaitIdle".as_ptr()) });
        f.destroy_device = proc_of(unsafe { gdpa(device, c"vkDestroyDevice".as_ptr()) });
        f
    }
}
