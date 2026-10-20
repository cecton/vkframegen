use ash::vk;
use ash::vk::Handle as _;

use crate::fgi::core::{Handle, handle};
use crate::fgi::device::Device;
use crate::fgi::error::{Result, VulkanError};
use crate::fgi::forward::need;

/// Host-visible buffer wrapper, C++-reference mirror: HOST_VISIBLE |
/// HOST_COHERENT memory selection, mapped copy of the payload on creation.
#[derive(Clone)]
pub struct Buffer {
    buffer: Handle<vk::Buffer>,
    memory: Handle<vk::DeviceMemory>,
    size: usize,
}

impl Buffer {
    /// Create a buffer of `data.len()` bytes, uploading `data`. Callers turn
    /// pod payloads (e.g. the 48-byte ConstantBuffer) into a byte slice
    /// themselves before handing it over; the C++ template overload collapses
    /// into this single byte-slice constructor.
    pub fn new(device: &Device, data: &[u8], usage: vk::BufferUsageFlags) -> Result<Self> {
        let size = data.len() as u64;
        let posts = device.posts();
        let create_buffer = need(posts, posts.create_buffer, "vkCreateBuffer")?;
        let destroy_buffer = need(posts, posts.destroy_buffer, "vkDestroyBuffer")?;
        let free_memory = need(posts, posts.free_memory, "vkFreeMemory")?;
        let get_buffer_memory_requirements = need(
            posts,
            posts.get_buffer_memory_requirements,
            "vkGetBufferMemoryRequirements",
        )?;
        let bind_buffer_memory = need(posts, posts.bind_buffer_memory, "vkBindBufferMemory")?;
        let map_memory = need(posts, posts.map_memory, "vkMapMemory")?;
        let unmap_memory = need(posts, posts.unmap_memory, "vkUnmapMemory")?;
        let get_physical_device_memory_properties = need(
            posts,
            posts.get_physical_device_memory_properties,
            "vkGetPhysicalDeviceMemoryProperties",
        )?;
        let dev = device.handle();

        let create_info = vk::BufferCreateInfo {
            size,
            usage,
            sharing_mode: vk::SharingMode::EXCLUSIVE,
            ..Default::default()
        };
        let mut buffer = vk::Buffer::null();
        // invariant: fn pointer validated via need(); map pointer valid until unmap; handle/pointer parameters are freshly created locals valid for the duration of this call.
        let res = unsafe { create_buffer(dev, &create_info, std::ptr::null(), &mut buffer) };
        if res != vk::Result::SUCCESS || buffer.is_null() {
            return Err(VulkanError::new(res, "Failed to create Vulkan buffer"));
        }

        let cleanup_buffer = |buffer: vk::Buffer| {
            // invariant: only called while nothing references the buffer.
            unsafe { destroy_buffer(dev, buffer, std::ptr::null()) };
        };

        let mut mem_reqs = vk::MemoryRequirements::default();
        // invariant: fn pointer validated via need(); map pointer valid until unmap; handle/pointer parameters are freshly created locals valid for the duration of this call.
        unsafe { get_buffer_memory_requirements(dev, buffer, &mut mem_reqs) };

        let mut mem_props = vk::PhysicalDeviceMemoryProperties::default();
        // invariant: fn pointer validated via need(); map pointer valid until unmap; handle/pointer parameters are freshly created locals valid for the duration of this call.
        unsafe {
            get_physical_device_memory_properties(device.get_physical_device(), &mut mem_props)
        };

        let mut mem_type: Option<u32> = None;
        for i in 0..mem_props.memory_type_count {
            let fits = mem_reqs.memory_type_bits & (1 << i) != 0;
            let props = mem_props.memory_types[i as usize].property_flags;
            let wanted =
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            if fits && props.intersects(wanted) {
                mem_type = Some(i);
                break;
            }
        }
        let Some(mem_type) = mem_type else {
            cleanup_buffer(buffer);
            return Err(VulkanError::new(
                vk::Result::ERROR_UNKNOWN,
                "Unable to find memory type for buffer",
            ));
        };

        let alloc_info = vk::MemoryAllocateInfo {
            allocation_size: mem_reqs.size,
            memory_type_index: mem_type,
            ..Default::default()
        };
        let allocate_memory = need(posts, posts.allocate_memory, "vkAllocateMemory")?;
        let mut memory = vk::DeviceMemory::null();
        // invariant: fn pointer validated via need(); map pointer valid until unmap; handle/pointer parameters are freshly created locals valid for the duration of this call.
        let res = unsafe { allocate_memory(dev, &alloc_info, std::ptr::null(), &mut memory) };
        if res != vk::Result::SUCCESS || memory.is_null() {
            cleanup_buffer(buffer);
            return Err(VulkanError::new(
                res,
                "Failed to allocate memory for Vulkan buffer",
            ));
        }

        // invariant: fn pointer validated via need(); map pointer valid until unmap; handle/pointer parameters are freshly created locals valid for the duration of this call.
        let res = unsafe { bind_buffer_memory(dev, buffer, memory, 0) };
        if res != vk::Result::SUCCESS {
            // invariant: fn pointer validated via need(); map pointer valid until unmap; handle/pointer parameters are freshly created locals valid for the duration of this call.
            unsafe {
                free_memory(dev, memory, std::ptr::null());
            }
            cleanup_buffer(buffer);
            return Err(VulkanError::new(
                res,
                "Failed to bind memory to Vulkan buffer",
            ));
        }

        // upload payload
        let mut dst: *mut u8 = std::ptr::null_mut();
        // invariant: fn pointer validated via need(); map pointer valid until unmap; handle/pointer parameters are freshly created locals valid for the duration of this call.
        let res = unsafe {
            map_memory(
                dev,
                memory,
                0,
                size,
                vk::MemoryMapFlags::empty(),
                (&mut dst as *mut *mut u8).cast(),
            )
        };
        if res != vk::Result::SUCCESS || dst.is_null() {
            // invariant: fn pointer validated via need(); map pointer valid until unmap; handle/pointer parameters are freshly created locals valid for the duration of this call.
            unsafe {
                free_memory(dev, memory, std::ptr::null());
            }
            cleanup_buffer(buffer);
            return Err(VulkanError::new(
                res,
                "Failed to map memory for Vulkan buffer",
            ));
        }
        // invariant: `dst` is a mapped HOST_COHERENT region of exactly `size`
        // bytes, valid until unmap; `data.len() == size` by construction.
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), dst, data.len());
            unmap_memory(dev, memory);
        }

        Ok(Self {
            buffer: handle(buffer, move |b: vk::Buffer| {
                // invariant: `dev` is the creating device; deleter runs on
                // last owning clone drop.
                unsafe { destroy_buffer(dev, b, std::ptr::null()) };
            }),
            memory: handle(memory, move |m: vk::DeviceMemory| {
                // invariant: fn pointer validated via need(); map pointer valid until unmap; handle/pointer parameters are freshly created locals valid for the duration of this call.
                unsafe { free_memory(dev, m, std::ptr::null()) };
            }),
            size: size as usize,
        })
    }

    pub fn handle(&self) -> vk::Buffer {
        // invariant: valid while any clone of this Buffer is alive.
        unsafe { self.buffer.handle() }
    }

    /// Backing memory, for callers that map it themselves (the shader parity
    /// tests read a result buffer back this way).
    pub fn get_memory(&self) -> vk::DeviceMemory {
        // invariant: valid while any clone of this Buffer is alive; `new`
        // unmapped it, so a later `vkMapMemory` on it is legal.
        unsafe { self.memory.handle() }
    }

    pub const fn get_size(&self) -> usize {
        self.size
    }
}
