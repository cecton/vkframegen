use std::sync::Arc;

use ash::vk;
use ash::vk::Handle as _;

use crate::fgi::core::{handle, Handle};
use crate::fgi::device::Device;
use crate::fgi::error::{Result, VulkanError};
use crate::fgi::forward::need;

/// Vulkan descriptor pool wrapper mirroring `LSFG::Core::DescriptorPool`
/// (FREE_DESCRIPTOR_SET flag, arbitrary 4096-per-type / 16384-set limits as
/// in the reference).
#[derive(Clone)]
pub struct DescriptorPool {
    descriptor_pool: Handle<vk::DescriptorPool>,
}

impl DescriptorPool {
    pub fn new(device: &Device) -> Result<Self> {
        let posts = device.posts();
        let create_descriptor_pool = need(
            posts,
            posts.create_descriptor_pool,
            "vkCreateDescriptorPool",
        )?;
        let destroy_descriptor_pool = need(
            posts,
            posts.destroy_descriptor_pool,
            "vkDestroyDescriptorPool",
        )?;
        let dev = device.handle();

        let pools = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::SAMPLER,
                descriptor_count: 4096,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::SAMPLED_IMAGE,
                descriptor_count: 4096,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_IMAGE,
                descriptor_count: 4096,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::UNIFORM_BUFFER,
                descriptor_count: 4096,
            },
        ];
        let create_info = vk::DescriptorPoolCreateInfo {
            flags: vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET,
            max_sets: 16384,
            pool_size_count: pools.len() as u32,
            p_pool_sizes: pools.as_ptr(),
            ..Default::default()
        };
        let mut pool = vk::DescriptorPool::null();
        // invariant: fn pointer validated via need(); out-param only used this call; handle/pointer parameters are freshly created locals valid for the duration of this call.
        let res = unsafe { create_descriptor_pool(dev, &create_info, std::ptr::null(), &mut pool) };
        if res != vk::Result::SUCCESS || pool.is_null() {
            return Err(VulkanError::new(res, "Unable to create descriptor pool"));
        }

        Ok(Self {
            descriptor_pool: handle(pool, move |p: vk::DescriptorPool| {
                // invariant: `dev` is the creating device; the deleter runs on
                // last owning clone drop.
                unsafe { destroy_descriptor_pool(dev, p, std::ptr::null()) };
            }),
        })
    }

    pub fn handle(&self) -> vk::DescriptorPool {
        // invariant: valid while any clone of this DescriptorPool is alive.
        unsafe { self.descriptor_pool.handle() }
    }

    /// Owning-handle clone for deleter keep-alive: callers whose deleters
    /// free resources allocated from this pool capture this `Arc` clone so
    /// pool destruction cannot precede their frees (C++ `[pool = pool]`
    /// capture equivalent).
    pub fn shared(&self) -> Handle<vk::DescriptorPool> {
        Arc::clone(&self.descriptor_pool)
    }
}
