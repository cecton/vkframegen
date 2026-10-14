use ash::vk;
use ash::vk::Handle as _;

use crate::fgi::core::{handle, Handle};
use crate::fgi::device::Device;
use crate::fgi::error::{Result, VulkanError};
use crate::fgi::forward::need;

/// Vulkan command pool wrapper mirroring `LSFG::Core::CommandPool`.
#[derive(Clone)]
pub struct CommandPool {
    command_pool: Handle<vk::CommandPool>,
}

impl CommandPool {
    pub fn new(device: &Device) -> Result<Self> {
        let posts = device.posts();
        let create_command_pool = need(posts, posts.create_command_pool, "vkCreateCommandPool")?;
        let destroy_command_pool = need(
            posts,
            posts.destroy_command_pool,
            "vkDestroyCommandPool",
        )?;
        let dev = device.handle();

        let create_info = vk::CommandPoolCreateInfo {
            queue_family_index: device.get_compute_family_idx(),
            ..Default::default()
        };
        let mut command_pool = vk::CommandPool::null();
        // invariant: fn pointer validated via need(); out-param only used this call; handle/pointer parameters are freshly created locals valid for the duration of this call.
        let res = unsafe { create_command_pool(dev, &create_info, std::ptr::null(), &mut command_pool) };
        if res != vk::Result::SUCCESS || command_pool.is_null() {
            return Err(VulkanError::new(res, "Unable to create command pool"));
        }

        Ok(Self {
            command_pool: handle(command_pool, move |p: vk::CommandPool| {
                // invariant: `dev` is the creating device; the deleter runs on
                // last owning clone drop.
                unsafe { destroy_command_pool(dev, p, std::ptr::null()) };
            }),
        })
    }

    pub fn handle(&self) -> vk::CommandPool {
        // invariant: valid while any clone of this CommandPool is alive.
        unsafe { self.command_pool.handle() }
    }
}
