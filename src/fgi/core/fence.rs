use ash::vk;
use ash::vk::Handle as _;

use crate::fgi::core::{Handle, handle};
use crate::fgi::device::Device;
use crate::fgi::error::{Result, VulkanError};
use crate::fgi::forward::need;

/// Vulkan fence wrapper, C++-reference mirror.
#[derive(Clone)]
pub struct Fence {
    fence: Handle<vk::Fence>,
}

impl Fence {
    pub fn new(device: &Device) -> Result<Self> {
        let posts = device.posts();
        let create_fence = need(posts, posts.create_fence, "vkCreateFence")?;
        let destroy_fence = need(posts, posts.destroy_fence, "vkDestroyFence")?;
        let dev = device.handle();

        let create_info = vk::FenceCreateInfo::default();
        let mut fence = vk::Fence::null();
        // invariant: fn pointer validated via need(); out-pointer local; handle/pointer parameters are freshly created locals valid for the duration of this call.
        let res = unsafe { create_fence(dev, &create_info, std::ptr::null(), &mut fence) };
        if res != vk::Result::SUCCESS || fence.is_null() {
            return Err(VulkanError::new(res, "Unable to create fence"));
        }

        Ok(Self {
            fence: handle(fence, move |f: vk::Fence| {
                // invariant: `dev` is the creating device; deleter runs on
                // last owning clone drop, as in the shared_ptr rows.
                unsafe { destroy_fence(dev, f, std::ptr::null()) };
            }),
        })
    }

    pub fn handle(&self) -> vk::Fence {
        // invariant: valid while any clone of this Fence is alive.
        unsafe { self.fence.handle() }
    }

    pub fn reset(&self, device: &Device) -> Result<()> {
        let reset_fences = need(device.posts(), device.posts().reset_fences, "vkResetFences")?;
        let mut fence = self.handle();
        // invariant: fn pointer validated via need(); out-pointer local; handle/pointer parameters are freshly created locals valid for the duration of this call.
        let res = unsafe { reset_fences(device.handle(), 1, &mut fence as *mut vk::Fence) };
        if res != vk::Result::SUCCESS {
            return Err(VulkanError::new(res, "Unable to reset fence"));
        }
        Ok(())
    }

    /// Wait for the fence; `Ok(false)` on `VK_TIMEOUT`.
    pub fn wait(&self, device: &Device, timeout: u64) -> Result<bool> {
        let wait_for_fences = need(
            device.posts(),
            device.posts().wait_for_fences,
            "vkWaitForFences",
        )?;
        let mut fence = self.handle();
        // invariant: fn pointer validated via need(); out-pointer local; handle/pointer parameters are freshly created locals valid for the duration of this call.
        let res = unsafe {
            wait_for_fences(
                device.handle(),
                1,
                &mut fence as *mut vk::Fence,
                vk::TRUE,
                timeout,
            )
        };
        if res != vk::Result::SUCCESS && res != vk::Result::TIMEOUT {
            return Err(VulkanError::new(res, "Unable to wait for fence"));
        }
        Ok(res == vk::Result::SUCCESS)
    }
}
