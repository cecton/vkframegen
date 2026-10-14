use ash::vk;
use ash::vk::Handle as _;

use crate::fgi::core::{handle, Handle};
use crate::fgi::device::Device;
use crate::fgi::error::{Result, VulkanError};
use crate::fgi::forward::need;

/// Vulkan sampler wrapper mirroring `LSFG::Core::Sampler`: linear filter,
/// mip-linear, chosen address mode + compare op, white/transparent border.
#[derive(Clone)]
pub struct Sampler {
    sampler: Handle<vk::Sampler>,
}

impl Sampler {
    pub fn new(
        device: &Device,
        mode: vk::SamplerAddressMode,
        compare: vk::CompareOp,
        is_white: bool,
    ) -> Result<Self> {
        let posts = device.posts();
        let create_sampler = need(posts, posts.create_sampler, "vkCreateSampler")?;
        let destroy_sampler = need(posts, posts.destroy_sampler, "vkDestroySampler")?;
        let dev = device.handle();

        let create_info = vk::SamplerCreateInfo {
            mag_filter: vk::Filter::LINEAR,
            min_filter: vk::Filter::LINEAR,
            mipmap_mode: vk::SamplerMipmapMode::LINEAR,
            address_mode_u: mode,
            address_mode_v: mode,
            address_mode_w: mode,
            compare_op: compare,
            max_lod: vk::LOD_CLAMP_NONE,
            border_color: if is_white {
                vk::BorderColor::FLOAT_OPAQUE_WHITE
            } else {
                vk::BorderColor::FLOAT_TRANSPARENT_BLACK
            },
            ..Default::default()
        };
        let mut sampler = vk::Sampler::null();
        // invariant: fn pointer validated via need(); out-param only used this call; handle/pointer parameters are freshly created locals valid for the duration of this call.
        let res = unsafe { create_sampler(dev, &create_info, std::ptr::null(), &mut sampler) };
        if res != vk::Result::SUCCESS || sampler.is_null() {
            return Err(VulkanError::new(res, "Unable to create sampler"));
        }

        Ok(Self {
            sampler: handle(sampler, move |s: vk::Sampler| {
                // invariant: `dev` is the creating device; deleter runs on
                // last owning clone drop.
                unsafe { destroy_sampler(dev, s, std::ptr::null()) };
            }),
        })
    }

    pub fn handle(&self) -> vk::Sampler {
        // invariant: valid while any clone of this Sampler is alive.
        unsafe { self.sampler.handle() }
    }
}
