pub mod alpha;
pub mod beta;
pub mod delta;
pub mod gamma;
pub mod generate;
pub mod mipmaps;
pub mod tiny;

use ash::vk;

use crate::fgi::core::commandpool::CommandPool;
use crate::fgi::core::descriptorpool::DescriptorPool;
use crate::fgi::core::image::Image;
use crate::fgi::device::Device;
use crate::fgi::error::{Result, VulkanError};
use crate::fgi::pool::resource::ResourcePool;
use crate::fgi::pool::shader::ShaderPool;

/// Shared engine-side state that every shader pass needs at construction,
/// mirroring the C++ `Vulkan` aggregate struct (device + pools + generation
/// parameters). Task 7 (`fgi::context`) owns the only real instance and
/// derives this aggregate from its `EngineState` for each Context operation;
/// the shader/resource pools are borrowed shared (single caches like the C++
/// namespace-scope statics), the device/pools are `Clone` value wrappers, so
/// no borrow of the `EngineState` itself outlives a present call.
pub struct EngineCtx<'a> {
    pub device: Device,
    pub command_pool: CommandPool,
    pub descriptor_pool: DescriptorPool,
    pub generation_count: u64,
    pub flow_scale: f32,
    pub is_hdr: bool,
    pub model: crate::fgi::context::Model,
    pub shaders: &'a ShaderPool,
    pub resources: &'a ResourcePool,
}

/// Internal non-fd image with the C++ default-argument shape:
/// `Core::Image(device, extent)` = R8G8B8A8_UNORM, STORAGE | SAMPLED, COLOR.
pub(crate) fn internal_image(device: &Device, extent: vk::Extent2D) -> Result<Image> {
    Image::new(
        device,
        extent,
        vk::Format::R8G8B8A8_UNORM,
        vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED,
        vk::ImageAspectFlags::COLOR,
    )
}

pub(crate) fn unknown(msg: &str) -> VulkanError {
    VulkanError::new(vk::Result::ERROR_UNKNOWN, msg)
}
