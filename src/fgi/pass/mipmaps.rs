use ash::vk;

use crate::fgi::core::buffer::Buffer;
use crate::fgi::core::commandbuffer::CommandBuffer;
use crate::fgi::core::descriptorset::DescriptorSet;
use crate::fgi::core::image::Image;
use crate::fgi::core::pipeline::Pipeline;
use crate::fgi::core::sampler::Sampler;
use crate::fgi::error::Result;
use crate::fgi::pass::EngineCtx;
use crate::fgi::utils::BarrierBuilder;

/// Descriptor-type table, mirroring the C++ `getShader("mipmaps")` call.
pub(crate) fn input_for_frame<'a>(
    frame_count: u64,
    even: &'a Image,
    odd: &'a Image,
) -> &'a Image {
    if frame_count.is_multiple_of(2) { even } else { odd }
}

pub(crate) fn mipmaps_shader_table() -> &'static [(usize, vk::DescriptorType)] {
    &[
        (1, vk::DescriptorType::UNIFORM_BUFFER),
        (1, vk::DescriptorType::SAMPLER),
        (1, vk::DescriptorType::SAMPLED_IMAGE),
        (7, vk::DescriptorType::STORAGE_IMAGE),
    ]
}

/// Mipmaps pass, C++-reference mirror: builds a 7-deep mipmap chain of the
/// flow field at `flowScale`-divided extents, alternating between two input
/// images per frame parity.
#[derive(Clone)]
pub struct Mipmaps {
    pipeline: Pipeline,
    #[allow(dead_code)]
    buffer: Buffer,
    #[allow(dead_code)]
    sampler: Sampler,
    descriptor_sets: [DescriptorSet; 2],

    in_img_0: Image,
    in_img_1: Image,
    out_imgs: [Image; 7],
}

impl Mipmaps {
    pub fn new(vk: &EngineCtx<'_>, in_img_0: Image, in_img_1: Image) -> Result<Self> {
        let device = &vk.device;

        let shader_module = vk
            .shaders
            .get_shader(device, "mipmaps", mipmaps_shader_table())?;
        let pipeline = vk.shaders.get_pipeline(device, "mipmaps")?;
        let buffer = vk.resources.get_buffer(device, 0.0, false, false)?;
        let sampler = vk.resources.get_sampler(
            device,
            vk::SamplerAddressMode::CLAMP_TO_BORDER,
            vk::CompareOp::NEVER,
            false,
        )?;
        let descriptor_sets: [DescriptorSet; 2] = [
            DescriptorSet::new(device, &vk.descriptor_pool, &shader_module)?,
            DescriptorSet::new(device, &vk.descriptor_pool, &shader_module)?,
        ];

        let flow_extent = vk::Extent2D {
            width: (in_img_0.get_extent().width as f32 / vk.flow_scale) as u32,
            height: (in_img_0.get_extent().height as f32 / vk.flow_scale) as u32,
        };
        let mut out_imgs: Vec<Image> = Vec::with_capacity(7);
        for i in 0..7 {
            out_imgs.push(Image::new(
                device,
                vk::Extent2D {
                    width: flow_extent.width >> i,
                    height: flow_extent.height >> i,
                },
                vk::Format::R8_UNORM,
                vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED,
                vk::ImageAspectFlags::COLOR,
            )?);
        }
        let out_imgs: [Image; 7] = out_imgs.try_into().ok().ok_or_else(|| {
            crate::fgi::error::VulkanError::new(
                vk::Result::ERROR_UNKNOWN,
                "Mipmaps output image chain incomplete",
            )
        })?;

        // hook up shaders: for each frame parity, the sampled input is the
        // matching next-frame image (C++ fc % 2 == 0 ? in0 : in1).
        for (fc, descriptor_set) in descriptor_sets.iter().enumerate() {
            descriptor_set
                .update(device)
                .add_buffer(vk::DescriptorType::UNIFORM_BUFFER, &buffer)
                .add_sampler(vk::DescriptorType::SAMPLER, &sampler)
                .add_image(
                    vk::DescriptorType::SAMPLED_IMAGE,
                    if fc % 2 == 0 { &in_img_0 } else { &in_img_1 },
                )
                .add_image_all(vk::DescriptorType::STORAGE_IMAGE, &out_imgs)
                .build()?;
        }

        Ok(Self {
            pipeline: pipeline.clone(),
            buffer,
            sampler,
            descriptor_sets,
            in_img_0,
            in_img_1,
            out_imgs,
        })
    }

    pub fn dispatch(&self, buf: &CommandBuffer, frame_count: u64) -> Result<()> {
        let flow_extent = self.out_imgs[0].get_extent();
        let threads_x = (flow_extent.width + 63) >> 6;
        let threads_y = (flow_extent.height + 63) >> 6;

        BarrierBuilder::new(buf)
            .add_w2r(input_for_frame(frame_count, &self.in_img_0, &self.in_img_1))
            .add_r2w_all(&self.out_imgs)
            .build()?;

        self.pipeline.bind(buf)?;
        self.descriptor_sets[(frame_count % 2) as usize].bind(buf.posts(), buf, &self.pipeline)?;
        buf.dispatch(threads_x, threads_y, 1)
    }

    pub fn get_out_images(&self) -> &[Image; 7] {
        &self.out_imgs
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn expand(types: &[(usize, vk::DescriptorType)]) -> Vec<vk::DescriptorType> {
        types
            .iter()
            .flat_map(|(n, t)| std::iter::repeat_n(*t, *n))
            .collect()
    }

    #[test]
    fn descriptor_table_matches_reference() {
        assert_eq!(
            expand(mipmaps_shader_table()),
            vec![
                vk::DescriptorType::UNIFORM_BUFFER,
                vk::DescriptorType::SAMPLER,
                vk::DescriptorType::SAMPLED_IMAGE,
                vk::DescriptorType::STORAGE_IMAGE,
                vk::DescriptorType::STORAGE_IMAGE,
                vk::DescriptorType::STORAGE_IMAGE,
                vk::DescriptorType::STORAGE_IMAGE,
                vk::DescriptorType::STORAGE_IMAGE,
                vk::DescriptorType::STORAGE_IMAGE,
                vk::DescriptorType::STORAGE_IMAGE,
            ],
        );
    }
}
