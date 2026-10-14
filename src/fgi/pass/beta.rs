use ash::vk;

use crate::fgi::core::buffer::Buffer;
use crate::fgi::core::commandbuffer::CommandBuffer;
use crate::fgi::core::descriptorset::DescriptorSet;
use crate::fgi::core::image::Image;
use crate::fgi::core::pipeline::Pipeline;
use crate::fgi::core::sampler::Sampler;
use crate::fgi::core::shadermodule::ShaderModule;
use crate::fgi::device::Device;
use crate::fgi::error::Result;
use crate::fgi::pass::{EngineCtx, internal_image, unknown};
use crate::fgi::utils::BarrierBuilder;

/// Compute shader descriptor-type table for one beta step, mirroring the
/// C++ `getShader` call for "beta0".."beta4".
pub(crate) fn beta_shader_table(step: usize) -> &'static [(usize, vk::DescriptorType)] {
    match step {
        0 => &[
            (1, vk::DescriptorType::SAMPLER),
            (6, vk::DescriptorType::SAMPLED_IMAGE),
            (2, vk::DescriptorType::STORAGE_IMAGE),
        ],
        1..=3 => &[
            (1, vk::DescriptorType::SAMPLER),
            (2, vk::DescriptorType::SAMPLED_IMAGE),
            (2, vk::DescriptorType::STORAGE_IMAGE),
        ],
        _ => &[
            (1, vk::DescriptorType::UNIFORM_BUFFER),
            (1, vk::DescriptorType::SAMPLER),
            (2, vk::DescriptorType::SAMPLED_IMAGE),
            (6, vk::DescriptorType::STORAGE_IMAGE),
        ],
    }
}

/// Beta pass, C++-reference mirror: combines the three alpha output pairs
/// into a six-deep pyramid of rotated composite outputs.
#[derive(Clone)]
pub struct Beta {
    pipelines: [Pipeline; 5],
    #[allow(dead_code)]
    samplers: [Sampler; 2],
    #[allow(dead_code)]
    buffer: Buffer,
    first_descriptor_sets: [DescriptorSet; 3],
    descriptor_sets: [DescriptorSet; 4],

    in_imgs: [[Image; 2]; 3],
    temp_imgs1: [Image; 2],
    temp_imgs2: [Image; 2],
    out_imgs: [Image; 6],
}

impl Beta {
    pub fn new(vk: &EngineCtx<'_>, in_imgs: [[Image; 2]; 3]) -> Result<Self> {
        let device = &vk.device;

        // create resources
        let mut shader_modules: Vec<ShaderModule> = Vec::with_capacity(5);
        let mut pipelines: Vec<Pipeline> = Vec::with_capacity(5);
        for step in 0..5 {
            shader_modules.push(vk.shaders.get_shader(
                device,
                &format!("beta{step}"),
                beta_shader_table(step),
            )?);
            pipelines.push(vk.shaders.get_pipeline(device, &format!("beta{step}"))?);
        }
        let samplers: [Sampler; 2] = [
            vk.resources.get_sampler(
                device,
                vk::SamplerAddressMode::CLAMP_TO_BORDER,
                vk::CompareOp::NEVER,
                false,
            )?,
            vk.resources.get_sampler(
                device,
                vk::SamplerAddressMode::CLAMP_TO_BORDER,
                vk::CompareOp::NEVER,
                true,
            )?,
        ];
        let mut first_descriptor_sets: Vec<DescriptorSet> = Vec::with_capacity(3);
        for _ in 0..3 {
            first_descriptor_sets.push(DescriptorSet::new(
                device,
                &vk.descriptor_pool,
                &shader_modules[0],
            )?);
        }
        let mut descriptor_sets: Vec<DescriptorSet> = Vec::with_capacity(4);
        for i in 0..4 {
            descriptor_sets.push(DescriptorSet::new(
                device,
                &vk.descriptor_pool,
                &shader_modules[i + 1],
            )?);
        }
        let buffer = vk.resources.get_buffer(device, 0.5, false, false)?;

        // create internal images/outputs
        let extent = in_imgs[0][0].get_extent();
        let mut temp_imgs1: Vec<Image> = Vec::with_capacity(2);
        let mut temp_imgs2: Vec<Image> = Vec::with_capacity(2);
        for _ in 0..2 {
            temp_imgs1.push(internal_image(device, extent)?);
            temp_imgs2.push(internal_image(device, extent)?);
        }
        let temp_imgs1: [Image; 2] = temp_imgs1
            .try_into()
            .ok()
            .ok_or_else(|| unknown("beta temp1"))?;
        let temp_imgs2: [Image; 2] = temp_imgs2
            .try_into()
            .ok()
            .ok_or_else(|| unknown("beta temp2"))?;

        let mut out_imgs: Vec<Image> = Vec::with_capacity(6);
        for i in 0..6 {
            out_imgs.push(vk_image_extent(device, extent, i)?);
        }
        let out_imgs: [Image; 6] = out_imgs
            .try_into()
            .ok()
            .ok_or_else(|| unknown("beta out"))?;
        // hook up shaders
        for i in 0..3 {
            first_descriptor_sets[i]
                .update(device)
                .add_sampler(vk::DescriptorType::SAMPLER, &samplers[1])
                .add_image_all(vk::DescriptorType::SAMPLED_IMAGE, &in_imgs[(i + 1) % 3])
                .add_image_all(vk::DescriptorType::SAMPLED_IMAGE, &in_imgs[(i + 2) % 3])
                .add_image_all(vk::DescriptorType::SAMPLED_IMAGE, &in_imgs[i % 3])
                .add_image_all(vk::DescriptorType::STORAGE_IMAGE, &temp_imgs1)
                .build()?;
        }
        descriptor_sets[0]
            .update(device)
            .add_sampler(vk::DescriptorType::SAMPLER, &samplers[0])
            .add_image_all(vk::DescriptorType::SAMPLED_IMAGE, &temp_imgs1)
            .add_image_all(vk::DescriptorType::STORAGE_IMAGE, &temp_imgs2)
            .build()?;
        descriptor_sets[1]
            .update(device)
            .add_sampler(vk::DescriptorType::SAMPLER, &samplers[0])
            .add_image_all(vk::DescriptorType::SAMPLED_IMAGE, &temp_imgs2)
            .add_image_all(vk::DescriptorType::STORAGE_IMAGE, &temp_imgs1)
            .build()?;
        descriptor_sets[2]
            .update(device)
            .add_sampler(vk::DescriptorType::SAMPLER, &samplers[0])
            .add_image_all(vk::DescriptorType::SAMPLED_IMAGE, &temp_imgs1)
            .add_image_all(vk::DescriptorType::STORAGE_IMAGE, &temp_imgs2)
            .build()?;
        descriptor_sets[3]
            .update(device)
            .add_buffer(vk::DescriptorType::UNIFORM_BUFFER, &buffer)
            .add_sampler(vk::DescriptorType::SAMPLER, &samplers[0])
            .add_image_all(vk::DescriptorType::SAMPLED_IMAGE, &temp_imgs2)
            .add_image_all(vk::DescriptorType::STORAGE_IMAGE, &out_imgs)
            .build()?;

        Ok(Self {
            pipelines: pipelines
                .try_into()
                .ok()
                .ok_or_else(|| unknown("beta pipes"))?,
            samplers,
            buffer,
            first_descriptor_sets: first_descriptor_sets
                .try_into()
                .ok()
                .ok_or_else(|| unknown("beta first sets"))?,
            descriptor_sets: descriptor_sets
                .try_into()
                .ok()
                .ok_or_else(|| unknown("beta sets"))?,
            in_imgs,
            temp_imgs1,
            temp_imgs2,
            out_imgs,
        })
    }

    pub fn dispatch(&self, buf: &CommandBuffer, frame_count: u64) -> Result<()> {
        // first pass
        let extent = self.temp_imgs1[0].get_extent();
        let mut threads_x = (extent.width + 7) >> 3;
        let mut threads_y = (extent.height + 7) >> 3;

        BarrierBuilder::new(buf)
            .add_w2r_all(&self.in_imgs[0])
            .add_w2r_all(&self.in_imgs[1])
            .add_w2r_all(&self.in_imgs[2])
            .add_r2w_all(&self.temp_imgs1)
            .build()?;

        self.pipelines[0].bind(buf)?;
        self.first_descriptor_sets[(frame_count % 3) as usize].bind(
            buf.posts(),
            buf,
            &self.pipelines[0],
        )?;
        buf.dispatch(threads_x, threads_y, 1)?;

        // second pass
        BarrierBuilder::new(buf)
            .add_w2r_all(&self.temp_imgs1)
            .add_r2w_all(&self.temp_imgs2)
            .build()?;

        self.pipelines[1].bind(buf)?;
        self.descriptor_sets[0].bind(buf.posts(), buf, &self.pipelines[1])?;
        buf.dispatch(threads_x, threads_y, 1)?;

        // third pass
        BarrierBuilder::new(buf)
            .add_w2r_all(&self.temp_imgs2)
            .add_r2w_all(&self.temp_imgs1)
            .build()?;

        self.pipelines[2].bind(buf)?;
        self.descriptor_sets[1].bind(buf.posts(), buf, &self.pipelines[2])?;
        buf.dispatch(threads_x, threads_y, 1)?;

        // fourth pass
        BarrierBuilder::new(buf)
            .add_w2r_all(&self.temp_imgs1)
            .add_r2w_all(&self.temp_imgs2)
            .build()?;

        self.pipelines[3].bind(buf)?;
        self.descriptor_sets[2].bind(buf.posts(), buf, &self.pipelines[3])?;
        buf.dispatch(threads_x, threads_y, 1)?;

        // fifth pass
        threads_x = (extent.width + 31) >> 5;
        threads_y = (extent.height + 31) >> 5;

        BarrierBuilder::new(buf)
            .add_w2r_all(&self.temp_imgs2)
            .add_r2w_all(&self.out_imgs)
            .build()?;

        self.pipelines[4].bind(buf)?;
        self.descriptor_sets[3].bind(buf.posts(), buf, &self.pipelines[4])?;
        buf.dispatch(threads_x, threads_y, 1)
    }

    pub fn get_out_images(&self) -> &[Image; 6] {
        &self.out_imgs
    }
}

fn vk_image_extent(device: &Device, extent: vk::Extent2D, i: u32) -> Result<Image> {
    Image::new(
        device,
        vk::Extent2D {
            width: extent.width >> i,
            height: extent.height >> i,
        },
        vk::Format::R8_UNORM,
        vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED,
        vk::ImageAspectFlags::COLOR,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn expand(types: &[(usize, vk::DescriptorType)]) -> Vec<(usize, vk::DescriptorType)> {
        types.to_vec()
    }

    #[test]
    fn descriptor_tables_match_reference() {
        let tables: [&[(usize, vk::DescriptorType)]; 5] = [
            beta_shader_table(0),
            beta_shader_table(1),
            beta_shader_table(2),
            beta_shader_table(3),
            beta_shader_table(4),
        ];
        let expected: [&[(usize, vk::DescriptorType)]; 5] = [
            &[
                (1, vk::DescriptorType::SAMPLER),
                (6, vk::DescriptorType::SAMPLED_IMAGE),
                (2, vk::DescriptorType::STORAGE_IMAGE),
            ],
            &[
                (1, vk::DescriptorType::SAMPLER),
                (2, vk::DescriptorType::SAMPLED_IMAGE),
                (2, vk::DescriptorType::STORAGE_IMAGE),
            ],
            &[
                (1, vk::DescriptorType::SAMPLER),
                (2, vk::DescriptorType::SAMPLED_IMAGE),
                (2, vk::DescriptorType::STORAGE_IMAGE),
            ],
            &[
                (1, vk::DescriptorType::SAMPLER),
                (2, vk::DescriptorType::SAMPLED_IMAGE),
                (2, vk::DescriptorType::STORAGE_IMAGE),
            ],
            &[
                (1, vk::DescriptorType::UNIFORM_BUFFER),
                (1, vk::DescriptorType::SAMPLER),
                (2, vk::DescriptorType::SAMPLED_IMAGE),
                (6, vk::DescriptorType::STORAGE_IMAGE),
            ],
        ];
        for (t, e) in tables.iter().zip(expected.iter()) {
            assert_eq!(expand(t), expand(e));
        }
    }
}
