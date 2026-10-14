use ash::vk;

use crate::fgi::core::buffer::Buffer;
use crate::fgi::core::commandbuffer::CommandBuffer;
use crate::fgi::core::descriptorset::DescriptorSet;
use crate::fgi::core::image::Image;
use crate::fgi::core::pipeline::Pipeline;
use crate::fgi::core::sampler::Sampler;
use crate::fgi::core::shadermodule::ShaderModule;
use crate::fgi::error::Result;
use crate::fgi::pass::{EngineCtx, internal_image, unknown};
use crate::fgi::utils::BarrierBuilder;

/// Compute shader descriptor-type table for one gamma step, mirroring the
/// C++ `getShader` call for "gamma0".."gamma4".
pub(crate) fn gamma_shader_table(step: usize) -> &'static [(usize, vk::DescriptorType)] {
    match step {
        0 => &[
            (1, vk::DescriptorType::UNIFORM_BUFFER),
            (2, vk::DescriptorType::SAMPLER),
            (5, vk::DescriptorType::SAMPLED_IMAGE),
            (3, vk::DescriptorType::STORAGE_IMAGE),
        ],
        1 => &[
            (1, vk::DescriptorType::SAMPLER),
            (3, vk::DescriptorType::SAMPLED_IMAGE),
            (2, vk::DescriptorType::STORAGE_IMAGE),
        ],
        2..=3 => &[
            (1, vk::DescriptorType::SAMPLER),
            (2, vk::DescriptorType::SAMPLED_IMAGE),
            (2, vk::DescriptorType::STORAGE_IMAGE),
        ],
        _ => &[
            (1, vk::DescriptorType::UNIFORM_BUFFER),
            (2, vk::DescriptorType::SAMPLER),
            (4, vk::DescriptorType::SAMPLED_IMAGE),
            (1, vk::DescriptorType::STORAGE_IMAGE),
        ],
    }
}

/// Per-generation-slot state of the gamma chain: one constant buffer with the
/// pass timestamp plus the five descriptor sets it feeds.
#[derive(Clone)]
struct GammaPass {
    #[allow(dead_code)]
    buffer: Buffer,
    first_descriptor_sets: [DescriptorSet; 3],
    descriptor_sets: [DescriptorSet; 4],
}

/// Gamma pass, C++-reference mirror: refines the beta pyramid back up with
/// the previous (optional) gamma output and produces the full-res composite.
#[derive(Clone)]
pub struct Gamma {
    pipelines: [Pipeline; 5],
    #[allow(dead_code)]
    samplers: [Sampler; 3],

    in_imgs1: [[Image; 2]; 3],
    in_img2: Image,
    opt_img: Option<Image>,
    temp_imgs1: [Image; 3],
    temp_imgs2: [Image; 2],
    out_img: Image,
    passes: Vec<GammaPass>,
}

impl Gamma {
    pub fn new(
        vk: &EngineCtx<'_>,
        in_imgs1: [[Image; 2]; 3],
        in_img2: Image,
        opt_img: Option<Image>,
    ) -> Result<Self> {
        let device = &vk.device;

        // create resources
        let mut shader_modules: Vec<ShaderModule> = Vec::with_capacity(5);
        let mut pipelines: Vec<Pipeline> = Vec::with_capacity(5);
        for step in 0..5 {
            shader_modules.push(vk.shaders.get_shader(
                device,
                &format!("gamma{step}"),
                gamma_shader_table(step),
            )?);
            pipelines.push(vk.shaders.get_pipeline(device, &format!("gamma{step}"))?);
        }
        let samplers: [Sampler; 3] = [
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
            vk.resources.get_sampler(
                device,
                vk::SamplerAddressMode::CLAMP_TO_EDGE,
                vk::CompareOp::ALWAYS,
                false,
            )?,
        ];

        // create internal images/outputs
        let extent = in_imgs1[0][0].get_extent();
        let mut temp_imgs1: Vec<Image> = Vec::with_capacity(3);
        for _ in 0..3 {
            temp_imgs1.push(internal_image(device, extent)?);
        }
        let mut temp_imgs2: Vec<Image> = Vec::with_capacity(2);
        for _ in 0..2 {
            temp_imgs2.push(internal_image(device, extent)?);
        }
        let temp_imgs1: [Image; 3] = temp_imgs1
            .try_into()
            .ok()
            .ok_or_else(|| unknown("gamma temp1"))?;
        let temp_imgs2: [Image; 2] = temp_imgs2
            .try_into()
            .ok()
            .ok_or_else(|| unknown("gamma temp2"))?;

        let out_img = Image::new(
            device,
            extent,
            vk::Format::R16G16B16A16_SFLOAT,
            vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED,
            vk::ImageAspectFlags::COLOR,
        )?;

        // hook up shaders
        let mut passes = Vec::with_capacity(vk.generation_count as usize);
        for pass_idx in 0..vk.generation_count {
            let pass_buffer = vk.resources.get_buffer(
                device,
                (pass_idx + 1) as f32 / (vk.generation_count + 1) as f32,
                opt_img.is_none(),
                false,
            )?;

            let mut first_descriptor_sets: Vec<DescriptorSet> = Vec::with_capacity(3);
            for i in 0..3 {
                let set = DescriptorSet::new(device, &vk.descriptor_pool, &shader_modules[0])?;
                set.update(device)
                    .add_buffer(vk::DescriptorType::UNIFORM_BUFFER, &pass_buffer)
                    .add_sampler(vk::DescriptorType::SAMPLER, &samplers[1])
                    .add_sampler(vk::DescriptorType::SAMPLER, &samplers[2])
                    .add_image_all(vk::DescriptorType::SAMPLED_IMAGE, &in_imgs1[(i + 2) % 3])
                    .add_image_all(vk::DescriptorType::SAMPLED_IMAGE, &in_imgs1[i % 3])
                    .add_image_opt(vk::DescriptorType::SAMPLED_IMAGE, opt_img.as_ref())
                    .add_image_all(vk::DescriptorType::STORAGE_IMAGE, &temp_imgs1)
                    .build()?;
                first_descriptor_sets.push(set);
            }

            let ds1 = DescriptorSet::new(device, &vk.descriptor_pool, &shader_modules[1])?;
            ds1.update(device)
                .add_sampler(vk::DescriptorType::SAMPLER, &samplers[0])
                .add_image_all(vk::DescriptorType::SAMPLED_IMAGE, &temp_imgs1)
                .add_image_all(vk::DescriptorType::STORAGE_IMAGE, &temp_imgs2)
                .build()?;

            let ds2 = DescriptorSet::new(device, &vk.descriptor_pool, &shader_modules[2])?;
            ds2.update(device)
                .add_sampler(vk::DescriptorType::SAMPLER, &samplers[0])
                .add_image_all(vk::DescriptorType::SAMPLED_IMAGE, &temp_imgs2)
                .add_image(vk::DescriptorType::STORAGE_IMAGE, &temp_imgs1[0])
                .add_image(vk::DescriptorType::STORAGE_IMAGE, &temp_imgs1[1])
                .build()?;

            let ds3 = DescriptorSet::new(device, &vk.descriptor_pool, &shader_modules[3])?;
            ds3.update(device)
                .add_sampler(vk::DescriptorType::SAMPLER, &samplers[0])
                .add_image(vk::DescriptorType::SAMPLED_IMAGE, &temp_imgs1[0])
                .add_image(vk::DescriptorType::SAMPLED_IMAGE, &temp_imgs1[1])
                .add_image_all(vk::DescriptorType::STORAGE_IMAGE, &temp_imgs2)
                .build()?;

            let ds4 = DescriptorSet::new(device, &vk.descriptor_pool, &shader_modules[4])?;
            ds4.update(device)
                .add_buffer(vk::DescriptorType::UNIFORM_BUFFER, &pass_buffer)
                .add_sampler(vk::DescriptorType::SAMPLER, &samplers[0])
                .add_sampler(vk::DescriptorType::SAMPLER, &samplers[2])
                .add_image_all(vk::DescriptorType::SAMPLED_IMAGE, &temp_imgs2)
                .add_image_opt(vk::DescriptorType::SAMPLED_IMAGE, opt_img.as_ref())
                .add_image(vk::DescriptorType::SAMPLED_IMAGE, &in_img2)
                .add_image(vk::DescriptorType::STORAGE_IMAGE, &out_img)
                .build()?;

            passes.push(GammaPass {
                buffer: pass_buffer,
                first_descriptor_sets: first_descriptor_sets
                    .try_into()
                    .ok()
                    .ok_or_else(|| unknown("gamma first sets"))?,
                descriptor_sets: [ds1, ds2, ds3, ds4],
            });
        }

        Ok(Self {
            pipelines: pipelines
                .try_into()
                .ok()
                .ok_or_else(|| unknown("gamma pipes"))?,
            samplers,
            in_imgs1,
            in_img2,
            opt_img,
            temp_imgs1,
            temp_imgs2,
            out_img,
            passes,
        })
    }

    pub fn dispatch(&self, buf: &CommandBuffer, frame_count: u64, pass_idx: u64) -> Result<()> {
        let Some(pass) = self.passes.get(pass_idx as usize) else {
            return Err(unknown(&format!(
                "gamma pass index {pass_idx} out of range"
            )));
        };

        // first shader
        let extent = self.temp_imgs1[0].get_extent();
        let threads_x = (extent.width + 7) >> 3;
        let threads_y = (extent.height + 7) >> 3;

        BarrierBuilder::new(buf)
            .add_w2r_all(&self.in_imgs1[((frame_count + 2) % 3) as usize])
            .add_w2r_all(&self.in_imgs1[(frame_count % 3) as usize])
            .add_w2r_opt(self.opt_img.as_ref())
            .add_r2w_all(&self.temp_imgs1)
            .build()?;

        self.pipelines[0].bind(buf)?;
        pass.first_descriptor_sets[(frame_count % 3) as usize].bind(
            buf.posts(),
            buf,
            &self.pipelines[0],
        )?;
        buf.dispatch(threads_x, threads_y, 1)?;

        // second shader
        BarrierBuilder::new(buf)
            .add_w2r_all(&self.temp_imgs1)
            .add_r2w_all(&self.temp_imgs2)
            .build()?;

        self.pipelines[1].bind(buf)?;
        pass.descriptor_sets[0].bind(buf.posts(), buf, &self.pipelines[1])?;
        buf.dispatch(threads_x, threads_y, 1)?;

        // third shader
        BarrierBuilder::new(buf)
            .add_w2r_all(&self.temp_imgs2)
            .add_r2w(&self.temp_imgs1[0])
            .add_r2w(&self.temp_imgs1[1])
            .build()?;

        self.pipelines[2].bind(buf)?;
        pass.descriptor_sets[1].bind(buf.posts(), buf, &self.pipelines[2])?;
        buf.dispatch(threads_x, threads_y, 1)?;

        // fourth shader
        BarrierBuilder::new(buf)
            .add_w2r(&self.temp_imgs1[0])
            .add_w2r(&self.temp_imgs1[1])
            .add_r2w_all(&self.temp_imgs2)
            .build()?;

        self.pipelines[3].bind(buf)?;
        pass.descriptor_sets[2].bind(buf.posts(), buf, &self.pipelines[3])?;
        buf.dispatch(threads_x, threads_y, 1)?;

        // fifth shader
        BarrierBuilder::new(buf)
            .add_w2r_all(&self.temp_imgs2)
            .add_w2r_opt(self.opt_img.as_ref())
            .add_w2r(&self.in_img2)
            .add_r2w(&self.out_img)
            .build()?;

        self.pipelines[4].bind(buf)?;
        pass.descriptor_sets[3].bind(buf.posts(), buf, &self.pipelines[4])?;
        buf.dispatch(threads_x, threads_y, 1)
    }

    pub fn get_out_image(&self) -> &Image {
        &self.out_img
    }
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
            gamma_shader_table(0),
            gamma_shader_table(1),
            gamma_shader_table(2),
            gamma_shader_table(3),
            gamma_shader_table(4),
        ];
        let expected: [&[(usize, vk::DescriptorType)]; 5] = [
            &[
                (1, vk::DescriptorType::UNIFORM_BUFFER),
                (2, vk::DescriptorType::SAMPLER),
                (5, vk::DescriptorType::SAMPLED_IMAGE),
                (3, vk::DescriptorType::STORAGE_IMAGE),
            ],
            &[
                (1, vk::DescriptorType::SAMPLER),
                (3, vk::DescriptorType::SAMPLED_IMAGE),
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
                (2, vk::DescriptorType::SAMPLER),
                (4, vk::DescriptorType::SAMPLED_IMAGE),
                (1, vk::DescriptorType::STORAGE_IMAGE),
            ],
        ];
        for (t, e) in tables.iter().zip(expected.iter()) {
            assert_eq!(expand(t), expand(e));
        }
    }
}
