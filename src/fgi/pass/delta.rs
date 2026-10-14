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

/// Compute shader descriptor-type table for one delta step, mirroring the
/// C++ `getShader` call for "delta0".."delta9".
pub(crate) fn delta_shader_table(step: usize) -> &'static [(usize, vk::DescriptorType)] {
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
        4 => &[
            (1, vk::DescriptorType::UNIFORM_BUFFER),
            (2, vk::DescriptorType::SAMPLER),
            (4, vk::DescriptorType::SAMPLED_IMAGE),
            (1, vk::DescriptorType::STORAGE_IMAGE),
        ],
        5 => &[
            (1, vk::DescriptorType::UNIFORM_BUFFER),
            (2, vk::DescriptorType::SAMPLER),
            (6, vk::DescriptorType::SAMPLED_IMAGE),
            (1, vk::DescriptorType::STORAGE_IMAGE),
        ],
        6..=8 => &[
            (1, vk::DescriptorType::SAMPLER),
            (1, vk::DescriptorType::SAMPLED_IMAGE),
            (1, vk::DescriptorType::STORAGE_IMAGE),
        ],
        _ => &[
            (1, vk::DescriptorType::UNIFORM_BUFFER),
            (2, vk::DescriptorType::SAMPLER),
            (2, vk::DescriptorType::SAMPLED_IMAGE),
            (1, vk::DescriptorType::STORAGE_IMAGE),
        ],
    }
}

/// Per-generation-slot state of the delta chain: one constant buffer, the
/// three "first" sets, the six "sixth" sets, and the eight mid-chain sets,
/// mirroring the C++ arrays exactly.
#[derive(Clone)]
struct DeltaPass {
    #[allow(dead_code)]
    buffer: Buffer,
    first_descriptor_sets: [DescriptorSet; 3],
    sixth_descriptor_sets: [DescriptorSet; 3],
    descriptor_sets: [DescriptorSet; 8],
}

/// Delta pass, C++-reference mirror: successive refinement chain producing
/// two full-res outputs (out_img1, out_img2) per generation slot.
#[derive(Clone)]
pub struct Delta {
    pipelines: [Pipeline; 10],
    #[allow(dead_code)]
    samplers: [Sampler; 3],

    in_imgs1: [[Image; 2]; 3],
    in_img2: Image,
    opt_img1: Option<Image>,
    opt_img2: Option<Image>,
    opt_img3: Option<Image>,
    temp_imgs1: [Image; 3],
    temp_imgs2: [Image; 2],
    out_img1: Image,
    out_img2: Image,
    passes: Vec<DeltaPass>,
}

impl Delta {
    pub fn new(
        vk: &EngineCtx<'_>,
        in_imgs1: [[Image; 2]; 3],
        in_img2: Image,
        opt_img1: Option<Image>,
        opt_img2: Option<Image>,
        opt_img3: Option<Image>,
    ) -> Result<Self> {
        let device = &vk.device;

        // create resources
        let mut shader_modules: Vec<ShaderModule> = Vec::with_capacity(10);
        let mut pipelines: Vec<Pipeline> = Vec::with_capacity(10);
        for step in 0..10 {
            shader_modules.push(vk.shaders.get_shader(
                device,
                &format!("delta{step}"),
                delta_shader_table(step),
            )?);
            pipelines.push(vk.shaders.get_pipeline(device, &format!("delta{step}"))?);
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
            .ok_or_else(|| unknown("delta temp1"))?;
        let temp_imgs2: [Image; 2] = temp_imgs2
            .try_into()
            .ok()
            .ok_or_else(|| unknown("delta temp2"))?;

        let out_img1 = Image::new(
            device,
            extent,
            vk::Format::R16G16B16A16_SFLOAT,
            vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED,
            vk::ImageAspectFlags::COLOR,
        )?;
        let out_img2 = Image::new(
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
                false,
                opt_img1.is_none(),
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
                    .add_image_opt(vk::DescriptorType::SAMPLED_IMAGE, opt_img1.as_ref())
                    .add_image_all(vk::DescriptorType::STORAGE_IMAGE, &temp_imgs1)
                    .build()?;
                first_descriptor_sets.push(set);
            }

            let ds0 = DescriptorSet::new(device, &vk.descriptor_pool, &shader_modules[1])?;
            ds0.update(device)
                .add_sampler(vk::DescriptorType::SAMPLER, &samplers[0])
                .add_image_all(vk::DescriptorType::SAMPLED_IMAGE, &temp_imgs1)
                .add_image_all(vk::DescriptorType::STORAGE_IMAGE, &temp_imgs2)
                .build()?;

            let ds1 = DescriptorSet::new(device, &vk.descriptor_pool, &shader_modules[2])?;
            ds1.update(device)
                .add_sampler(vk::DescriptorType::SAMPLER, &samplers[0])
                .add_image_all(vk::DescriptorType::SAMPLED_IMAGE, &temp_imgs2)
                .add_image(vk::DescriptorType::STORAGE_IMAGE, &temp_imgs1[0])
                .add_image(vk::DescriptorType::STORAGE_IMAGE, &temp_imgs1[1])
                .build()?;

            let ds2 = DescriptorSet::new(device, &vk.descriptor_pool, &shader_modules[3])?;
            ds2.update(device)
                .add_sampler(vk::DescriptorType::SAMPLER, &samplers[0])
                .add_image(vk::DescriptorType::SAMPLED_IMAGE, &temp_imgs1[0])
                .add_image(vk::DescriptorType::SAMPLED_IMAGE, &temp_imgs1[1])
                .add_image_all(vk::DescriptorType::STORAGE_IMAGE, &temp_imgs2)
                .build()?;

            let ds3 = DescriptorSet::new(device, &vk.descriptor_pool, &shader_modules[4])?;
            ds3.update(device)
                .add_buffer(vk::DescriptorType::UNIFORM_BUFFER, &pass_buffer)
                .add_sampler(vk::DescriptorType::SAMPLER, &samplers[0])
                .add_sampler(vk::DescriptorType::SAMPLER, &samplers[2])
                .add_image_all(vk::DescriptorType::SAMPLED_IMAGE, &temp_imgs2)
                .add_image_opt(vk::DescriptorType::SAMPLED_IMAGE, opt_img1.as_ref())
                .add_image(vk::DescriptorType::SAMPLED_IMAGE, &in_img2)
                .add_image(vk::DescriptorType::STORAGE_IMAGE, &out_img1)
                .build()?;

            let mut sixth_descriptor_sets: Vec<DescriptorSet> = Vec::with_capacity(3);
            for i in 0..3 {
                let set = DescriptorSet::new(device, &vk.descriptor_pool, &shader_modules[5])?;
                set.update(device)
                    .add_buffer(vk::DescriptorType::UNIFORM_BUFFER, &pass_buffer)
                    .add_sampler(vk::DescriptorType::SAMPLER, &samplers[1])
                    .add_sampler(vk::DescriptorType::SAMPLER, &samplers[2])
                    .add_image_all(vk::DescriptorType::SAMPLED_IMAGE, &in_imgs1[(i + 2) % 3])
                    .add_image_all(vk::DescriptorType::SAMPLED_IMAGE, &in_imgs1[i % 3])
                    .add_image_opt(vk::DescriptorType::SAMPLED_IMAGE, opt_img1.as_ref())
                    .add_image_opt(vk::DescriptorType::SAMPLED_IMAGE, opt_img2.as_ref())
                    .add_image(vk::DescriptorType::STORAGE_IMAGE, &temp_imgs2[0])
                    .build()?;
                sixth_descriptor_sets.push(set);
            }

            let ds4 = DescriptorSet::new(device, &vk.descriptor_pool, &shader_modules[6])?;
            ds4.update(device)
                .add_sampler(vk::DescriptorType::SAMPLER, &samplers[0])
                .add_image(vk::DescriptorType::SAMPLED_IMAGE, &temp_imgs2[0])
                .add_image(vk::DescriptorType::STORAGE_IMAGE, &temp_imgs1[0])
                .build()?;

            let ds5 = DescriptorSet::new(device, &vk.descriptor_pool, &shader_modules[7])?;
            ds5.update(device)
                .add_sampler(vk::DescriptorType::SAMPLER, &samplers[0])
                .add_image(vk::DescriptorType::SAMPLED_IMAGE, &temp_imgs1[0])
                .add_image(vk::DescriptorType::STORAGE_IMAGE, &temp_imgs2[0])
                .build()?;

            let ds6 = DescriptorSet::new(device, &vk.descriptor_pool, &shader_modules[8])?;
            ds6.update(device)
                .add_sampler(vk::DescriptorType::SAMPLER, &samplers[0])
                .add_image(vk::DescriptorType::SAMPLED_IMAGE, &temp_imgs2[0])
                .add_image(vk::DescriptorType::STORAGE_IMAGE, &temp_imgs1[0])
                .build()?;

            let ds7 = DescriptorSet::new(device, &vk.descriptor_pool, &shader_modules[9])?;
            ds7.update(device)
                .add_buffer(vk::DescriptorType::UNIFORM_BUFFER, &pass_buffer)
                .add_sampler(vk::DescriptorType::SAMPLER, &samplers[0])
                .add_sampler(vk::DescriptorType::SAMPLER, &samplers[2])
                .add_image(vk::DescriptorType::SAMPLED_IMAGE, &temp_imgs1[0])
                .add_image_opt(vk::DescriptorType::SAMPLED_IMAGE, opt_img3.as_ref())
                .add_image(vk::DescriptorType::STORAGE_IMAGE, &out_img2)
                .build()?;

            passes.push(DeltaPass {
                buffer: pass_buffer,
                first_descriptor_sets: first_descriptor_sets
                    .try_into()
                    .ok()
                    .ok_or_else(|| unknown("delta first sets"))?,
                sixth_descriptor_sets: sixth_descriptor_sets
                    .try_into()
                    .ok()
                    .ok_or_else(|| unknown("delta sixth sets"))?,
                descriptor_sets: [ds0, ds1, ds2, ds3, ds4, ds5, ds6, ds7],
            });
        }

        Ok(Self {
            pipelines: pipelines
                .try_into()
                .ok()
                .ok_or_else(|| unknown("delta pipes"))?,
            samplers,
            in_imgs1,
            in_img2,
            opt_img1,
            opt_img2,
            opt_img3,
            temp_imgs1,
            temp_imgs2,
            out_img1,
            out_img2,
            passes,
        })
    }

    #[allow(clippy::too_many_lines)]
    pub fn dispatch(&self, buf: &CommandBuffer, frame_count: u64, pass_idx: u64) -> Result<()> {
        let Some(pass) = self.passes.get(pass_idx as usize) else {
            return Err(unknown(&format!(
                "delta pass index {pass_idx} out of range"
            )));
        };

        // first shader
        let extent = self.temp_imgs1[0].get_extent();
        let threads_x = (extent.width + 7) >> 3;
        let threads_y = (extent.height + 7) >> 3;

        BarrierBuilder::new(buf)
            .add_w2r_all(&self.in_imgs1[((frame_count + 2) % 3) as usize])
            .add_w2r_all(&self.in_imgs1[(frame_count % 3) as usize])
            .add_w2r_opt(self.opt_img1.as_ref())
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
            .add_r2w_all(&self.temp_imgs1)
            .build()?;

        self.pipelines[2].bind(buf)?;
        pass.descriptor_sets[1].bind(buf.posts(), buf, &self.pipelines[2])?;
        buf.dispatch(threads_x, threads_y, 1)?;

        // fourth shader
        BarrierBuilder::new(buf)
            .add_w2r_all(&self.temp_imgs1)
            .add_r2w_all(&self.temp_imgs2)
            .build()?;

        self.pipelines[3].bind(buf)?;
        pass.descriptor_sets[2].bind(buf.posts(), buf, &self.pipelines[3])?;
        buf.dispatch(threads_x, threads_y, 1)?;

        // fifth shader
        BarrierBuilder::new(buf)
            .add_w2r_all(&self.temp_imgs2)
            .add_w2r_opt(self.opt_img1.as_ref())
            .add_w2r(&self.in_img2)
            .add_r2w(&self.out_img1)
            .build()?;

        self.pipelines[4].bind(buf)?;
        pass.descriptor_sets[3].bind(buf.posts(), buf, &self.pipelines[4])?;
        buf.dispatch(threads_x, threads_y, 1)?;

        // sixth shader
        BarrierBuilder::new(buf)
            .add_w2r_all(&self.in_imgs1[((frame_count + 2) % 3) as usize])
            .add_w2r_all(&self.in_imgs1[(frame_count % 3) as usize])
            .add_w2r_opt(self.opt_img1.as_ref())
            .add_w2r_opt(self.opt_img2.as_ref())
            .add_r2w_all(&self.temp_imgs2)
            .build()?;

        self.pipelines[5].bind(buf)?;
        pass.sixth_descriptor_sets[(frame_count % 3) as usize].bind(
            buf.posts(),
            buf,
            &self.pipelines[5],
        )?;
        buf.dispatch(threads_x, threads_y, 1)?;

        // seventh shader
        BarrierBuilder::new(buf)
            .add_w2r_all(&self.temp_imgs2)
            .add_r2w(&self.temp_imgs1[0])
            .add_r2w(&self.temp_imgs1[1])
            .build()?;

        self.pipelines[6].bind(buf)?;
        pass.descriptor_sets[4].bind(buf.posts(), buf, &self.pipelines[6])?;
        buf.dispatch(threads_x, threads_y, 1)?;

        // eighth shader
        BarrierBuilder::new(buf)
            .add_w2r(&self.temp_imgs1[0])
            .add_w2r(&self.temp_imgs1[1])
            .add_r2w_all(&self.temp_imgs2)
            .build()?;

        self.pipelines[7].bind(buf)?;
        pass.descriptor_sets[5].bind(buf.posts(), buf, &self.pipelines[7])?;
        buf.dispatch(threads_x, threads_y, 1)?;

        // ninth shader
        BarrierBuilder::new(buf)
            .add_w2r_all(&self.temp_imgs2)
            .add_r2w(&self.temp_imgs1[0])
            .add_r2w(&self.temp_imgs1[1])
            .build()?;

        self.pipelines[8].bind(buf)?;
        pass.descriptor_sets[6].bind(buf.posts(), buf, &self.pipelines[8])?;
        buf.dispatch(threads_x, threads_y, 1)?;

        // tenth shader
        BarrierBuilder::new(buf)
            .add_w2r(&self.temp_imgs1[0])
            .add_w2r(&self.temp_imgs1[1])
            .add_w2r_opt(self.opt_img3.as_ref())
            .add_r2w(&self.out_img2)
            .build()?;

        self.pipelines[9].bind(buf)?;
        pass.descriptor_sets[7].bind(buf.posts(), buf, &self.pipelines[9])?;
        buf.dispatch(threads_x, threads_y, 1)
    }

    pub fn get_out_images(&self) -> (&Image, &Image) {
        (&self.out_img1, &self.out_img2)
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
        let tables: [&[(usize, vk::DescriptorType)]; 10] = [
            delta_shader_table(0),
            delta_shader_table(1),
            delta_shader_table(2),
            delta_shader_table(3),
            delta_shader_table(4),
            delta_shader_table(5),
            delta_shader_table(6),
            delta_shader_table(7),
            delta_shader_table(8),
            delta_shader_table(9),
        ];
        let expected: [&[(usize, vk::DescriptorType)]; 10] = [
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
            &[
                (1, vk::DescriptorType::UNIFORM_BUFFER),
                (2, vk::DescriptorType::SAMPLER),
                (6, vk::DescriptorType::SAMPLED_IMAGE),
                (1, vk::DescriptorType::STORAGE_IMAGE),
            ],
            &[
                (1, vk::DescriptorType::SAMPLER),
                (1, vk::DescriptorType::SAMPLED_IMAGE),
                (1, vk::DescriptorType::STORAGE_IMAGE),
            ],
            &[
                (1, vk::DescriptorType::SAMPLER),
                (1, vk::DescriptorType::SAMPLED_IMAGE),
                (1, vk::DescriptorType::STORAGE_IMAGE),
            ],
            &[
                (1, vk::DescriptorType::SAMPLER),
                (1, vk::DescriptorType::SAMPLED_IMAGE),
                (1, vk::DescriptorType::STORAGE_IMAGE),
            ],
            &[
                (1, vk::DescriptorType::UNIFORM_BUFFER),
                (2, vk::DescriptorType::SAMPLER),
                (2, vk::DescriptorType::SAMPLED_IMAGE),
                (1, vk::DescriptorType::STORAGE_IMAGE),
            ],
        ];
        for (t, e) in tables.iter().zip(expected.iter()) {
            assert_eq!(expand(t), expand(e));
        }
    }
}
