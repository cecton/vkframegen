use ash::vk;

use crate::fgi::core::commandbuffer::CommandBuffer;
use crate::fgi::core::descriptorset::DescriptorSet;
use crate::fgi::core::image::Image;
use crate::fgi::core::pipeline::Pipeline;
use crate::fgi::core::sampler::Sampler;
use crate::fgi::core::shadermodule::ShaderModule;
use crate::fgi::error::Result;
use crate::fgi::pass::{EngineCtx, internal_image, unknown};
use crate::fgi::utils::BarrierBuilder;

/// Compute shader descriptor-type table for one alpha step, mirroring the
/// C++ `getShader` call for "alpha0".."alpha3".
pub(crate) fn alpha_shader_table(step: usize) -> &'static [(usize, vk::DescriptorType)] {
    match step {
        0..=1 => &[
            (1, vk::DescriptorType::SAMPLER),
            (1, vk::DescriptorType::SAMPLED_IMAGE),
            (1, vk::DescriptorType::STORAGE_IMAGE),
        ],
        2 => &[
            (1, vk::DescriptorType::SAMPLER),
            (1, vk::DescriptorType::SAMPLED_IMAGE),
            (2, vk::DescriptorType::STORAGE_IMAGE),
        ],
        _ => &[
            (1, vk::DescriptorType::SAMPLER),
            (2, vk::DescriptorType::SAMPLED_IMAGE),
            (2, vk::DescriptorType::STORAGE_IMAGE),
        ],
    }
}

/// Alpha pass, C++-reference mirror: downsamples one mipmap level through
/// three internal reduction stages and rotates the result over three output
/// slot pairs by frame parity.
#[derive(Clone)]
pub struct Alpha {
    pipelines: [Pipeline; 4],
    #[allow(dead_code)]
    sampler: Sampler,
    descriptor_sets: [DescriptorSet; 3],
    last_descriptor_sets: [DescriptorSet; 3],

    in_img: Image,
    temp_img1: Image,
    temp_img2: Image,
    temp_imgs3: [Image; 2],
    out_imgs: [[Image; 2]; 3],
}

impl Alpha {
    pub fn new(vk: &EngineCtx<'_>, in_img: Image) -> Result<Self> {
        let device = &vk.device;

        // create resources
        let mut shader_modules: Vec<ShaderModule> = Vec::with_capacity(4);
        let mut pipelines: Vec<Pipeline> = Vec::with_capacity(4);
        for step in 0..4 {
            shader_modules.push(vk.shaders.get_shader(
                device,
                &format!("alpha{step}"),
                alpha_shader_table(step),
            )?);
            pipelines.push(vk.shaders.get_pipeline(device, &format!("alpha{step}"))?);
        }
        let sampler = vk.resources.get_sampler(
            device,
            vk::SamplerAddressMode::CLAMP_TO_BORDER,
            vk::CompareOp::NEVER,
            false,
        )?;

        let mut descriptor_sets: Vec<DescriptorSet> = Vec::with_capacity(3);
        for module in shader_modules.iter().take(3) {
            descriptor_sets.push(DescriptorSet::new(device, &vk.descriptor_pool, module)?);
        }
        let mut last_descriptor_sets: Vec<DescriptorSet> = Vec::with_capacity(3);
        for _ in 0..3 {
            last_descriptor_sets.push(DescriptorSet::new(
                device,
                &vk.descriptor_pool,
                &shader_modules[3],
            )?);
        }

        // create internal images/outputs
        let extent = in_img.get_extent();
        let half_extent = vk::Extent2D {
            width: (extent.width + 1) >> 1,
            height: (extent.height + 1) >> 1,
        };
        let temp_img1 = internal_image(device, half_extent)?;
        let temp_img2 = internal_image(device, half_extent)?;

        let quarter_extent = vk::Extent2D {
            width: (half_extent.width + 1) >> 1,
            height: (half_extent.height + 1) >> 1,
        };
        let mut temp_imgs3: Vec<Image> = Vec::with_capacity(2);
        for _ in 0..2 {
            temp_imgs3.push(internal_image(device, quarter_extent)?);
        }

        let mut out_imgs: Vec<[Image; 2]> = Vec::with_capacity(3);
        for _ in 0..3 {
            let mut pair: Vec<Image> = Vec::with_capacity(2);
            for _ in 0..2 {
                pair.push(internal_image(device, quarter_extent)?);
            }
            out_imgs.push([pair.remove(0), pair.remove(0)]);
        }
        let temp_imgs3: [Image; 2] = temp_imgs3
            .try_into()
            .ok()
            .ok_or_else(|| unknown("alpha temp3"))?;
        let out_imgs: [[Image; 2]; 3] = out_imgs
            .try_into()
            .ok()
            .ok_or_else(|| unknown("alpha out"))?;

        // hook up shaders
        descriptor_sets[0]
            .update(device)
            .add_sampler(vk::DescriptorType::SAMPLER, &sampler)
            .add_image(vk::DescriptorType::SAMPLED_IMAGE, &in_img)
            .add_image(vk::DescriptorType::STORAGE_IMAGE, &temp_img1)
            .build()?;
        descriptor_sets[1]
            .update(device)
            .add_sampler(vk::DescriptorType::SAMPLER, &sampler)
            .add_image(vk::DescriptorType::SAMPLED_IMAGE, &temp_img1)
            .add_image(vk::DescriptorType::STORAGE_IMAGE, &temp_img2)
            .build()?;
        descriptor_sets[2]
            .update(device)
            .add_sampler(vk::DescriptorType::SAMPLER, &sampler)
            .add_image(vk::DescriptorType::SAMPLED_IMAGE, &temp_img2)
            .add_image_all(vk::DescriptorType::STORAGE_IMAGE, &temp_imgs3)
            .build()?;
        for i in 0..3 {
            last_descriptor_sets[i]
                .update(device)
                .add_sampler(vk::DescriptorType::SAMPLER, &sampler)
                .add_image_all(vk::DescriptorType::SAMPLED_IMAGE, &temp_imgs3)
                .add_image_all(vk::DescriptorType::STORAGE_IMAGE, &out_imgs[i])
                .build()?;
        }

        Ok(Self {
            pipelines: pipelines
                .try_into()
                .ok()
                .ok_or_else(|| unknown("alpha pipes"))?,
            sampler,
            descriptor_sets: descriptor_sets
                .try_into()
                .ok()
                .ok_or_else(|| unknown("alpha sets"))?,
            last_descriptor_sets: last_descriptor_sets
                .try_into()
                .ok()
                .ok_or_else(|| unknown("alpha last sets"))?,
            in_img,
            temp_img1,
            temp_img2,
            temp_imgs3,
            out_imgs,
        })
    }

    pub fn dispatch(&self, buf: &CommandBuffer, frame_count: u64) -> Result<()> {
        // first pass
        let half_extent = self.temp_img1.get_extent();
        let mut threads_x = (half_extent.width + 7) >> 3;
        let mut threads_y = (half_extent.height + 7) >> 3;

        BarrierBuilder::new(buf)
            .add_w2r(&self.in_img)
            .add_r2w(&self.temp_img1)
            .build()?;

        self.pipelines[0].bind(buf)?;
        self.descriptor_sets[0].bind(buf.posts(), buf, &self.pipelines[0])?;
        buf.dispatch(threads_x, threads_y, 1)?;

        // second pass
        BarrierBuilder::new(buf)
            .add_w2r(&self.temp_img1)
            .add_r2w(&self.temp_img2)
            .build()?;

        self.pipelines[1].bind(buf)?;
        self.descriptor_sets[1].bind(buf.posts(), buf, &self.pipelines[1])?;
        buf.dispatch(threads_x, threads_y, 1)?;

        // third pass
        let quarter_extent = self.temp_imgs3[0].get_extent();
        threads_x = (quarter_extent.width + 7) >> 3;
        threads_y = (quarter_extent.height + 7) >> 3;

        BarrierBuilder::new(buf)
            .add_w2r(&self.temp_img2)
            .add_r2w_all(&self.temp_imgs3)
            .build()?;

        self.pipelines[2].bind(buf)?;
        self.descriptor_sets[2].bind(buf.posts(), buf, &self.pipelines[2])?;
        buf.dispatch(threads_x, threads_y, 1)?;

        // fourth pass
        BarrierBuilder::new(buf)
            .add_w2r_all(&self.temp_imgs3)
            .add_r2w_all(&self.out_imgs[(frame_count % 3) as usize])
            .build()?;

        self.pipelines[3].bind(buf)?;
        self.last_descriptor_sets[(frame_count % 3) as usize].bind(
            buf.posts(),
            buf,
            &self.pipelines[3],
        )?;
        buf.dispatch(threads_x, threads_y, 1)
    }

    pub fn get_out_images(&self) -> &[[Image; 2]; 3] {
        &self.out_imgs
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
        let tables: [&[(usize, vk::DescriptorType)]; 4] = [
            alpha_shader_table(0),
            alpha_shader_table(1),
            alpha_shader_table(2),
            alpha_shader_table(3),
        ];
        let expected: [&[(usize, vk::DescriptorType)]; 4] = [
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
                (2, vk::DescriptorType::STORAGE_IMAGE),
            ],
            &[
                (1, vk::DescriptorType::SAMPLER),
                (2, vk::DescriptorType::SAMPLED_IMAGE),
                (2, vk::DescriptorType::STORAGE_IMAGE),
            ],
        ];
        for (t, e) in tables.iter().zip(expected.iter()) {
            assert_eq!(expand(t), expand(e));
        }
    }
}
