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

#[derive(Clone)]
struct GeneratePass {
    #[allow(dead_code)]
    buffer: Buffer,
    descriptor_sets: [DescriptorSet; 2],
}

/// Generate pass, C++-reference mirror: blends the five inputs into one
/// generated output frame per generation step; the per-pass constant buffer
/// carries the pass timestamp `(i + 1) / (generationCount + 1)`.
#[derive(Clone)]
pub struct Generate {
    pipeline: Pipeline,
    #[allow(dead_code)]
    samplers: [Sampler; 2],
    passes: Vec<GeneratePass>,

    in_img1: Image,
    in_img2: Image,
    in_img3: Image,
    in_img4: Image,
    in_img5: Image,
    out_imgs: Vec<Image>,
}

/// Descriptor-type table, mirroring the C++ `getShader("generate")` call.
pub(crate) fn generate_shader_table() -> &'static [(usize, vk::DescriptorType)] {
    &[
        (1, vk::DescriptorType::UNIFORM_BUFFER),
        (2, vk::DescriptorType::SAMPLER),
        (5, vk::DescriptorType::SAMPLED_IMAGE),
        (1, vk::DescriptorType::STORAGE_IMAGE),
    ]
}

impl Generate {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        vk: &EngineCtx<'_>,
        in_img1: Image,
        in_img2: Image,
        in_img3: Image,
        in_img4: Image,
        in_img5: Image,
        fds: &[i32],
        format: vk::Format,
    ) -> Result<Self> {
        let device = &vk.device;

        let shader_module = vk
            .shaders
            .get_shader(device, "generate", generate_shader_table())?;
        let pipeline = vk.shaders.get_pipeline(device, "generate")?;
        let sampler0 = vk.resources.get_sampler(
            device,
            vk::SamplerAddressMode::CLAMP_TO_BORDER,
            vk::CompareOp::NEVER,
            false,
        )?;
        let sampler1 = vk.resources.get_sampler(
            device,
            vk::SamplerAddressMode::CLAMP_TO_EDGE,
            vk::CompareOp::ALWAYS,
            false,
        )?;
        let samplers = [sampler0, sampler1];

        let extent = in_img1.get_extent();
        let mut out_imgs = Vec::with_capacity(vk.generation_count as usize);
        for i in 0..vk.generation_count {
            let fd = if fds.is_empty() {
                -1
            } else {
                fds.get(i as usize).copied().ok_or_else(|| {
                    crate::fgi::error::VulkanError::new(
                        vk::Result::ERROR_INITIALIZATION_FAILED,
                        format!("fd missing for generation index {i}"),
                    )
                })?
            };
            out_imgs.push(Image::from_fd(
                device,
                extent,
                format,
                vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED,
                vk::ImageAspectFlags::COLOR,
                fd,
            )?);
        }

        let mut passes = Vec::with_capacity(vk.generation_count as usize);
        for i in 0..vk.generation_count {
            let pass_buffer = vk.resources.get_buffer(
                device,
                (i + 1) as f32 / (vk.generation_count + 1) as f32,
                false,
                false,
            )?;

            let mut descriptor_sets: Vec<DescriptorSet> = Vec::with_capacity(2);
            for j in 0..2 {
                let descriptor_set =
                    DescriptorSet::new(device, &vk.descriptor_pool, &shader_module)?;
                descriptor_set
                    .update(device)
                    .add_buffer(vk::DescriptorType::UNIFORM_BUFFER, &pass_buffer)
                    .add_sampler_all(vk::DescriptorType::SAMPLER, &samplers)
                    .add_image(
                        vk::DescriptorType::SAMPLED_IMAGE,
                        if j == 0 { &in_img2 } else { &in_img1 },
                    )
                    .add_image(
                        vk::DescriptorType::SAMPLED_IMAGE,
                        if j == 0 { &in_img1 } else { &in_img2 },
                    )
                    .add_image(vk::DescriptorType::SAMPLED_IMAGE, &in_img3)
                    .add_image(vk::DescriptorType::SAMPLED_IMAGE, &in_img4)
                    .add_image(vk::DescriptorType::SAMPLED_IMAGE, &in_img5)
                    .add_image(vk::DescriptorType::STORAGE_IMAGE, &out_imgs[i as usize])
                    .build()?;
                descriptor_sets.push(descriptor_set);
            }

            passes.push(GeneratePass {
                buffer: pass_buffer,
                descriptor_sets: [descriptor_sets.remove(0), descriptor_sets.remove(0)],
            });
        }

        Ok(Self {
            pipeline: pipeline.clone(),
            samplers,
            passes,
            in_img1,
            in_img2,
            in_img3,
            in_img4,
            in_img5,
            out_imgs,
        })
    }

    pub fn dispatch(&self, buf: &CommandBuffer, frame_count: u64, pass_idx: u64) -> Result<()> {
        let Some(pass) = self.passes.get(pass_idx as usize) else {
            return Err(crate::fgi::error::VulkanError::new(
                vk::Result::ERROR_UNKNOWN,
                format!("Generate pass index {pass_idx} out of range"),
            ));
        };

        let extent = self.in_img1.get_extent();
        let threads_x = (extent.width + 15) >> 4;
        let threads_y = (extent.height + 15) >> 4;

        BarrierBuilder::new(buf)
            .add_w2r(&self.in_img1)
            .add_w2r(&self.in_img2)
            .add_w2r(&self.in_img3)
            .add_w2r(&self.in_img4)
            .add_w2r(&self.in_img5)
            .add_r2w(&self.out_imgs[pass_idx as usize])
            .build()?;

        self.pipeline.bind(buf)?;
        pass.descriptor_sets[(frame_count % 2) as usize].bind(buf.posts(), buf, &self.pipeline)?;
        buf.dispatch(threads_x, threads_y, 1)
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
        let expected: Vec<vk::DescriptorType> = [
            vk::DescriptorType::UNIFORM_BUFFER,
            vk::DescriptorType::SAMPLER,
            vk::DescriptorType::SAMPLER,
            vk::DescriptorType::SAMPLED_IMAGE,
            vk::DescriptorType::SAMPLED_IMAGE,
            vk::DescriptorType::SAMPLED_IMAGE,
            vk::DescriptorType::SAMPLED_IMAGE,
            vk::DescriptorType::SAMPLED_IMAGE,
            vk::DescriptorType::STORAGE_IMAGE,
        ]
        .to_vec();
        assert_eq!(expand(generate_shader_table()), expected);
    }
}
