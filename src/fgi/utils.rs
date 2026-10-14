use std::sync::Arc;

use ash::vk;

use crate::fgi::core::commandbuffer::CommandBuffer;
use crate::fgi::core::image::Image;
use crate::fgi::error::Result;
use crate::fgi::forward::need;

/// Image memory barrier insertion builder, C++-reference mirror of
/// `BarrierBuilder` (src stage and dst stage are always COMPUTE; `W2R` moves
/// SHADER_WRITE -> SHADER_READ and `R2W` moves SHADER_READ -> SHADER_WRITE;
/// both transition `oldLayout = current` -> GENERAL and mutate the shared
/// layout cell on the `Image`). Arrays and optional variants expand to one
/// barrier per image exactly as in the C++ overloads.
pub struct BarrierBuilder {
    posts: Arc<crate::fgi::forward::Posts>,
    command_buffer: vk::CommandBuffer,
    barriers: Vec<vk::ImageMemoryBarrier2<'static>>,
}

fn carry(
    image: &Image,
    src_access: vk::AccessFlags2,
    dst_access: vk::AccessFlags2,
) -> vk::ImageMemoryBarrier2<'static> {
    vk::ImageMemoryBarrier2 {
        src_stage_mask: vk::PipelineStageFlags2::COMPUTE_SHADER,
        src_access_mask: src_access,
        dst_stage_mask: vk::PipelineStageFlags2::COMPUTE_SHADER,
        dst_access_mask: dst_access,
        old_layout: image.get_layout(),
        new_layout: vk::ImageLayout::GENERAL,
        image: image.get_handle(),
        subresource_range: vk::ImageSubresourceRange {
            aspect_mask: image.get_aspect(),
            level_count: 1,
            layer_count: 1,
            ..Default::default()
        },
        ..Default::default()
    }
}

impl BarrierBuilder {
    pub fn new(command_buffer: &CommandBuffer) -> Self {
        Self {
            posts: command_buffer.posts().clone(),
            command_buffer: command_buffer.handle(),
            barriers: Vec::with_capacity(16),
        }
    }

    pub fn add_w2r(mut self, image: &Image) -> Self {
        self.barriers.push(carry(
            image,
            vk::AccessFlags2::SHADER_WRITE,
            vk::AccessFlags2::SHADER_READ,
        ));
        image.set_layout(vk::ImageLayout::GENERAL);
        self
    }

    pub fn add_r2w(mut self, image: &Image) -> Self {
        self.barriers.push(carry(
            image,
            vk::AccessFlags2::SHADER_READ,
            vk::AccessFlags2::SHADER_WRITE,
        ));
        image.set_layout(vk::ImageLayout::GENERAL);
        self
    }

    /// Array variant, mirroring the C++ array/vector overloads: one barrier
    /// per image, in order.
    pub fn add_w2r_all(mut self, images: &[Image]) -> Self {
        for image in images {
            self = self.add_w2r(image);
        }
        self
    }

    pub fn add_r2w_all(mut self, images: &[Image]) -> Self {
        for image in images {
            self = self.add_r2w(image);
        }
        self
    }

    /// Optional variant, mirroring the C++ optional overloads: no barrier
    /// when `None`.
    pub fn add_w2r_opt(self, image: Option<&Image>) -> Self {
        match image {
            Some(image) => self.add_w2r(image),
            None => self,
        }
    }

    pub fn add_r2w_opt(self, image: Option<&Image>) -> Self {
        match image {
            Some(image) => self.add_r2w(image),
            None => self,
        }
    }

    pub fn build(self) -> Result<()> {
        let cmd_pipeline_barrier2 = need(
            &self.posts,
            self.posts.cmd_pipeline_barrier2,
            "vkCmdPipelineBarrier2",
        )?;

        let dependency_info = vk::DependencyInfo {
            image_memory_barrier_count: self.barriers.len() as u32,
            p_image_memory_barriers: self.barriers.as_ptr(),
            ..Default::default()
        };
        // invariant: `dependency_info` borrows `self.barriers`, a fully built
        // local that outlives the record call; the command buffer must be in
        // Recording state (caller responsibility, as in the C++).
        unsafe { cmd_pipeline_barrier2(self.command_buffer, &dependency_info) };
        Ok(())
    }
}
