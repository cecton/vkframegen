use ash::vk;
use ash::vk::Handle as _;

use std::ffi::CStr;

use crate::fgi::core::{handle, Handle};
use crate::fgi::device::Device;
use crate::fgi::error::{Result, VulkanError};
use crate::fgi::core::commandbuffer::CommandBuffer;
use crate::fgi::core::shadermodule::ShaderModule;
use crate::fgi::forward::need;

/// Compute pipeline wrapper, C++-reference mirror: one set layout
/// (from the shader), one compute stage entry point of that module, `bind`
/// on a command buffer.
///
/// The entry point is a parameter because the two shader sources name theirs
/// differently: the reference blobs call it `main`, the rust-gpu builds call
/// it after the shader (`alpha0`, `mipmaps`, …).
#[derive(Clone)]
pub struct Pipeline {
    pipeline: Handle<vk::Pipeline>,
    layout: Handle<vk::PipelineLayout>,
}

impl Pipeline {
    pub fn new(device: &Device, shader: &ShaderModule, entry_point: &CStr) -> Result<Self> {
        let posts = device.posts();
        let create_pipeline_layout = need(
            posts,
            posts.create_pipeline_layout,
            "vkCreatePipelineLayout",
        )?;
        let destroy_pipeline_layout = need(
            posts,
            posts.destroy_pipeline_layout,
            "vkDestroyPipelineLayout",
        )?;
        let create_compute_pipelines = need(
            posts,
            posts.create_compute_pipelines,
            "vkCreateComputePipelines",
        )?;
        let destroy_pipeline = need(posts, posts.destroy_pipeline, "vkDestroyPipeline")?;
        let dev = device.handle();

        let shader_layout = shader.get_layout();
        let layout_info = vk::PipelineLayoutCreateInfo {
            set_layout_count: 1,
            p_set_layouts: &shader_layout,
            ..Default::default()
        };
        let mut layout = vk::PipelineLayout::null();
        // invariant: fn pointer validated via need(); handle/pointer parameters are freshly created locals valid for the duration of this call.
        let res = unsafe {
            create_pipeline_layout(dev, &layout_info, std::ptr::null(), &mut layout)
        };
        if res != vk::Result::SUCCESS || layout.is_null() {
            return Err(VulkanError::new(res, "Failed to create pipeline layout"));
        }

        let stage_info = vk::PipelineShaderStageCreateInfo {
            stage: vk::ShaderStageFlags::COMPUTE,
            module: shader.handle(),
            p_name: entry_point.as_ptr(),
            ..Default::default()
        };
        let pipeline_info = vk::ComputePipelineCreateInfo {
            stage: stage_info,
            layout,
            ..Default::default()
        };
        let mut pipeline = vk::Pipeline::null();
        // invariant: `pipeline_info` borrows `stage_info` and `layout`, both
        // alive for the duration of this call.
        let res = unsafe {
            create_compute_pipelines(
                dev,
                vk::PipelineCache::null(),
                1,
                &pipeline_info,
                std::ptr::null(),
                &mut pipeline,
            )
        };
        if res != vk::Result::SUCCESS || pipeline.is_null() {
            // invariant: fn pointer validated via need(); handle/pointer parameters are freshly created locals valid for the duration of this call.
            unsafe { destroy_pipeline_layout(dev, layout, std::ptr::null()) };
            return Err(VulkanError::new(res, "Failed to create compute pipeline"));
        }

        Ok(Self {
            layout: handle(layout, move |l: vk::PipelineLayout| {
                // invariant: `dev` is the creating device; deleter runs on
                // last owning clone drop.
                unsafe { destroy_pipeline_layout(dev, l, std::ptr::null()) };
            }),
            pipeline: handle(pipeline, move |p: vk::Pipeline| {
                // invariant: fn pointer validated via need(); handle/pointer parameters are freshly created locals valid for the duration of this call.
                unsafe { destroy_pipeline(dev, p, std::ptr::null()) };
            }),
        })
    }

    pub fn handle(&self) -> vk::Pipeline {
        // invariant: valid while any clone of this Pipeline is alive.
        unsafe { self.pipeline.handle() }
    }

    pub fn get_layout(&self) -> vk::PipelineLayout {
        // invariant: valid while any clone of this Pipeline is alive.
        unsafe { self.layout.handle() }
    }

    pub fn bind(&self, command_buffer: &CommandBuffer) -> Result<()> {
        let posts = command_buffer.posts();
        let cmd_bind_pipeline = need(posts, posts.cmd_bind_pipeline, "vkCmdBindPipeline")?;
        // invariant: command buffer is a live handle from the pool this
        // wrapper recorded against; vkCmdBindPipeline is not legality-checked
        // here, mirroring the C++ direct call.
        unsafe {
            cmd_bind_pipeline(
                command_buffer.handle(),
                vk::PipelineBindPoint::COMPUTE,
                self.handle(),
            );
        }
        Ok(())
    }
}
