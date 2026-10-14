use ash::vk;
use ash::vk::Handle as _;

use crate::fgi::core::{handle, Handle};
use crate::fgi::device::Device;
use crate::fgi::error::{Result, VulkanError};
use crate::fgi::forward::need;

/// SPIR-V module + descriptor set layout wrapper mirroring
/// `LSFG::Core::ShaderModule`. Bindings are laid out per the descriptorTypes
/// list: running binding index, descriptorCount 1, COMPUTE stage; `count`
/// entries expand to `count` consecutive bindings.
#[derive(Clone)]
pub struct ShaderModule {
    shader_module: Handle<vk::ShaderModule>,
    descriptor_set_layout: Handle<vk::DescriptorSetLayout>,
}

impl ShaderModule {
    pub fn new(
        device: &Device,
        code: &[u8],
        descriptor_types: &[(usize, vk::DescriptorType)],
    ) -> Result<Self> {
        let posts = device.posts();
        let create_shader_module = need(posts, posts.create_shader_module, "vkCreateShaderModule")?;
        let destroy_shader_module = need(
            posts,
            posts.destroy_shader_module,
            "vkDestroyShaderModule",
        )?;
        let create_descriptor_set_layout = need(
            posts,
            posts.create_descriptor_set_layout,
            "vkCreateDescriptorSetLayout",
        )?;
        let destroy_descriptor_set_layout = need(
            posts,
            posts.destroy_descriptor_set_layout,
            "vkDestroyDescriptorSetLayout",
        )?;
        let dev = device.handle();

        if !code.len().is_multiple_of(std::mem::size_of::<u32>()) {
            return Err(VulkanError::new(
                vk::Result::ERROR_UNKNOWN,
                "SPIR-V code length not a multiple of 4 bytes",
            ));
        }
        let words: Vec<u32> = code
            .chunks(std::mem::size_of::<u32>())
            .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
            .collect();
        if words.is_empty() {
            return Err(VulkanError::new(
                vk::Result::ERROR_UNKNOWN,
                "SPIR-V code empty",
            ));
        }

        let create_info = vk::ShaderModuleCreateInfo {
            code_size: code.len(),
            p_code: words.as_ptr(),
            ..Default::default()
        };
        let mut module = vk::ShaderModule::null();
        // invariant: fn pointer validated via need(); out-param only used this call; handle/pointer parameters are freshly created locals valid for the duration of this call.
        let res = unsafe { create_shader_module(dev, &create_info, std::ptr::null(), &mut module) };
        if res != vk::Result::SUCCESS || module.is_null() {
            return Err(VulkanError::new(res, "Failed to create shader module"));
        }

        let mut bindings = Vec::new();
        let mut binding_index = 0u32;
        for (count, ty) in descriptor_types {
            for _ in 0..*count {
                bindings.push(vk::DescriptorSetLayoutBinding {
                    binding: binding_index,
                    descriptor_type: *ty,
                    descriptor_count: 1,
                    stage_flags: vk::ShaderStageFlags::COMPUTE,
                    ..Default::default()
                });
                binding_index += 1;
            }
        }

        let layout_info = vk::DescriptorSetLayoutCreateInfo {
            binding_count: bindings.len() as u32,
            p_bindings: bindings.as_ptr(),
            ..Default::default()
        };
        let mut layout = vk::DescriptorSetLayout::null();
        // invariant: fn pointer validated via need(); out-param only used this call; handle/pointer parameters are freshly created locals valid for the duration of this call.
        let res = unsafe {
            create_descriptor_set_layout(dev, &layout_info, std::ptr::null(), &mut layout)
        };
        if res != vk::Result::SUCCESS || layout.is_null() {
            // invariant: fn pointer validated via need(); out-param only used this call; handle/pointer parameters are freshly created locals valid for the duration of this call.
            unsafe { destroy_shader_module(dev, module, std::ptr::null()) };
            return Err(VulkanError::new(res, "Failed to create descriptor set layout"));
        }

        Ok(Self {
            shader_module: handle(module, move |m: vk::ShaderModule| {
                // invariant: `dev` is the creating device; deleter runs on
                // last owning clone drop.
                unsafe { destroy_shader_module(dev, m, std::ptr::null()) };
            }),
            descriptor_set_layout: handle(layout, move |l: vk::DescriptorSetLayout| {
                // invariant: fn pointer validated via need(); out-param only used this call; handle/pointer parameters are freshly created locals valid for the duration of this call.
                unsafe { destroy_descriptor_set_layout(dev, l, std::ptr::null()) };
            }),
        })
    }

    pub fn handle(&self) -> vk::ShaderModule {
        // invariant: valid while any clone of this ShaderModule is alive.
        unsafe { self.shader_module.handle() }
    }

    pub fn get_layout(&self) -> vk::DescriptorSetLayout {
        // invariant: valid while any clone of this ShaderModule is alive.
        unsafe { self.descriptor_set_layout.handle() }
    }
}
