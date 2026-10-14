use std::sync::Arc;

use ash::vk;
use ash::vk::Handle as _;

use crate::fgi::core::buffer::Buffer;
use crate::fgi::core::commandbuffer::CommandBuffer;
use crate::fgi::core::descriptorpool::DescriptorPool;
use crate::fgi::core::image::Image;
use crate::fgi::core::pipeline::Pipeline;
use crate::fgi::core::sampler::Sampler;
use crate::fgi::core::shadermodule::ShaderModule;
use crate::fgi::core::{handle, Handle};
use crate::fgi::device::Device;
use crate::fgi::error::{Result, VulkanError};
use crate::fgi::forward::need;

/// Descriptor set wrapper, C++-reference mirror, allocated
/// from the pool using the shader module's set layout, with `bind` and the
/// `DescriptorSetUpdateBuilder` update flow.
#[derive(Clone)]
pub struct DescriptorSet {
    descriptor_set: Handle<vk::DescriptorSet>,
}

impl DescriptorSet {
    pub fn new(device: &Device, pool: &DescriptorPool, shader_module: &ShaderModule) -> Result<Self> {
        let posts = device.posts();
        let allocate_descriptor_sets = need(
            posts,
            posts.allocate_descriptor_sets,
            "vkAllocateDescriptorSets",
        )?;
        let free_descriptor_sets = need(
            posts,
            posts.free_descriptor_sets,
            "vkFreeDescriptorSets",
        )?;
        let dev = device.handle();
        let pool_handle = pool.handle();
        // invariant: keep-alive capture — `pool_shared` is the pool's own
        // owning Handle (Arc<HandleBox>), mirroring the C++ `[pool = pool]`
        // by-value capture, so the pool cannot be destroyed (or its wrapper
        // handle freed) before this set's free runs.
        let pool_shared = pool.shared();

        let layout = shader_module.get_layout();
        let alloc_info = vk::DescriptorSetAllocateInfo {
            descriptor_pool: pool_handle,
            descriptor_set_count: 1,
            p_set_layouts: &layout,
            ..Default::default()
        };
        // invariant: `p_set_layouts` borrows `layout`, a live handle read from
        // the shader module wrapper, for the duration of this call.
        let mut descriptor_set = vk::DescriptorSet::null();
        let res = unsafe { allocate_descriptor_sets(dev, &alloc_info, &mut descriptor_set) };
        if res != vk::Result::SUCCESS || descriptor_set.is_null() {
            return Err(VulkanError::new(res, "Unable to allocate descriptor set"));
        }

        Ok(Self {
            descriptor_set: handle(descriptor_set, move |ds: vk::DescriptorSet| {
                // invariant: same call shape as the C++ — frees back into the
                // pool, whose owning Handle clone (`pool_shared`, an
                // Arc<HandleBox>, mirroring the C++ `[pool = pool]` capture)
                // is moved into this closure so the pool cannot be destroyed
                // before this free runs; the pool handle is read from that
                // clone, not from outer scope state.
                let res = unsafe {
                    let current_pool = pool_shared.handle();
                    free_descriptor_sets(dev, current_pool, 1, [ds].as_mut_ptr())
                };
                let _ = res;
            }),
        })
    }

    pub fn handle(&self) -> vk::DescriptorSet {
        // invariant: valid while any clone of this DescriptorSet is alive.
        unsafe { self.descriptor_set.handle() }
    }

    /// Start a descriptor update builder (C++ `update`).
    pub fn update(&self, device: &Device) -> DescriptorSetUpdateBuilder {
        DescriptorSetUpdateBuilder::new(device.posts().clone(), device, self.clone())
    }

    pub fn bind(
        &self,
        posts: &Arc<crate::fgi::forward::Posts>,
        command_buffer: &CommandBuffer,
        pipeline: &Pipeline,
    ) -> Result<()> {
        let cmd_bind_descriptor_sets = need(
            posts,
            posts.cmd_bind_descriptor_sets,
            "vkCmdBindDescriptorSets",
        )?;
        let descriptor_set = self.handle();
        // invariant: `layout` and `descriptor_set` are live handles; the
        // binding write happens while the command buffer is in Recording
        // state (Caller responsibility, as in the C++).
        let layout = pipeline.get_layout();
        unsafe {
            cmd_bind_descriptor_sets(
                command_buffer.handle(),
                vk::PipelineBindPoint::COMPUTE,
                layout,
                0,
                1,
                (&descriptor_set as *const vk::DescriptorSet).cast(),
                0,
                std::ptr::null(),
            );
        }
        Ok(())
    }
}

/// Builder payload entry, mirroring the C++ `entries` vector written via
/// `vkUpdateDescriptorSets` in one batch on `build()`.
enum Entry {
    Image {
        view: vk::ImageView,
        layout: vk::ImageLayout,
    },
    Sampler {
        handle: vk::Sampler,
    },
    Buffer {
        handle: vk::Buffer,
        range: u64,
    },
    Empty,
}

/// DescriptorSetUpdateBuilder, C++-reference mirror:
/// each `add` contributes write entries whose `pImageInfo`/`pBufferInfo`
/// allocations stay alive across the batched `vkUpdateDescriptorSets` call
/// (in C++ via stray `new`s deleted in `build()`; here via owned boxes held
/// until the end of `build()`).
pub struct DescriptorSetUpdateBuilder {
    posts: Arc<crate::fgi::forward::Posts>,
    device: vk::Device,
    set: DescriptorSet,
    entries: Vec<(vk::DescriptorType, Entry)>,
}

impl DescriptorSetUpdateBuilder {
    fn new(
        posts: Arc<crate::fgi::forward::Posts>,
        device: &Device,
        set: DescriptorSet,
    ) -> Self {
        Self {
            posts,
            device: device.handle(),
            set,
            entries: Vec::new(),
        }
    }

    pub fn add_image(mut self, ty: vk::DescriptorType, image: &Image) -> Self {
        self.entries.push((
            ty,
            Entry::Image {
                view: image.get_view(),
                layout: vk::ImageLayout::GENERAL,
            },
        ));
        self
    }

    pub fn add_sampler(mut self, ty: vk::DescriptorType, sampler: &Sampler) -> Self {
        self.entries.push((
            ty,
            Entry::Sampler {
                handle: sampler.handle(),
            },
        ));
        self
    }

    pub fn add_buffer(mut self, ty: vk::DescriptorType, buffer: &Buffer) -> Self {
        self.entries.push((
            ty,
            Entry::Buffer {
                handle: buffer.handle(),
                range: buffer.get_size() as u64,
            },
        ));
        self
    }

    /// Array variant, mirroring the C++ `add(type, array/vector)` overloads:
    /// one write entry per element, in order (binding indices advance).
    pub fn add_image_all(mut self, ty: vk::DescriptorType, images: &[Image]) -> Self {
        for image in images {
            self = self.add_image(ty, image);
        }
        self
    }

    pub fn add_sampler_all(mut self, ty: vk::DescriptorType, samplers: &[Sampler]) -> Self {
        for sampler in samplers {
            self = self.add_sampler(ty, sampler);
        }
        self
    }

    /// Optional variant, mirroring the C++ `add(type, optional)` overloads:
    /// the value entry when `Some`, an empty placeholder entry when `None`
    /// (binding indices advance either way).
    pub fn add_image_opt(self, ty: vk::DescriptorType, image: Option<&Image>) -> Self {
        match image {
            Some(image) => self.add_image(ty, image),
            None => self.add_empty(ty),
        }
    }

    /// Placeholder entry carrying a zero image info, mirroring the C++
    /// `add(VkDescriptorType)` overload.
    pub fn add_empty(mut self, ty: vk::DescriptorType) -> Self {
        self.entries.push((ty, Entry::Empty));
        self
    }

    /// Perform the batched `vkUpdateDescriptorSets` mirroring the C++
    /// `build()`.
    pub fn build(self) -> Result<()> {
        let update_descriptor_sets = need(
            &self.posts,
            self.posts.update_descriptor_sets,
            "vkUpdateDescriptorSets",
        )?;

        let dst_set = self.set.handle();

        // Pass 1: materialize every descriptor info into stable locals.
        let mut image_infos: Vec<vk::DescriptorImageInfo> =
            Vec::with_capacity(self.entries.len());
        let mut buffer_infos: Vec<vk::DescriptorBufferInfo> =
            Vec::with_capacity(self.entries.len());
        let mut info_slots: Vec<InfoSlot> = Vec::with_capacity(self.entries.len());
        for (ty, entry) in &self.entries {
            let _ = ty;
            match entry {
                Entry::Image { view, layout } => {
                    image_infos.push(vk::DescriptorImageInfo {
                        sampler: vk::Sampler::null(),
                        image_view: *view,
                        image_layout: *layout,
                    });
                    info_slots.push(InfoSlot::Image(image_infos.len() - 1));
                }
                Entry::Sampler { handle } => {
                    image_infos.push(vk::DescriptorImageInfo {
                        sampler: *handle,
                        image_view: vk::ImageView::null(),
                        image_layout: vk::ImageLayout::UNDEFINED,
                    });
                    info_slots.push(InfoSlot::Image(image_infos.len() - 1));
                }
                Entry::Buffer { handle, range } => {
                    buffer_infos.push(vk::DescriptorBufferInfo {
                        buffer: *handle,
                        offset: 0,
                        range: *range,
                    });
                    info_slots.push(InfoSlot::Buffer(buffer_infos.len() - 1));
                }
                Entry::Empty => {
                    image_infos.push(vk::DescriptorImageInfo::default());
                    info_slots.push(InfoSlot::Image(image_infos.len() - 1));
                }
            }
        }
        // both info vecs are frozen from here on, so any pointer taken below
        // stays valid until the end of this function.

        // Pass 2: build the writes; binding index = entry position (C++).
        let writes: Vec<vk::WriteDescriptorSet> = self
            .entries
            .iter()
            .zip(info_slots.iter())
            .enumerate()
            .map(|(binding, ((ty, _entry), slot))| {
                let (p_image_info, p_buffer_info) = match slot {
                    InfoSlot::Image(i) => {
                        (std::ptr::from_ref(&image_infos[*i]).cast(), std::ptr::null())
                    }
                    InfoSlot::Buffer(i) => {
                        (std::ptr::null(), std::ptr::from_ref(&buffer_infos[*i]).cast())
                    }
                };
                vk::WriteDescriptorSet {
                    dst_set,
                    dst_binding: binding as u32,
                    descriptor_count: 1,
                    descriptor_type: *ty,
                    p_image_info,
                    p_buffer_info,
                    ..Default::default()
                }
            })
            .collect();

        // invariant: writes reference `image_infos`/`buffer_infos`, both fully
        // built locals that outlive this call; no further mutation happens
        // before `vkUpdateDescriptorSets` returns.
        unsafe {
            update_descriptor_sets(
                self.device,
                writes.len() as u32,
                writes.as_ptr(),
                0,
                std::ptr::null(),
            );
        }
        Ok(())
    }
}

/// Which info vector holds the payload for one write entry.
enum InfoSlot {
    Image(usize),
    Buffer(usize),
}
