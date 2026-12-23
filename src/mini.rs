// Parts ported from lsfg-vk (MIT);
// see THIRD-PARTY-NOTICES.md.

use std::cell::RefCell;

use ash::vk;
use ash::vk::Handle as _;

use crate::fgi::FgiResult as Result;
use crate::fgi::VulkanError;
use crate::hooks::{NextDevice, rate_limit};
use crate::{log_debug, log_error};

/// Pick the first DEVICE_LOCAL memory type satisfying the requirement bits,
/// mirroring the reference `Image` ctor loop (first match wins).
pub fn choose_device_local_mem_type(
    type_bits: u32,
    memory_types: &[vk::MemoryType],
) -> Option<u32> {
    for (i, mem) in memory_types.iter().enumerate() {
        if i >= 32 {
            break;
        }
        if (type_bits & (1 << i)) != 0
            && mem
                .property_flags
                .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
        {
            return Some(i as u32);
        }
    }
    None
}

#[derive(Clone, Copy)]
pub struct ImageSlot {
    pub image: vk::Image,
    pub memory: vk::DeviceMemory,
    pub extent: vk::Extent2D,
    pub format: vk::Format,
    pub aspect_flags: vk::ImageAspectFlags,
}

pub struct Image {
    next: NextDevice,
    device: vk::Device,
    slot: ImageSlot,
}

impl Image {
    #[allow(clippy::too_many_arguments)]
    unsafe fn build(
        next: NextDevice,
        device: vk::Device,
        mem_props: &vk::PhysicalDeviceMemoryProperties,
        extent: vk::Extent2D,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
        aspect_flags: vk::ImageAspectFlags,
        export: bool,
        fd_out: *mut std::ffi::c_int,
    ) -> Result<Image> {
        log_debug!(
            "mini: image build extent={{w:{} h:{}}} format={:?} usage={:?} export={export}",
            extent.width,
            extent.height,
            format,
            usage
        );
        let err = |res: vk::Result, msg: &str| VulkanError::new(res, msg);

        let Some(create_image) = next.create_image else {
            return Err(VulkanError::new(
                vk::Result::ERROR_INITIALIZATION_FAILED,
                "no chain vkCreateImage",
            ));
        };
        let Some(allocate_memory) = next.allocate_memory else {
            return Err(VulkanError::new(
                vk::Result::ERROR_INITIALIZATION_FAILED,
                "no chain vkAllocateMemory",
            ));
        };
        let Some(bind_image_mem) = next.bind_image_mem else {
            return Err(VulkanError::new(
                vk::Result::ERROR_INITIALIZATION_FAILED,
                "no chain vkBindImageMemory",
            ));
        };
        let Some(get_image_mem_reqs) = next.image_mem_reqs else {
            return Err(VulkanError::new(
                vk::Result::ERROR_INITIALIZATION_FAILED,
                "no chain vkGetImageMemoryRequirements",
            ));
        };

        // create image; export path pNext-chains VkExternalMemoryImageCreateInfo
        let mut external_info = vk::ExternalMemoryImageCreateInfo::default()
            .handle_types(vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD);
        let mut desc = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D {
                width: extent.width,
                height: extent.height,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        if export {
            desc = desc.push_next(&mut external_info);
        }
        let mut image = vk::Image::null();
        let res = unsafe { create_image(device, &desc, std::ptr::null(), &mut image) };
        if res != vk::Result::SUCCESS || image == vk::Image::null() {
            return Err(err(res, "Failed to create Vulkan image"));
        }
        // owned from here on: every early return below drops `built`, whose
        // Drop destroys the image and frees the memory once it is attached
        let mut built = Image {
            next,
            device,
            slot: ImageSlot {
                image,
                memory: vk::DeviceMemory::null(),
                extent,
                format,
                aspect_flags,
            },
        };

        // find memory type
        let mut mem_reqs = vk::MemoryRequirements::default();
        unsafe { get_image_mem_reqs(device, image, &mut mem_reqs) };
        let mem_type = choose_device_local_mem_type(
            mem_reqs.memory_type_bits,
            wrapper_memory_types(mem_props),
        )
        .ok_or_else(|| {
            err(
                vk::Result::ERROR_UNKNOWN,
                "Unable to find memory type for image",
            )
        })?;

        // allocate dedicated memory; export path chains
        // VkExportMemoryAllocateInfo -> VkMemoryDedicatedAllocateInfo
        let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(image);
        let mut export_info = vk::ExportMemoryAllocateInfo::default()
            .handle_types(vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD);
        let mut alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(mem_reqs.size)
            .memory_type_index(mem_type);
        if export {
            export_info.p_next = &mut dedicated as *mut _ as *const std::ffi::c_void;
            alloc_info.p_next = &mut export_info as *mut _ as *const std::ffi::c_void;
        }
        let mut memory = vk::DeviceMemory::null();
        let res = unsafe { allocate_memory(device, &alloc_info, std::ptr::null(), &mut memory) };
        if res != vk::Result::SUCCESS || memory == vk::DeviceMemory::null() {
            return Err(err(res, "Failed to allocate memory for Vulkan image"));
        }
        built.slot.memory = memory;
        let res = unsafe { bind_image_mem(device, image, memory, 0) };
        if res != vk::Result::SUCCESS {
            return Err(err(res, "Failed to bind memory to Vulkan image"));
        }

        // obtain the sharing fd via the next layer
        if export {
            let Some(get_memory_fd) = next.get_memory_fd else {
                return Err(VulkanError::new(
                    vk::Result::ERROR_INITIALIZATION_FAILED,
                    "no chain vkGetMemoryFdKHR",
                ));
            };
            let fd_info = vk::MemoryGetFdInfoKHR::default()
                .memory(memory)
                .handle_type(vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD);
            let res = unsafe { get_memory_fd(device, &fd_info, fd_out) };
            let bad_fd = fd_out.is_null() || unsafe { *fd_out } < 0;
            if res != vk::Result::SUCCESS || bad_fd {
                return Err(err(res, "Failed to obtain sharing fd for Vulkan image"));
            }
        }

        Ok(built)
    }

    /// Plain internal image: no external pNext, no fd export.
    ///
    /// # Safety
    /// Live device + captured next-layer table required.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn plain_new(
        next: NextDevice,
        device: vk::Device,
        mem_props: &vk::PhysicalDeviceMemoryProperties,
        extent: vk::Extent2D,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
        aspect_flags: vk::ImageAspectFlags,
    ) -> Result<Image> {
        let mut unused_fd: std::ffi::c_int = -1;
        unsafe {
            Self::build(
                next,
                device,
                mem_props,
                extent,
                format,
                usage,
                aspect_flags,
                false,
                &mut unused_fd,
            )
        }
    }

    /// Export-capable image with opaque-fd memory export, mirroring the
    /// reference `Mini::Image` ctor.
    ///
    /// # Safety
    /// Live device + captured next-layer table required; `*fd` overwritten
    /// on success.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn export_new(
        next: NextDevice,
        device: vk::Device,
        mem_props: &vk::PhysicalDeviceMemoryProperties,
        extent: vk::Extent2D,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
        aspect_flags: vk::ImageAspectFlags,
        fd: *mut std::ffi::c_int,
    ) -> Result<Image> {
        unsafe {
            Self::build(
                next,
                device,
                mem_props,
                extent,
                format,
                usage,
                aspect_flags,
                true,
                fd,
            )
        }
    }

    #[inline]
    pub fn handle(&self) -> vk::Image {
        self.slot.image
    }
    #[inline]
    pub fn get_memory(&self) -> vk::DeviceMemory {
        self.slot.memory
    }
    #[inline]
    pub fn get_extent(&self) -> vk::Extent2D {
        self.slot.extent
    }
    #[inline]
    pub fn get_format(&self) -> vk::Format {
        self.slot.format
    }
    #[inline]
    pub fn get_aspect_flags(&self) -> vk::ImageAspectFlags {
        self.slot.aspect_flags
    }
}

fn wrapper_memory_types(props: &vk::PhysicalDeviceMemoryProperties) -> &[vk::MemoryType] {
    let count = props.memory_type_count as usize;
    if count > props.memory_types.len() {
        return &props.memory_types[..0];
    }
    &props.memory_types[..count]
}

impl std::fmt::Debug for Image {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Image")
            .field("extent", &self.slot.extent)
            .field("format", &self.slot.format)
            .finish()
    }
}

impl Drop for Image {
    fn drop(&mut self) {
        if self.slot.image != vk::Image::null() {
            match self.next.destroy_image {
                Some(f) => unsafe { f(self.device, self.slot.image, std::ptr::null()) },
                None => log_error!("mini: Drop Image: no chain vkDestroyImage; leaking image"),
            }
        }
        if self.slot.memory != vk::DeviceMemory::null() {
            match self.next.free_memory {
                Some(f) => unsafe { f(self.device, self.slot.memory, std::ptr::null()) },
                None => log_error!("mini: Drop Image: no chain vkFreeMemory; leaking memory"),
            }
        }
    }
}

pub struct Semaphore {
    next: NextDevice,
    device: vk::Device,
    semaphore: vk::Semaphore,
}

impl Semaphore {
    unsafe fn create(
        next: NextDevice,
        device: vk::Device,
        fd_out: Option<*mut std::ffi::c_int>,
    ) -> Result<Semaphore> {
        log_debug!("mini: semaphore create (export={})", fd_out.is_some());
        let Some(create_semaphore) = next.create_semaphore else {
            return Err(VulkanError::new(
                vk::Result::ERROR_INITIALIZATION_FAILED,
                "no chain vkCreateSemaphore",
            ));
        };
        // export path pNext-chains VkExportSemaphoreCreateInfo (opaque fd)
        let mut export_info = vk::ExportSemaphoreCreateInfo::default()
            .handle_types(vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_FD);
        let mut desc = vk::SemaphoreCreateInfo::default();
        if fd_out.is_some() {
            desc = desc.push_next(&mut export_info);
        }
        let mut semaphore = vk::Semaphore::null();
        let res = unsafe { create_semaphore(device, &desc, std::ptr::null(), &mut semaphore) };
        if res != vk::Result::SUCCESS || semaphore == vk::Semaphore::null() {
            return Err(VulkanError::new(res, "Unable to create semaphore"));
        }
        // owned from here on: a failed export drops it, destroying the handle
        let built = Semaphore {
            next,
            device,
            semaphore,
        };
        if let Some(fd_out) = fd_out {
            let Some(get_semaphore_fd) = next.get_semaphore_fd else {
                return Err(VulkanError::new(
                    vk::Result::ERROR_INITIALIZATION_FAILED,
                    "no chain vkGetSemaphoreFdKHR",
                ));
            };
            let fd_info = vk::SemaphoreGetFdInfoKHR::default()
                .semaphore(semaphore)
                .handle_type(vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_FD);
            let res = unsafe { get_semaphore_fd(device, &fd_info, fd_out) };
            let bad_fd = fd_out.is_null() || unsafe { *fd_out } < 0;
            if res != vk::Result::SUCCESS || bad_fd {
                return Err(VulkanError::new(res, "Unable to export semaphore to fd"));
            }
        }
        Ok(built)
    }

    /// # Safety
    /// Live device + captured next-layer table required.
    pub unsafe fn plain(next: NextDevice, device: vk::Device) -> Result<Semaphore> {
        unsafe { Self::create(next, device, None) }
    }

    /// # Safety
    /// Live device + captured next-layer table required; `*fd` overwritten.
    pub unsafe fn export(
        next: NextDevice,
        device: vk::Device,
        fd: *mut std::ffi::c_int,
    ) -> Result<Semaphore> {
        unsafe { Self::create(next, device, Some(fd)) }
    }

    #[inline]
    pub fn handle(&self) -> vk::Semaphore {
        self.semaphore
    }
}

impl Drop for Semaphore {
    fn drop(&mut self) {
        if self.semaphore != vk::Semaphore::null() {
            match self.next.destroy_semaphore {
                Some(f) => unsafe { f(self.device, self.semaphore, std::ptr::null()) },
                None => log_error!("mini: Drop Semaphore: no chain vkDestroySemaphore; leaking"),
            }
        }
    }
}

pub struct CommandPool {
    next: NextDevice,
    device: vk::Device,
    command_pool: vk::CommandPool,
}

impl CommandPool {
    /// # Safety
    /// Live device + captured next-layer table required.
    pub unsafe fn new(
        next: NextDevice,
        device: vk::Device,
        graphics_family_idx: u32,
    ) -> Result<CommandPool> {
        log_debug!("mini: command pool family={graphics_family_idx}");
        let Some(create_cmd_pool) = next.create_cmd_pool else {
            return Err(VulkanError::new(
                vk::Result::ERROR_INITIALIZATION_FAILED,
                "no chain vkCreateCommandPool",
            ));
        };
        let desc = vk::CommandPoolCreateInfo::default().queue_family_index(graphics_family_idx);
        let mut command_pool = vk::CommandPool::null();
        let res = unsafe { create_cmd_pool(device, &desc, std::ptr::null(), &mut command_pool) };
        if res != vk::Result::SUCCESS || command_pool == vk::CommandPool::null() {
            return Err(VulkanError::new(res, "Unable to create command pool"));
        }
        Ok(CommandPool {
            next,
            device,
            command_pool,
        })
    }

    #[inline]
    pub fn handle(&self) -> vk::CommandPool {
        self.command_pool
    }
}

impl Drop for CommandPool {
    fn drop(&mut self) {
        if self.command_pool != vk::CommandPool::null() {
            match self.next.destroy_cmd_pool {
                Some(f) => unsafe { f(self.device, self.command_pool, std::ptr::null()) },
                None => log_error!("mini: Drop CommandPool: no chain vkDestroyCommandPool"),
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CommandBufferState {
    Invalid,
    Empty,
    Recording,
    Full,
    Submitted,
}

pub struct CommandBuffer {
    next: NextDevice,
    device: vk::Device,
    command_pool: vk::CommandPool,
    command_buffer: vk::CommandBuffer,
    state: RefCell<CommandBufferState>,
}

impl CommandBuffer {
    /// # Safety
    /// Live device + captured next-layer table required.
    pub unsafe fn new(
        next: NextDevice,
        device: vk::Device,
        pool: &CommandPool,
    ) -> Result<CommandBuffer> {
        let Some(allocate_cmd) = next.allocate_cmd else {
            return Err(VulkanError::new(
                vk::Result::ERROR_INITIALIZATION_FAILED,
                "no chain vkAllocateCommandBuffers",
            ));
        };
        let Some(set_loader_data) = next.set_device_loader_data else {
            return Err(VulkanError::new(
                vk::Result::ERROR_INITIALIZATION_FAILED,
                "no chain vkSetDeviceLoaderData",
            ));
        };
        log_debug!(
            "mini: command buffer allocate pool={:#x}",
            pool.handle().as_raw()
        );
        let desc = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool.handle())
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let mut command_buffer = vk::CommandBuffer::null();
        let res = unsafe { allocate_cmd(device, &desc, &mut command_buffer) };
        if res != vk::Result::SUCCESS || command_buffer == vk::CommandBuffer::null() {
            return Err(VulkanError::new(res, "Unable to allocate command buffer"));
        }
        let res =
            unsafe { set_loader_data(device, command_buffer.as_raw() as *mut std::ffi::c_void) };
        if res != vk::Result::SUCCESS {
            return Err(VulkanError::new(
                res,
                "Unable to set device loader data for command buffer",
            ));
        }
        Ok(CommandBuffer {
            next,
            device,
            command_pool: pool.handle(),
            command_buffer,
            state: RefCell::new(CommandBufferState::Empty),
        })
    }

    #[inline]
    pub fn handle(&self) -> vk::CommandBuffer {
        self.command_buffer
    }

    #[inline]
    pub fn get_state(&self) -> CommandBufferState {
        *self.state.borrow()
    }

    pub fn begin(&self) -> Result<()> {
        if self.get_state() != CommandBufferState::Empty {
            return Err(VulkanError::new(
                vk::Result::ERROR_UNKNOWN,
                "Command buffer is not in Empty state",
            ));
        }
        let Some(begin_cmd) = self.next.begin_cmd else {
            return Err(VulkanError::new(
                vk::Result::ERROR_INITIALIZATION_FAILED,
                "no chain vkBeginCommandBuffer",
            ));
        };
        let begin_info = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        let res = unsafe { begin_cmd(self.command_buffer, &begin_info) };
        if res != vk::Result::SUCCESS {
            return Err(VulkanError::new(res, "Unable to begin command buffer"));
        }
        *self.state.borrow_mut() = CommandBufferState::Recording;
        Ok(())
    }

    pub fn end(&self) -> Result<()> {
        if self.get_state() != CommandBufferState::Recording {
            return Err(VulkanError::new(
                vk::Result::ERROR_UNKNOWN,
                "Command buffer is not in Recording state",
            ));
        }
        let Some(end_cmd) = self.next.end_cmd else {
            return Err(VulkanError::new(
                vk::Result::ERROR_INITIALIZATION_FAILED,
                "no chain vkEndCommandBuffer",
            ));
        };
        let res = unsafe { end_cmd(self.command_buffer) };
        if res != vk::Result::SUCCESS {
            return Err(VulkanError::new(res, "Unable to end command buffer"));
        }
        *self.state.borrow_mut() = CommandBufferState::Full;
        Ok(())
    }

    /// Submit: TOP_OF_PIPE wait stage for every wait semaphore, exactly like
    /// the reference `CommandBuffer::submit` (VkSubmitInfo, no timelines).
    pub fn submit(
        &self,
        queue: vk::Queue,
        wait_semaphores: &[vk::Semaphore],
        signal_semaphores: &[vk::Semaphore],
    ) -> Result<()> {
        if self.get_state() != CommandBufferState::Full {
            return Err(VulkanError::new(
                vk::Result::ERROR_UNKNOWN,
                "Command buffer is not in Full state",
            ));
        }
        // wait/signal semaphore arrays are dynamic in VkSubmitInfo; no fixed
        // protocol bound exists, so none is enforced here.
        let Some(queue_submit) = self.next.queue_submit else {
            return Err(VulkanError::new(
                vk::Result::ERROR_INITIALIZATION_FAILED,
                "no chain vkQueueSubmit",
            ));
        };
        let wait_stages = vec![vk::PipelineStageFlags::TOP_OF_PIPE; wait_semaphores.len()];
        log_debug!(
            "mini: submit waits={} signals={}",
            wait_semaphores.len(),
            signal_semaphores.len()
        );
        let submit_info = vk::SubmitInfo::default()
            .wait_semaphores(wait_semaphores)
            .wait_dst_stage_mask(&wait_stages)
            .command_buffers(std::slice::from_ref(&self.command_buffer))
            .signal_semaphores(signal_semaphores);
        let res = unsafe { queue_submit(queue, 1, &submit_info, vk::Fence::null()) };
        if res != vk::Result::SUCCESS {
            return Err(VulkanError::new(res, "Unable to submit command buffer"));
        }
        *self.state.borrow_mut() = CommandBufferState::Submitted;
        Ok(())
    }
}

impl Drop for CommandBuffer {
    fn drop(&mut self) {
        if self.command_buffer == vk::CommandBuffer::null() {
            return;
        }
        match self.next.free_cmd {
            Some(f) => unsafe {
                f(
                    self.device,
                    self.command_pool,
                    1,
                    std::slice::from_ref(&self.command_buffer).as_ptr(),
                )
            },
            None => log_error!("mini: Drop CommandBuffer: no chain vkFreeCommandBuffers"),
        }
    }
}

/// The two-layout blit dance, ported byte-faithful from the reference
/// `Utils::copyImage` (src/utils/utils.cpp): unconditional
/// `PRESENT_SRC→TRANSFER_SRC` barrier on the source,
/// `UNDEFINED→TRANSFER_DST` on the destination, then `vkCmdBlitImage`
/// (NEAREST), then both restored to `PRESENT_SRC` when requested.
///
/// # Safety
/// `buf` must be a recording command buffer; images live.
#[allow(clippy::too_many_arguments)]
pub unsafe fn copy_image(
    next: NextDevice,
    buf: vk::CommandBuffer,
    src: vk::Image,
    dst: vk::Image,
    width: u32,
    height: u32,
    pre: vk::PipelineStageFlags,
    post: vk::PipelineStageFlags,
    make_src_presentable: bool,
    make_dst_presentable: bool,
) -> Result<()> {
    log_debug!(
        "mini: copyImage src={:#x} dst={:#x} {}x{} pre={:?} post={:?} srcpresent={make_src_presentable} dstpresent={make_dst_presentable}",
        src.as_raw(),
        dst.as_raw(),
        width,
        height,
        pre,
        post
    );
    let Some(cmd_pipeline_barrier) = next.cmd_pipeline_barrier else {
        if rate_limit("mini.copyImage.no_barrier", 5) {
            log_error!("mini: copyImage: no chain vkCmdPipelineBarrier");
        }
        return Err(VulkanError::new(
            vk::Result::ERROR_INITIALIZATION_FAILED,
            "no chain vkCmdPipelineBarrier",
        ));
    };
    let Some(cmd_blit_image) = next.cmd_blit_image else {
        if rate_limit("mini.copyImage.no_blit", 5) {
            log_error!("mini: copyImage: no chain vkCmdBlitImage");
        }
        return Err(VulkanError::new(
            vk::Result::ERROR_INITIALIZATION_FAILED,
            "no chain vkCmdBlitImage",
        ));
    };

    let src_barrier = vk::ImageMemoryBarrier::default()
        .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
        .old_layout(vk::ImageLayout::PRESENT_SRC_KHR)
        .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
        .src_queue_family_index(u32::MAX)
        .dst_queue_family_index(u32::MAX)
        .image(src)
        .subresource_range(
            vk::ImageSubresourceRange::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .level_count(1)
                .layer_count(1),
        );
    let dst_barrier = vk::ImageMemoryBarrier::default()
        .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
        .old_layout(vk::ImageLayout::UNDEFINED)
        .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
        .src_queue_family_index(u32::MAX)
        .dst_queue_family_index(u32::MAX)
        .image(dst)
        .subresource_range(
            vk::ImageSubresourceRange::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .level_count(1)
                .layer_count(1),
        );
    let barriers = [src_barrier, dst_barrier];
    unsafe {
        cmd_pipeline_barrier(
            buf,
            pre,
            vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            0,
            std::ptr::null(),
            0,
            std::ptr::null(),
            barriers.len() as u32,
            barriers.as_ptr(),
        )
    };

    let image_blit = vk::ImageBlit::default()
        .src_subresource(
            vk::ImageSubresourceLayers::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .layer_count(1),
        )
        .src_offsets([
            vk::Offset3D::default(),
            vk::Offset3D {
                x: width as i32,
                y: height as i32,
                z: 1,
            },
        ])
        .dst_subresource(
            vk::ImageSubresourceLayers::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .layer_count(1),
        )
        .dst_offsets([
            vk::Offset3D::default(),
            vk::Offset3D {
                x: width as i32,
                y: height as i32,
                z: 1,
            },
        ]);
    unsafe {
        cmd_blit_image(
            buf,
            src,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            dst,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            1,
            &image_blit,
            vk::Filter::NEAREST,
        )
    };

    if make_src_presentable {
        let present_barrier = vk::ImageMemoryBarrier::default()
            .old_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
            .new_layout(vk::ImageLayout::PRESENT_SRC_KHR)
            .src_queue_family_index(u32::MAX)
            .dst_queue_family_index(u32::MAX)
            .image(src)
            .subresource_range(
                vk::ImageSubresourceRange::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .level_count(1)
                    .layer_count(1),
            );
        unsafe {
            cmd_pipeline_barrier(
                buf,
                vk::PipelineStageFlags::TRANSFER,
                post,
                vk::DependencyFlags::empty(),
                0,
                std::ptr::null(),
                0,
                std::ptr::null(),
                1,
                &present_barrier,
            )
        };
    }

    if make_dst_presentable {
        let present_barrier = vk::ImageMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::MEMORY_READ)
            .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .new_layout(vk::ImageLayout::PRESENT_SRC_KHR)
            .src_queue_family_index(u32::MAX)
            .dst_queue_family_index(u32::MAX)
            .image(dst)
            .subresource_range(
                vk::ImageSubresourceRange::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .level_count(1)
                    .layer_count(1),
            );
        unsafe {
            cmd_pipeline_barrier(
                buf,
                vk::PipelineStageFlags::TRANSFER,
                post,
                vk::DependencyFlags::empty(),
                0,
                std::ptr::null(),
                0,
                std::ptr::null(),
                1,
                &present_barrier,
            )
        };
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mem_type_first_device_local_match() {
        let mt = |flags: u32| vk::MemoryType {
            property_flags: vk::MemoryPropertyFlags::from_raw(flags),
            heap_index: 0,
        };
        let types = [mt(0), mt(0x1), mt(0x11), mt(0x3)];
        // MemoryPropertyFlags DEVICE_LOCAL = 0x1; first matching set wins
        assert_eq!(choose_device_local_mem_type(0b1111, &types), Some(1));
    }

    #[test]
    fn mem_type_respects_bits() {
        let types = [vk::MemoryType {
            property_flags: vk::MemoryPropertyFlags::DEVICE_LOCAL,
            heap_index: 0,
        }];
        assert_eq!(choose_device_local_mem_type(0, &types), None);
    }

    #[test]
    fn mem_type_none() {
        let types = [vk::MemoryType {
            property_flags: vk::MemoryPropertyFlags::HOST_VISIBLE,
            heap_index: 0,
        }];
        assert_eq!(choose_device_local_mem_type(1, &types), None);
    }

    /// Error-path ownership: a stub `NextDevice` counts live images, memory
    /// and semaphores, and fails one chosen step of the build.
    mod ownership {
        use super::*;
        use std::cell::Cell;

        #[derive(Clone, Copy, PartialEq)]
        enum Fail {
            None,
            MemoryType,
            Allocate,
            Bind,
            MemoryFd,
            SemaphoreFd,
        }

        thread_local! {
            static FAIL: Cell<Fail> = const { Cell::new(Fail::None) };
            static IMAGES: Cell<i32> = const { Cell::new(0) };
            static MEMORY: Cell<i32> = const { Cell::new(0) };
            static SEMAPHORES: Cell<i32> = const { Cell::new(0) };
        }

        fn bump(c: &'static std::thread::LocalKey<Cell<i32>>, d: i32) {
            c.with(|c| c.set(c.get() + d));
        }
        fn live(c: &'static std::thread::LocalKey<Cell<i32>>) -> i32 {
            c.with(Cell::get)
        }
        fn failing(f: Fail) -> bool {
            FAIL.with(Cell::get) == f
        }
        fn res(f: Fail) -> vk::Result {
            if failing(f) {
                vk::Result::ERROR_OUT_OF_DEVICE_MEMORY
            } else {
                vk::Result::SUCCESS
            }
        }

        unsafe extern "system" fn create_image(
            _: vk::Device,
            _: *const vk::ImageCreateInfo<'_>,
            _: *const vk::AllocationCallbacks<'_>,
            out: *mut vk::Image,
        ) -> vk::Result {
            bump(&IMAGES, 1);
            unsafe { *out = vk::Image::from_raw(0x10) };
            vk::Result::SUCCESS
        }
        unsafe extern "system" fn destroy_image(
            _: vk::Device,
            _: vk::Image,
            _: *const vk::AllocationCallbacks<'_>,
        ) {
            bump(&IMAGES, -1);
        }
        unsafe extern "system" fn mem_reqs(
            _: vk::Device,
            _: vk::Image,
            r: *mut vk::MemoryRequirements,
        ) {
            unsafe {
                (*r).memory_type_bits = if failing(Fail::MemoryType) { 0 } else { 1 };
                (*r).size = 64;
            }
        }
        unsafe extern "system" fn allocate_memory(
            _: vk::Device,
            _: *const vk::MemoryAllocateInfo<'_>,
            _: *const vk::AllocationCallbacks<'_>,
            out: *mut vk::DeviceMemory,
        ) -> vk::Result {
            if failing(Fail::Allocate) {
                return res(Fail::Allocate);
            }
            bump(&MEMORY, 1);
            unsafe { *out = vk::DeviceMemory::from_raw(0x20) };
            vk::Result::SUCCESS
        }
        unsafe extern "system" fn free_memory(
            _: vk::Device,
            _: vk::DeviceMemory,
            _: *const vk::AllocationCallbacks<'_>,
        ) {
            bump(&MEMORY, -1);
        }
        unsafe extern "system" fn bind_image_mem(
            _: vk::Device,
            _: vk::Image,
            _: vk::DeviceMemory,
            _: u64,
        ) -> vk::Result {
            res(Fail::Bind)
        }
        unsafe extern "system" fn get_memory_fd(
            _: vk::Device,
            _: *const vk::MemoryGetFdInfoKHR<'_>,
            fd: *mut i32,
        ) -> vk::Result {
            unsafe { *fd = if failing(Fail::MemoryFd) { -1 } else { 1000 } };
            res(Fail::MemoryFd)
        }
        unsafe extern "system" fn create_semaphore(
            _: vk::Device,
            _: *const vk::SemaphoreCreateInfo<'_>,
            _: *const vk::AllocationCallbacks<'_>,
            out: *mut vk::Semaphore,
        ) -> vk::Result {
            bump(&SEMAPHORES, 1);
            unsafe { *out = vk::Semaphore::from_raw(0x30) };
            vk::Result::SUCCESS
        }
        unsafe extern "system" fn destroy_semaphore(
            _: vk::Device,
            _: vk::Semaphore,
            _: *const vk::AllocationCallbacks<'_>,
        ) {
            bump(&SEMAPHORES, -1);
        }
        unsafe extern "system" fn get_semaphore_fd(
            _: vk::Device,
            _: *const vk::SemaphoreGetFdInfoKHR<'_>,
            fd: *mut i32,
        ) -> vk::Result {
            unsafe { *fd = if failing(Fail::SemaphoreFd) { -1 } else { 1001 } };
            res(Fail::SemaphoreFd)
        }

        fn stub_next() -> NextDevice {
            // invariant: NextDevice is all Option<fn>; zeroed == every slot None
            let mut n: NextDevice = unsafe { std::mem::zeroed() };
            n.create_image = Some(create_image);
            n.destroy_image = Some(destroy_image);
            n.image_mem_reqs = Some(mem_reqs);
            n.allocate_memory = Some(allocate_memory);
            n.free_memory = Some(free_memory);
            n.bind_image_mem = Some(bind_image_mem);
            n.get_memory_fd = Some(get_memory_fd);
            n.create_semaphore = Some(create_semaphore);
            n.destroy_semaphore = Some(destroy_semaphore);
            n.get_semaphore_fd = Some(get_semaphore_fd);
            n
        }

        fn export_image(fail: Fail) -> Result<Image> {
            FAIL.with(|f| f.set(fail));
            let mut memory_types = [vk::MemoryType::default(); vk::MAX_MEMORY_TYPES];
            memory_types[0].property_flags = vk::MemoryPropertyFlags::DEVICE_LOCAL;
            let props = vk::PhysicalDeviceMemoryProperties {
                memory_type_count: 1,
                memory_types,
                ..Default::default()
            };
            let mut fd = -1;
            unsafe {
                Image::export_new(
                    stub_next(),
                    vk::Device::from_raw(1),
                    &props,
                    vk::Extent2D {
                        width: 8,
                        height: 8,
                    },
                    vk::Format::R16G16B16A16_SFLOAT,
                    vk::ImageUsageFlags::TRANSFER_DST,
                    vk::ImageAspectFlags::COLOR,
                    &mut fd,
                )
            }
        }

        #[test]
        fn image_build_failures_release_everything() {
            for (fail, msg) in [
                (Fail::MemoryType, "Unable to find memory type"),
                (Fail::Allocate, "Failed to allocate memory"),
                (Fail::Bind, "Failed to bind memory"),
                (Fail::MemoryFd, "Failed to obtain sharing fd"),
            ] {
                // the error must come from the injected step, not an earlier one
                let e = export_image(fail).unwrap_err();
                assert!(e.msg.starts_with(msg), "{e}");
                assert_eq!(live(&IMAGES), 0, "image leaked");
                assert_eq!(live(&MEMORY), 0, "memory leaked");
            }
        }

        #[test]
        fn image_success_owns_until_drop() {
            let img = export_image(Fail::None).unwrap();
            assert_eq!((live(&IMAGES), live(&MEMORY)), (1, 1));
            drop(img);
            assert_eq!((live(&IMAGES), live(&MEMORY)), (0, 0));
        }

        #[test]
        fn semaphore_export_failure_destroys_semaphore() {
            FAIL.with(|f| f.set(Fail::SemaphoreFd));
            let mut fd = -1;
            let Err(e) =
                (unsafe { Semaphore::export(stub_next(), vk::Device::from_raw(1), &mut fd) })
            else {
                panic!("semaphore export should have failed");
            };
            assert!(e.msg.starts_with("Unable to export semaphore"), "{e}");
            assert_eq!(live(&SEMAPHORES), 0, "semaphore leaked");
        }
    }
}
