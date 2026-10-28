//! Vulkan helpers of the integration tests and the `eval` example that run
//! the engine's passes on a device of their own: open it, upload RGB frames
//! into images, read generated images back, submit and wait.
//!
//! Not every binary uses every helper.
#![allow(dead_code)]

use std::sync::Arc;

use ash::vk;
use vkframegen::fgi::core::buffer::Buffer;
use vkframegen::fgi::core::commandbuffer::CommandBuffer;
use vkframegen::fgi::core::commandpool::CommandPool;
use vkframegen::fgi::core::descriptorpool::DescriptorPool;
use vkframegen::fgi::core::fence::Fence;
use vkframegen::fgi::core::image::Image;
use vkframegen::fgi::device::Device;
use vkframegen::fgi::forward::{Posts, proc_of};
use vkframegen::fgi::instance::Instance;

/// The format of every frame the helpers handle: 8-bit RGBA.
pub const FORMAT: vk::Format = vk::Format::R8G8B8A8_UNORM;

/// Pools, device and loader, in drop order (see `shader_parity`'s `Gpu`).
pub struct Gpu {
    pub command_pool: CommandPool,
    pub descriptor_pool: DescriptorPool,
    pub device: Device,
    _entry: ash::Entry,
}

impl Gpu {
    /// The first usable device, or `None` without a loader or device.
    pub fn open() -> Option<Self> {
        let entry = unsafe { ash::Entry::load() }.ok()?;
        let instance = Instance::new(entry.static_fn().get_instance_proc_addr).ok()?;
        // the bench sentinel: "first usable device", no UUID match
        let device = Device::new(instance, 0x1463_ABAC).ok()?;
        let command_pool = CommandPool::new(&device).ok()?;
        let descriptor_pool = DescriptorPool::new(&device).ok()?;
        Some(Self {
            command_pool,
            descriptor_pool,
            device,
            _entry: entry,
        })
    }

    pub fn posts(&self) -> &Arc<Posts> {
        self.device.posts()
    }

    pub fn proc<T: Copy>(&self, name: &std::ffi::CStr) -> T {
        let gdpa = self
            .device
            .instance()
            .get_device_proc_addr_pfn()
            .expect("vkGetDeviceProcAddr");
        // invariant: `name` names a command whose prototype is exactly `T`
        proc_of(unsafe { gdpa(self.device.handle(), name.as_ptr()) })
            .unwrap_or_else(|| panic!("{} missing", name.to_string_lossy()))
    }
}

/// RGB rows as the opaque RGBA texels of `FORMAT`.
pub fn rgba(rgb: &[u8]) -> Vec<u8> {
    rgb.chunks(3)
        .flat_map(|p| [p[0], p[1], p[2], 255])
        .collect()
}

/// A storage and sampled image of `extent`, with `usage` besides.
pub fn image(gpu: &Gpu, extent: vk::Extent2D, usage: vk::ImageUsageFlags) -> Image {
    Image::new(
        &gpu.device,
        extent,
        FORMAT,
        usage | vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED,
        vk::ImageAspectFlags::COLOR,
    )
    .expect("image")
}

pub fn barrier(gpu: &Gpu, cmd: &CommandBuffer, barrier: vk::ImageMemoryBarrier2<'_>) {
    let info = vk::DependencyInfo {
        image_memory_barrier_count: 1,
        p_image_memory_barriers: &barrier,
        ..Default::default()
    };
    // invariant: fn pointer from the device table; `barrier` and `info`
    // outlive the call, and the buffer is recording
    unsafe {
        (gpu.posts()
            .cmd_pipeline_barrier2
            .expect("vkCmdPipelineBarrier2"))(cmd.handle(), &info)
    };
}

pub fn range() -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        level_count: 1,
        layer_count: 1,
        ..Default::default()
    }
}

pub fn region(extent: vk::Extent2D) -> vk::BufferImageCopy {
    vk::BufferImageCopy {
        image_subresource: vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        },
        image_extent: vk::Extent3D {
            width: extent.width,
            height: extent.height,
            depth: 1,
        },
        ..Default::default()
    }
}

/// Record the upload of `data` into `image`, left in GENERAL and visible to
/// compute reads.
pub fn upload(gpu: &Gpu, cmd: &CommandBuffer, image: &Image, data: &[u8]) -> Buffer {
    let staging =
        Buffer::new(&gpu.device, data, vk::BufferUsageFlags::TRANSFER_SRC).expect("staging");
    barrier(
        gpu,
        cmd,
        vk::ImageMemoryBarrier2 {
            src_stage_mask: vk::PipelineStageFlags2::ALL_COMMANDS,
            dst_stage_mask: vk::PipelineStageFlags2::COPY,
            dst_access_mask: vk::AccessFlags2::TRANSFER_WRITE,
            old_layout: vk::ImageLayout::UNDEFINED,
            new_layout: vk::ImageLayout::GENERAL,
            image: image.get_handle(),
            subresource_range: range(),
            ..Default::default()
        },
    );
    let copy: vk::PFN_vkCmdCopyBufferToImage = gpu.proc(c"vkCmdCopyBufferToImage");
    // invariant: device fn pointer; staging holds exactly the image's texels
    unsafe {
        copy(
            cmd.handle(),
            staging.handle(),
            image.get_handle(),
            vk::ImageLayout::GENERAL,
            1,
            &region(image.get_extent()),
        )
    };
    barrier(
        gpu,
        cmd,
        vk::ImageMemoryBarrier2 {
            src_stage_mask: vk::PipelineStageFlags2::COPY,
            src_access_mask: vk::AccessFlags2::TRANSFER_WRITE,
            dst_stage_mask: vk::PipelineStageFlags2::COMPUTE_SHADER,
            dst_access_mask: vk::AccessFlags2::SHADER_READ,
            old_layout: vk::ImageLayout::GENERAL,
            new_layout: vk::ImageLayout::GENERAL,
            image: image.get_handle(),
            subresource_range: range(),
            ..Default::default()
        },
    );
    image.set_layout(vk::ImageLayout::GENERAL);
    staging
}

/// Record the copy of `image` (written by compute) into a host buffer.
pub fn download(gpu: &Gpu, cmd: &CommandBuffer, image: &Image) -> Buffer {
    let extent = image.get_extent();
    let staging = Buffer::new(
        &gpu.device,
        &vec![0u8; (extent.width * extent.height * 4) as usize],
        vk::BufferUsageFlags::TRANSFER_DST,
    )
    .expect("readback buffer");
    barrier(
        gpu,
        cmd,
        vk::ImageMemoryBarrier2 {
            src_stage_mask: vk::PipelineStageFlags2::COMPUTE_SHADER,
            src_access_mask: vk::AccessFlags2::SHADER_WRITE,
            dst_stage_mask: vk::PipelineStageFlags2::COPY,
            dst_access_mask: vk::AccessFlags2::TRANSFER_READ,
            old_layout: vk::ImageLayout::GENERAL,
            new_layout: vk::ImageLayout::GENERAL,
            image: image.get_handle(),
            subresource_range: range(),
            ..Default::default()
        },
    );
    let copy: vk::PFN_vkCmdCopyImageToBuffer = gpu.proc(c"vkCmdCopyImageToBuffer");
    // invariant: device fn pointer; the buffer holds the whole image
    unsafe {
        copy(
            cmd.handle(),
            image.get_handle(),
            vk::ImageLayout::GENERAL,
            staging.handle(),
            1,
            &region(extent),
        )
    };
    staging
}

pub fn read_back(gpu: &Gpu, buffer: &Buffer) -> Vec<u8> {
    let posts = gpu.posts();
    let (map, unmap) = (
        posts.map_memory.expect("vkMapMemory"),
        posts.unmap_memory.expect("vkUnmapMemory"),
    );
    let size = buffer.get_size();
    let mut dst: *mut u8 = std::ptr::null_mut();
    // invariant: the buffer is HOST_VISIBLE|HOST_COHERENT, its copy has
    // completed, and it stays mapped only for the copy out
    unsafe {
        let res = map(
            gpu.device.handle(),
            buffer.get_memory(),
            0,
            size as u64,
            vk::MemoryMapFlags::empty(),
            (&mut dst as *mut *mut u8).cast(),
        );
        assert_eq!(res, vk::Result::SUCCESS, "map readback buffer");
        let data = std::slice::from_raw_parts(dst, size).to_vec();
        unmap(gpu.device.handle(), buffer.get_memory());
        data
    }
}

/// Submit `cmd` on the compute queue and wait for it to finish.
pub fn submit_and_wait(gpu: &Gpu, cmd: &mut CommandBuffer) {
    let fence = Fence::new(&gpu.device).expect("fence");
    cmd.submit(
        gpu.device.get_compute_queue(),
        Some(&fence),
        &[],
        None,
        &[],
        None,
    )
    .expect("submit");
    assert!(
        fence.wait(&gpu.device, u64::MAX).expect("wait"),
        "GPU did not finish"
    );
}
