//! The `tiny` network as the engine runs it (`fgi::pass::tiny`, shaders in
//! `shaders/fgi/src/tiny.rs`) against the PyTorch model it was exported
//! from, on the fixture `train/fixture.py` cuts out of a held-out game frame
//! triplet (`tests/data/tiny`).
//!
//! The shaders keep their intermediates in fp16 where PyTorch computes in
//! fp32, and the driver may fuse multiply-adds, so the two cannot agree bit
//! for bit; a wrong weight layout, binding or coordinate convention moves the
//! picture by far more than that rounding. The test bounds the mean and the
//! tail of the per-channel difference on the stored 8-bit values, and checks
//! that the engine's frame is as close to the real middle frame as PyTorch's.
//!
//! It needs a Vulkan device and skips itself without one.

use std::sync::Arc;

use ash::vk;
use vkframegen_x2::fgi::Model;
use vkframegen_x2::fgi::core::buffer::Buffer;
use vkframegen_x2::fgi::core::commandbuffer::CommandBuffer;
use vkframegen_x2::fgi::core::commandpool::CommandPool;
use vkframegen_x2::fgi::core::descriptorpool::DescriptorPool;
use vkframegen_x2::fgi::core::fence::Fence;
use vkframegen_x2::fgi::core::image::Image;
use vkframegen_x2::fgi::device::Device;
use vkframegen_x2::fgi::forward::{Posts, proc_of};
use vkframegen_x2::fgi::instance::Instance;
use vkframegen_x2::fgi::pass::EngineCtx;
use vkframegen_x2::fgi::pass::tiny::Tiny;
use vkframegen_x2::fgi::pool::resource::ResourcePool;
use vkframegen_x2::fgi::pool::shader::ShaderPool;

#[path = "common/require_gpu.rs"]
mod require_gpu;

const WIDTH: u32 = 384;
const HEIGHT: u32 = 256;
const FORMAT: vk::Format = vk::Format::R8G8B8A8_UNORM;
const FIXTURE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/tiny");

/// Mean |engine - PyTorch| over every channel, in 8-bit steps. fp16
/// rounding of the intermediates leaves well under one step on average
/// (0.06 on the reference GPU); scaling one weight table by 0.9 moves it to
/// 3 steps.
const MEAN_STEPS: f64 = 0.25;
/// Share of channels allowed more than `TAIL_STEPS` apart: a flow that
/// rounds differently can move a sharp edge by a fraction of a pixel, which
/// changes the few channels on the edge by several steps (none were more
/// than 2 steps apart on the reference GPU).
const TAIL_SHARE: f64 = 0.001;
const TAIL_STEPS: u8 = 4;
/// How much worse than PyTorch's the engine's frame may be, against the
/// real middle frame.
const PSNR_SLACK_DB: f64 = 0.1;

/// Pools, device and loader, in drop order (see `shader_parity`'s `Gpu`).
struct Gpu {
    command_pool: CommandPool,
    descriptor_pool: DescriptorPool,
    device: Device,
    _entry: ash::Entry,
}

impl Gpu {
    fn open() -> Option<Self> {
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

    fn posts(&self) -> &Arc<Posts> {
        self.device.posts()
    }

    fn proc<T: Copy>(&self, name: &std::ffi::CStr) -> T {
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

fn read(name: &str) -> Vec<u8> {
    let path = format!("{FIXTURE}/{name}.rgb");
    let data = std::fs::read(&path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    assert_eq!(data.len(), (WIDTH * HEIGHT * 3) as usize, "{path}: size");
    data
}

fn rgba(rgb: &[u8]) -> Vec<u8> {
    rgb.chunks(3)
        .flat_map(|p| [p[0], p[1], p[2], 255])
        .collect()
}

fn image(gpu: &Gpu, usage: vk::ImageUsageFlags) -> Image {
    Image::new(
        &gpu.device,
        vk::Extent2D {
            width: WIDTH,
            height: HEIGHT,
        },
        FORMAT,
        usage | vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED,
        vk::ImageAspectFlags::COLOR,
    )
    .expect("image")
}

fn barrier(gpu: &Gpu, cmd: &CommandBuffer, barrier: vk::ImageMemoryBarrier2<'_>) {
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

fn range() -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        level_count: 1,
        layer_count: 1,
        ..Default::default()
    }
}

fn region() -> vk::BufferImageCopy {
    vk::BufferImageCopy {
        image_subresource: vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        },
        image_extent: vk::Extent3D {
            width: WIDTH,
            height: HEIGHT,
            depth: 1,
        },
        ..Default::default()
    }
}

/// Record the upload of `data` into `image`, left in GENERAL and visible to
/// compute reads.
fn upload(gpu: &Gpu, cmd: &CommandBuffer, image: &Image, data: &[u8]) -> Buffer {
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
            &region(),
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
fn download(gpu: &Gpu, cmd: &CommandBuffer, image: &Image) -> Buffer {
    let staging = Buffer::new(
        &gpu.device,
        &vec![0u8; (WIDTH * HEIGHT * 4) as usize],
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
            &region(),
        )
    };
    staging
}

fn read_back(gpu: &Gpu, buffer: &Buffer) -> Vec<u8> {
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

fn psnr(rgb: &[u8], real: &[u8]) -> f64 {
    let mse = rgb
        .iter()
        .zip(real)
        .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
        .sum::<f64>()
        / rgb.len() as f64;
    10.0 * (255.0f64 * 255.0 / mse).log10()
}

#[test]
fn engine_matches_pytorch() {
    let Some(gpu) = Gpu::open() else {
        require_gpu::skip("tiny parity skipped: no usable Vulkan device");
        return;
    };
    let (prev, next, real, torch) = (read("prev"), read("next"), read("real"), read("torch"));

    let shaders = ShaderPool::new();
    let resources = ResourcePool::new(false, 1.0);
    let ctx = EngineCtx {
        device: gpu.device.clone(),
        command_pool: gpu.command_pool.clone(),
        descriptor_pool: gpu.descriptor_pool.clone(),
        generation_count: 1,
        flow_scale: 1.0,
        is_hdr: false,
        model: Model::Tiny,
        shaders: &shaders,
        resources: &resources,
    };
    // frame 0 reads `in_img_0` as the next frame and `in_img_1` as the
    // previous one, like the engine
    let in_next = image(&gpu, vk::ImageUsageFlags::TRANSFER_DST);
    let in_prev = image(&gpu, vk::ImageUsageFlags::TRANSFER_DST);
    let out = image(&gpu, vk::ImageUsageFlags::TRANSFER_SRC);
    let tiny = Tiny::with_outputs(&ctx, &in_next, &in_prev, vec![out.clone()]).expect("chain");

    let mut cmd = CommandBuffer::new(&gpu.device, &gpu.command_pool).expect("command buffer");
    cmd.begin().expect("begin");
    let _staging = [
        upload(&gpu, &cmd, &in_next, &rgba(&next)),
        upload(&gpu, &cmd, &in_prev, &rgba(&prev)),
    ];
    tiny.dispatch_frame(&cmd, 0).expect("frame");
    tiny.dispatch_pass(&cmd, 0, 0).expect("pass");
    let readback = download(&gpu, &cmd, &out);
    cmd.end().expect("end");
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
    let engine: Vec<u8> = read_back(&gpu, &readback)
        .chunks(4)
        .flat_map(|p| [p[0], p[1], p[2]])
        .collect();

    let diffs: Vec<u8> = engine
        .iter()
        .zip(&torch)
        .map(|(a, b)| a.abs_diff(*b))
        .collect();
    let mean = diffs.iter().map(|&d| f64::from(d)).sum::<f64>() / diffs.len() as f64;
    let tail = diffs.iter().filter(|&&d| d > TAIL_STEPS).count() as f64 / diffs.len() as f64;
    let worst = diffs.iter().max().copied().unwrap_or(0);
    let (psnr_engine, psnr_torch) = (psnr(&engine, &real), psnr(&torch, &real));
    eprintln!(
        "tiny vs PyTorch: mean {mean:.3} steps, {:.3}% over {TAIL_STEPS}, worst {worst}; \
         PSNR to the real frame: engine {psnr_engine:.2} dB, PyTorch {psnr_torch:.2} dB",
        tail * 100.0
    );
    assert!(
        mean <= MEAN_STEPS,
        "mean difference {mean:.3} steps over {MEAN_STEPS}"
    );
    assert!(
        tail <= TAIL_SHARE,
        "{:.3}% of channels differ by more than {TAIL_STEPS} steps (bound {:.3}%)",
        tail * 100.0,
        TAIL_SHARE * 100.0
    );
    assert!(
        psnr_engine >= psnr_torch - PSNR_SLACK_DB,
        "engine frame {psnr_engine:.2} dB from the real one, PyTorch's {psnr_torch:.2} dB"
    );
}
