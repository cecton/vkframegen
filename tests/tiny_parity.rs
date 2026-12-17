//! The `tiny` network as the engine runs it (`fgi::pass::tiny`, shaders in
//! `shaders/fgi/src/tiny.rs`) against the PyTorch model it was exported
//! from, on the fixture `train/fixture.py` cuts out of a held-out game window
//! (`tests/data/tiny`): two real frames four recorded frames apart and the
//! three frames between them, which x4 generates at times 1/4, 1/2 and 3/4.
//! The PyTorch frames are generated with `static_copy=True`, as the engine ships.
//!
//! The chain runs two real frames, as the engine does. Frame 0 encodes both
//! frames, `prev` then `next`, and generates the three frames from `prev` to
//! `next`. Frame 1 brings `prev` again as the new frame: it encodes it into
//! the other feature slot, reuses the features frame 0 encoded for `next`,
//! and generates the three frames from `next` back to `prev`. That covers
//! both frame parities, the feature slots and the pass timestamps. It runs
//! at flow scale 1 and 0.5 (the network on both frames reduced twice), each
//! against PyTorch's frames at that scale.
//!
//! The shaders keep their intermediates in fp16 where PyTorch computes in
//! fp32, and the driver may fuse multiply-adds, so the two cannot agree bit
//! for bit; a wrong weight layout, binding, timestamp or coordinate
//! convention moves the picture by far more than that rounding. The test
//! bounds the mean and the tail of the per-channel difference on the stored
//! 8-bit values, and checks that each engine frame is as close to the real
//! frame as PyTorch's.
//!
//! It needs a Vulkan device and skips itself without one.

use ash::vk;
use vkframegen::fgi::Model;
use vkframegen::fgi::core::buffer::Buffer;
use vkframegen::fgi::core::commandbuffer::CommandBuffer;
use vkframegen::fgi::core::image::Image;
use vkframegen::fgi::pass::EngineCtx;
use vkframegen::fgi::pass::tiny::Tiny;
use vkframegen::fgi::pool::resource::ResourcePool;
use vkframegen::fgi::pool::shader::ShaderPool;

#[path = "common/gpu.rs"]
mod gpu;
#[path = "common/require_gpu.rs"]
mod require_gpu;

use gpu::{Gpu, download, image, read_back, rgba, submit_and_wait, upload};

const WIDTH: u32 = 384;
const HEIGHT: u32 = 256;
const FIXTURE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/tiny");

/// Generated frames per real frame: x4, at times 1/4, 1/2 and 3/4.
const GENERATED: usize = 3;

/// Mean |engine - PyTorch| over every channel, in 8-bit steps. fp16
/// rounding of the intermediates leaves well under one step on average
/// (0.03 to 0.05 on the reference GPU, over the six generated frames at
/// each flow scale); scaling the first encoder's weights by 0.9 moves it to
/// 0.4 to 0.6 steps.
const MEAN_STEPS: f64 = 0.25;
/// Share of channels allowed more than `TAIL_STEPS` apart: a flow that
/// rounds differently can move a sharp edge by a fraction of a pixel, which
/// changes the few channels on the edge by several steps (on the reference
/// GPU 0.02% of channels were over 4 steps in one frame, the largest gap 11
/// steps).
const TAIL_SHARE: f64 = 0.001;
const TAIL_STEPS: u8 = 4;
/// How much worse than PyTorch's the engine's frame may be, against the
/// real frame.
const PSNR_SLACK_DB: f64 = 0.1;

fn extent() -> vk::Extent2D {
    vk::Extent2D {
        width: WIDTH,
        height: HEIGHT,
    }
}

fn read(name: &str) -> Vec<u8> {
    let path = format!("{FIXTURE}/{name}.rgb");
    let data = std::fs::read(&path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    assert_eq!(data.len(), (WIDTH * HEIGHT * 3) as usize, "{path}: size");
    data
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

/// Run real frame `frame` and its generated frames, after `uploads`, and
/// read the generated frames back as RGB.
fn run(
    gpu: &Gpu,
    tiny: &Tiny,
    outs: &[Image],
    frame: u64,
    uploads: &[(&Image, &[u8])],
) -> Vec<Vec<u8>> {
    let mut cmd = CommandBuffer::new(&gpu.device, &gpu.command_pool).expect("command buffer");
    cmd.begin().expect("begin");
    let _staging: Vec<Buffer> = uploads
        .iter()
        .map(|(image, rgb)| upload(gpu, &cmd, image, &rgba(rgb)))
        .collect();
    tiny.dispatch_frame(&cmd, frame).expect("frame");
    let mut readbacks = Vec::with_capacity(outs.len());
    for (pass, out) in outs.iter().enumerate() {
        tiny.dispatch_pass(&cmd, frame, pass as u64).expect("pass");
        readbacks.push(download(gpu, &cmd, out));
    }
    cmd.end().expect("end");
    submit_and_wait(gpu, &mut cmd);
    readbacks
        .iter()
        .map(|b| {
            read_back(gpu, b)
                .chunks(4)
                .flat_map(|p| [p[0], p[1], p[2]])
                .collect()
        })
        .collect()
}

/// Compare one engine frame with PyTorch's, both against the real frame;
/// the failure message, if any.
fn compare(name: &str, engine: &[u8], torch: &[u8], real: &[u8]) -> Option<String> {
    let diffs: Vec<u8> = engine
        .iter()
        .zip(torch)
        .map(|(a, b)| a.abs_diff(*b))
        .collect();
    let mean = diffs.iter().map(|&d| f64::from(d)).sum::<f64>() / diffs.len() as f64;
    let tail = diffs.iter().filter(|&&d| d > TAIL_STEPS).count() as f64 / diffs.len() as f64;
    let worst = diffs.iter().max().copied().unwrap_or(0);
    let (psnr_engine, psnr_torch) = (psnr(engine, real), psnr(torch, real));
    eprintln!(
        "{name}: mean {mean:.3} steps, {:.3}% over {TAIL_STEPS}, worst {worst}; \
         PSNR to the real frame: engine {psnr_engine:.2} dB, PyTorch {psnr_torch:.2} dB",
        tail * 100.0
    );
    if mean > MEAN_STEPS {
        Some(format!(
            "{name}: mean difference {mean:.3} steps over {MEAN_STEPS}"
        ))
    } else if tail > TAIL_SHARE {
        Some(format!(
            "{name}: {:.3}% of channels differ by more than {TAIL_STEPS} steps (bound {:.3}%)",
            tail * 100.0,
            TAIL_SHARE * 100.0
        ))
    } else if psnr_engine < psnr_torch - PSNR_SLACK_DB {
        Some(format!(
            "{name}: engine frame {psnr_engine:.2} dB from the real one, PyTorch's {psnr_torch:.2} dB"
        ))
    } else {
        None
    }
}

/// Run the chain at the engine's flow scale `flow_scale` and compare with
/// PyTorch's frames `torch_{tag}*`.
fn engine_matches_pytorch(flow_scale: f32, tag: &str) {
    let Some(gpu) = Gpu::open() else {
        require_gpu::skip("tiny parity skipped: no usable Vulkan device");
        return;
    };
    let (prev, next) = (read("prev"), read("next"));

    let shaders = ShaderPool::new();
    let resources = ResourcePool::new(false, flow_scale);
    let ctx = EngineCtx {
        device: gpu.device.clone(),
        command_pool: gpu.command_pool.clone(),
        descriptor_pool: gpu.descriptor_pool.clone(),
        generation_count: GENERATED as u64,
        flow_scale,
        is_hdr: false,
        model: Model::Tiny,
        shaders: &shaders,
        resources: &resources,
    };
    // frame 0 reads `in_img_0` as the next frame and `in_img_1` as the
    // previous one, like the engine; frame 1 reads them the other way round
    let in_0 = image(&gpu, extent(), vk::ImageUsageFlags::TRANSFER_DST);
    let in_1 = image(&gpu, extent(), vk::ImageUsageFlags::TRANSFER_DST);
    let outs: Vec<Image> = (0..GENERATED)
        .map(|_| image(&gpu, extent(), vk::ImageUsageFlags::TRANSFER_SRC))
        .collect();
    let tiny = Tiny::with_outputs(&ctx, &in_0, &in_1, outs.clone()).expect("chain");

    let forward = run(&gpu, &tiny, &outs, 0, &[(&in_0, &next), (&in_1, &prev)]);
    let backward = run(&gpu, &tiny, &outs, 1, &[]);

    let mut failures = Vec::new();
    for i in 1..=GENERATED {
        // pass i - 1 is at time i / 4 from the frame before; the real frame
        // at that time, going backward from `next`, is window frame 4 - i
        let real = read(&format!("real_{i}"));
        let real_back = read(&format!("real_{}", GENERATED + 1 - i));
        let cases = [
            (
                format!("{tag}frame 0, t = {i}/4"),
                &forward[i - 1],
                read(&format!("torch_{tag}{i}")),
                real,
            ),
            (
                format!("{tag}frame 1, t = {i}/4"),
                &backward[i - 1],
                read(&format!("torch_{tag}rev_{i}")),
                real_back,
            ),
        ];
        for (name, engine, torch, real) in cases {
            failures.extend(compare(&name, engine, &torch, &real));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn engine_matches_pytorch_at_flow_scale_1() {
    engine_matches_pytorch(1.0, "");
}

#[test]
fn engine_matches_pytorch_at_flow_scale_half() {
    engine_matches_pytorch(2.0, "fs2_");
}
