//! Engine (fgi) benchmarks on the real GPU, headless: contexts are created
//! with the `-1` fd sentinel (plain images, no semaphore handoff), so no
//! window, swapchain or installed layer is involved. Skips itself when no
//! Vulkan device is available.
//!
//! Run: `cargo bench --bench engine`

use std::time::{Duration, Instant};

use ash::vk;
use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use vkframegen_x2::fgi::{self, FdClaim};

const FIRST_DEVICE: u64 = 0x1463_ABAC;
const FORMAT: vk::Format = vk::Format::R16G16B16A16_SFLOAT;
const RESOLUTIONS: [(&str, u32, u32); 3] = [
    ("1080p", 1920, 1080),
    ("1440p", 2560, 1440),
    ("2160p", 3840, 2160),
];
/// user-facing VKFRAMEGEN_FLOW_SCALE values; the engine takes the inverse
const FLOW_SCALES: [f32; 2] = [1.0, 0.5];

fn extent(w: u32, h: u32) -> vk::Extent2D {
    vk::Extent2D {
        width: w,
        height: h,
    }
}

fn present(id: i32) {
    fgi::present_context(id, &mut FdClaim::none(), &mut []).expect("present_context");
}

/// (Re)initialize the process-global engine for one flow scale.
fn init(flow_scale: f32) -> bool {
    fgi::finalize();
    match unsafe { fgi::initialize(FIRST_DEVICE, false, 1.0 / flow_scale, 1) } {
        Ok(()) => true,
        Err(e) => {
            eprintln!("engine bench skipped: no usable Vulkan device ({e})");
            false
        }
    }
}

fn engine(c: &mut Criterion) {
    // keep any installed copy of the layer out of the engine's own loader
    // instance (manifest disable_environment); single-threaded here
    unsafe { std::env::set_var("VKFRAMEGEN_DISABLE", "1") };
    for flow_scale in FLOW_SCALES {
        if !init(flow_scale) {
            return;
        }

        // CPU cost of one present_context with the GPU idle: what the game's
        // present thread pays for recording + submitting the engine work.
        let mut group = c.benchmark_group(format!("engine/cpu_record_submit/flow{flow_scale}"));
        for (name, w, h) in RESOLUTIONS {
            let id =
                fgi::create_context(None, None, Vec::new(), extent(w, h), FORMAT).expect("context");
            group.bench_function(BenchmarkId::from_parameter(name), |b| {
                b.iter_custom(|iters| {
                    let mut total = Duration::ZERO;
                    for _ in 0..iters {
                        fgi::wait_idle().expect("wait_idle");
                        let t = Instant::now();
                        present(id);
                        total += t.elapsed();
                    }
                    total
                });
            });
            fgi::delete_context(id).expect("delete");
        }
        group.finish();

        // GPU-bound throughput: back-to-back presents, drained at the end;
        // time per generated frame.
        let mut group = c.benchmark_group(format!("engine/gpu_frame/flow{flow_scale}"));
        group.sample_size(30);
        for (name, w, h) in RESOLUTIONS {
            let id =
                fgi::create_context(None, None, Vec::new(), extent(w, h), FORMAT).expect("context");
            group.bench_function(BenchmarkId::from_parameter(name), |b| {
                b.iter_custom(|iters| {
                    fgi::wait_idle().expect("wait_idle");
                    let t = Instant::now();
                    for _ in 0..iters {
                        present(id);
                    }
                    fgi::wait_idle().expect("wait_idle");
                    t.elapsed()
                });
            });
            fgi::delete_context(id).expect("delete");
        }
        group.finish();
    }

    // swapchain create/recreate latency on the engine side (shader and
    // pipeline caches warm after the first iteration)
    if !init(1.0) {
        return;
    }
    let mut group = c.benchmark_group("engine/create_context");
    group.sample_size(20);
    for (name, w, h) in RESOLUTIONS {
        group.bench_function(BenchmarkId::from_parameter(name), |b| {
            b.iter(|| {
                let id = fgi::create_context(None, None, Vec::new(), extent(w, h), FORMAT)
                    .expect("context");
                fgi::delete_context(id).expect("delete");
            });
        });
    }
    group.finish();
    fgi::finalize();
}

criterion_group!(benches, engine);
criterion_main!(benches);
