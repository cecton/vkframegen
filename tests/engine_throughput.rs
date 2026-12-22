//! Speed guard for the frame-generation engine: one 1080p frame must stay
//! under a fixed ceiling, so a change that quietly gives up the fast path
//! fails a test instead of only showing up in a benchmark nobody compares.
//!
//! Own test binary: it initializes the process-global engine, which would
//! race the unit tests' process state, and it needs a GPU.
//!
//! Skips itself, with a message, when no usable Vulkan device is available
//! (a failure instead under `VKFRAMEGEN_REQUIRE_GPU=1`).
//!
//! Run: `cargo test --release --features lsfg --test engine_throughput -- --nocapture`
//!
//! ## Why a threshold and not a baseline
//!
//! Criterion in `benches/engine` compares a run against a saved baseline,
//! which is the right tool for tuning but needs a human to save the baseline
//! and interpret the report. This test has to fail on its own, so it states
//! one absolute bound instead. That bound sits above run-to-run and
//! card-to-card variance, so it only catches regressions of roughly 30% or
//! more: a dispatch grid that grew, a cache that stopped hitting, a pass that
//! runs twice. Losing the fused multiply-adds costs about 11% and is below its
//! resolution (see [`CEILING`]).
//!
//! ## Wall-clock bound
//!
//! The mean is measured on the wall clock, so any other load on the GPU counts
//! against it: do not run this test alongside other GPU work (a game, a
//! `cargo bench` in another terminal). Six parallel `cargo bench --features
//! lsfg --bench engine` runs pushed it to 1.75 ms.

use std::time::{Duration, Instant};

use ash::vk;
use vkframegen::fgi::{self, FdClaim};

#[path = "common/require_gpu.rs"]
mod require_gpu;

/// The engine's "first usable device" sentinel: no UUID match.
const FIRST_DEVICE: u64 = 0x1463_ABAC;
/// The format and size the layer gives the engine for a 1080p output.
const FORMAT: vk::Format = vk::Format::R16G16B16A16_SFLOAT;
const WIDTH: u32 = 1920;
const HEIGHT: u32 = 1080;
/// Presents timed, after the warm-up: long enough that one scheduling hiccup
/// cannot dominate the mean, short enough to keep the test around a second.
const ITERS: u32 = 200;
/// Minimum time spent generating frames before the timed ones. A fixed
/// handful of frames (~15 ms) left the GPU at whatever clock it idled at, and
/// the mean then came out at either ~440 or ~533 µs depending on that state.
const WARMUP: Duration = Duration::from_millis(500);
/// Presents per warm-up batch, drained before the next one so the warm-up
/// never queues more work than the timed loop does.
const WARMUP_BATCH: u32 = 30;

/// Ceiling for one generated frame, mean of `ITERS` back-to-back presents.
///
/// Reference on an RX 6900 XT (RADV NAVI21), after the warm-up: ~426 µs with
/// the rust-gpu shaders, ~474 µs with the original `NoContraction` blobs.
/// Both pass: the bound is ~31% above the reference so that it holds on a
/// slower card of the same class, which puts the ~11% of lost multiply-add
/// fusion out of reach.
const CEILING: Duration = Duration::from_micros(560);

/// Present once with the engine's `-1` fd sentinels (plain images, no
/// semaphore handoff).
fn present(id: i32) {
    fgi::present_context(id, &mut FdClaim::none(), &mut []).expect("present_context");
}

/// Name of the first physical device, for the failure message. `None` when no
/// loader or device is reachable, which is also the skip condition.
fn device_name() -> Option<String> {
    // invariant: the entry outlives every call made through it; the instance
    // is destroyed before the entry drops.
    let entry = unsafe { ash::Entry::load() }.ok()?;
    let instance =
        unsafe { entry.create_instance(&vk::InstanceCreateInfo::default(), None) }.ok()?;
    let devices = unsafe { instance.enumerate_physical_devices() }.ok()?;
    let device = *devices.first()?;
    let props = unsafe { instance.get_physical_device_properties(device) };
    let name = props
        .device_name_as_c_str()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|_| "<unnamed>".to_owned());
    // invariant: no work uses the instance any more, so it can be destroyed
    unsafe { instance.destroy_instance(None) };
    Some(name)
}

#[test]
fn one_frame_stays_under_the_ceiling() {
    // keep a requested copy of the layer inert in this process (escape
    // hatch); the engine enters its own guard, this covers the instance this
    // test builds
    unsafe { std::env::set_var("VKFRAMEGEN_DISABLE", "1") };
    let Some(gpu) = device_name() else {
        require_gpu::skip("engine throughput skipped: no usable Vulkan device");
        return;
    };

    // invariant: this test binary is the only user of the process-global
    // engine, and nothing else may initialize it concurrently
    if let Err(e) = unsafe { fgi::initialize(FIRST_DEVICE, false, 1.0, 1, fgi::Model::Lsfg) } {
        require_gpu::skip(&format!(
            "engine throughput skipped: no usable Vulkan device ({e})"
        ));
        return;
    }

    let extent = vk::Extent2D {
        width: WIDTH,
        height: HEIGHT,
    };
    let id = match fgi::create_context(None, None, Vec::new(), extent, FORMAT) {
        Ok(id) => id,
        Err(e) => {
            fgi::finalize();
            panic!("{gpu}: create_context {WIDTH}x{HEIGHT} failed: {e}");
        }
    };

    let warmup = Instant::now();
    while warmup.elapsed() < WARMUP {
        for _ in 0..WARMUP_BATCH {
            present(id);
        }
        fgi::wait_idle().expect("wait_idle during warm-up");
    }

    // GPU-bound throughput: submit back to back, drain once. Timing the
    // submits alone would measure the CPU side, which is not what regresses.
    fgi::wait_idle().expect("wait_idle before timing");
    let start = Instant::now();
    for _ in 0..ITERS {
        present(id);
    }
    fgi::wait_idle().expect("wait_idle after timing");
    let mean = start.elapsed() / ITERS;

    fgi::delete_context(id).expect("delete_context");
    fgi::finalize();

    assert!(
        mean <= CEILING,
        "{gpu}: one generated {WIDTH}x{HEIGHT} frame takes {mean:?} on average over {ITERS} \
         presents, over the {CEILING:?} ceiling.\n\
         Make sure no other GPU work ran at the same time. Otherwise the fast path is gone: \
         check that the shipped shaders in src/shaders still come from `cargo xtask shaders --lsfg` \
         (a stale or hand-edited module would do it), and compare the per-resolution numbers \
         with `cargo bench --features lsfg --bench engine`.",
    );
    eprintln!("{gpu}: {WIDTH}x{HEIGHT} frame {mean:?} (ceiling {CEILING:?})");
}
