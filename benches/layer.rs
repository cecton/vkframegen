//! CPU-only micro-benchmarks of the layer-side helpers on the hook paths.
//! No Vulkan device needed (CI-safe).
//!
//! Run: `cargo bench --bench layer`

use std::hint::black_box;

use ash::vk::{self, Handle as _};
use criterion::{Criterion, criterion_group, criterion_main};
use vkframegen_x2::{hooks, layer, log_debug};

fn layer_helpers(c: &mut Criterion) {
    // a non-null fake device: unknown names fall through to the (empty)
    // chain lookup, hooked names return the layer's own entry point
    let device = vk::Device::from_raw(0x1234);

    let mut group = c.benchmark_group("layer");
    group.bench_function("gdpa/hooked", |b| {
        b.iter(|| layer::layer_vkGetDeviceProcAddr(black_box(device), c"vkDestroyDevice".as_ptr()));
    });
    group.bench_function("gdpa/unknown", |b| {
        b.iter(|| layer::layer_vkGetDeviceProcAddr(black_box(device), c"vkCmdDraw".as_ptr()));
    });
    group.bench_function("config_read", |b| b.iter(layer::read));
    group.bench_function("env_disabled", |b| b.iter(hooks::env_disabled));
    group.bench_function("rate_limit", |b| {
        b.iter(|| hooks::rate_limit(black_box("bench"), 5))
    });
    group.bench_function("rate_limit_success", |b| {
        b.iter(|| hooks::rate_limit_success(black_box("bench")));
    });
    group.bench_function("log_filtered", |b| {
        b.iter(|| log_debug!("bench {}", black_box(1)))
    });
    group.finish();
}

criterion_group!(benches, layer_helpers);
criterion_main!(benches);
