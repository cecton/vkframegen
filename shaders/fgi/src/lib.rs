//! rust-gpu compute shaders of the fgi engine.

#![no_std]

use spirv_std::glam::{UVec2, UVec3, Vec2, Vec4};
use spirv_std::{Image, Sampler, spirv};

/// Toolchain smoke shader: copies LOD 0 of `t0` into `u0`, sampling at
/// texel centers.
#[spirv(compute(threads(8, 8, 1)))]
pub fn smoke_copy(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(descriptor_set = 0, binding = 0)] s0: &Sampler,
    #[spirv(descriptor_set = 0, binding = 1)] t0: &Image!(2D, type=f32, sampled),
    #[spirv(descriptor_set = 0, binding = 2)] u0: &Image!(2D, type=f32, sampled=false),
) {
    let size: UVec2 = u0.query_size();
    if id.x >= size.x || id.y >= size.y {
        return;
    }
    let uv = (Vec2::new(id.x as f32, id.y as f32) + 0.5) / Vec2::new(size.x as f32, size.y as f32);
    let color: Vec4 = t0.sample_by_lod(*s0, uv, 0.0);
    // invariant: `id` is bounds-checked against the image size above
    unsafe { u0.write(id.truncate(), color) };
}
