//! Hand-written primitives the transpiled shaders are built from. Each one
//! emits exactly the SPIR-V instruction the source modules used, so a
//! generated shader issues the same instructions as the blob it came from.

use core::arch::asm;

use spirv_std::glam::{IVec2, Vec2, Vec4};
use spirv_std::{Image, Sampler};

/// Sampled 2D texture (the `t#` registers).
pub type Tex = Image!(2D, type=f32, sampled);
/// Storage 2D image of unknown format (the `u#` registers).
pub type Uav = Image!(2D, type=f32, sampled=false);

macro_rules! glsl {
    ($(#[$doc:meta])* $name:ident($($arg:ident),+) = $op:literal) => {
        $(#[$doc])*
        #[inline]
        pub fn $name($($arg: f32),+) -> f32 {
            let mut result = 0.0;
            // invariant: one GLSL.std.450 instruction on f32 values; writes
            // only `result`
            unsafe {
                asm!(
                    "%glsl = OpExtInstImport \"GLSL.std.450\"",
                    concat!("%result = OpExtInst typeof*{result} %glsl ", $op $(, " {", stringify!($arg), "}")+),
                    "OpStore {result} %result",
                    $($arg = in(reg) $arg,)+
                    result = in(reg) &mut result,
                );
            }
            result
        }
    };
}

glsl!(/// GLSL.std.450 `FAbs`
    fabs(x) = "4");
glsl!(/// GLSL.std.450 `Exp2`
    exp2(x) = "29");
glsl!(/// GLSL.std.450 `Log2`
    log2(x) = "30");
glsl!(/// GLSL.std.450 `Fma`
    fma(a, b, c) = "50");
glsl!(/// GLSL.std.450 `NMin`: the other operand when one is NaN
    nmin(a, b) = "79");
glsl!(/// GLSL.std.450 `NMax`: the other operand when one is NaN
    nmax(a, b) = "80");

/// `OpSelect`: `a` when `cond`, else `b`, without a branch.
#[inline]
pub fn select<T: Copy + Default>(cond: bool, a: T, b: T) -> T {
    let mut result = T::default();
    // invariant: reads the three locals, writes only `result`
    unsafe {
        asm!(
            "%cond = OpLoad _ {cond}",
            "%a = OpLoad _ {a}",
            "%b = OpLoad _ {b}",
            "%result = OpSelect typeof*{result} %cond %a %b",
            "OpStore {result} %result",
            cond = in(reg) &cond,
            a = in(reg) &a,
            b = in(reg) &b,
            result = in(reg) &mut result,
        );
    }
    result
}

/// `OpUDiv`, without the zero-divisor panic of `/`.
#[inline]
pub fn udiv(a: u32, b: u32) -> u32 {
    let mut result = 0;
    // invariant: integer division writes only `result`
    unsafe {
        asm!(
            "%result = OpUDiv typeof*{result} {a} {b}",
            "OpStore {result} %result",
            a = in(reg) a,
            b = in(reg) b,
            result = in(reg) &mut result,
        );
    }
    result
}

/// `OpUMod`, without the zero-divisor panic of `%`.
#[inline]
pub fn umod(a: u32, b: u32) -> u32 {
    let mut result = 0;
    // invariant: integer remainder writes only `result`
    unsafe {
        asm!(
            "%result = OpUMod typeof*{result} {a} {b}",
            "OpStore {result} %result",
            a = in(reg) a,
            b = in(reg) b,
            result = in(reg) &mut result,
        );
    }
    result
}

/// `OpControlBarrier(Workgroup, Workgroup, 0x6108)`: wait for the whole
/// workgroup with acquire-release, workgroup memory, make-available and
/// make-visible semantics, as in the source modules.
#[inline]
pub fn barrier() {
    spirv_std::arch::control_barrier::<2, 2, 0x6108>();
}

/// `OpImageSampleExplicitLod` with `Lod`.
#[inline]
pub fn sample_lod(t: &Tex, s: &Sampler, coord: Vec2, lod: f32) -> Vec4 {
    t.sample_by_lod(*s, coord, lod)
}

/// `OpImageSampleExplicitLod` with `Lod|ConstOffset (X, Y)`.
#[inline]
pub fn sample_lod_offset<const X: i32, const Y: i32>(
    t: &Tex,
    s: &Sampler,
    coord: Vec2,
    lod: f32,
) -> Vec4 {
    let mut result = Vec4::ZERO;
    // invariant: reads the image, sampler and coordinate, writes only
    // `result`; the offset is a compile-time constant as SPIR-V requires
    unsafe {
        asm!(
            "%int = OpTypeInt 32 1",
            "%x = OpConstant %int {x}",
            "%y = OpConstant %int {y}",
            "%offset = OpConstantComposite typeof*{offset_type} %x %y",
            "%image = OpLoad _ {t}",
            "%sampler = OpLoad _ {s}",
            "%coord = OpLoad _ {coord}",
            "%sampled = OpSampledImage _ %image %sampler",
            "%result = OpImageSampleExplicitLod typeof*{result} %sampled %coord Lod|ConstOffset {lod} %offset",
            "OpStore {result} %result",
            x = const X,
            y = const Y,
            offset_type = in(reg) &IVec2::ZERO,
            t = in(reg) t,
            s = in(reg) s,
            coord = in(reg) &coord,
            lod = in(reg) lod,
            result = in(reg) &mut result,
        );
    }
    result
}
