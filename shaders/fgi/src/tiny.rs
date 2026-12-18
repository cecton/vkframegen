//! `tiny`: the open frame-generation network (TinyIFNet), as compute shaders.
//!
//! The network has RIFE's coarse-to-fine structure, shrunk for the frame
//! budget of the layer, with a per-frame feature encoder and a timestep
//! input and a local correlation of the two frames' features; `train/` holds
//! how it was trained, and `train/models/result.json` its log. Given the
//! previous frame `a`, the next frame `b` and the time `t` of the frame to
//! generate between them (the pass timestamp of the constant
//! buffer, `(i + 1) / N` for generated frame `i` of multiplier `N`), it
//! estimates two motion fields: where each pixel of the generated frame comes
//! from in `a`, and where it comes from in `b`. It also estimates a mask
//! saying how much of each to take. The generated frame is then both inputs
//! warped by their motion field and blended by the mask.
//!
//! Apart from the passes on the frames' colour (`tiny_e2_down`, `tiny_still`,
//! `tiny_blend`), every pass reads and writes images whose four channels hold
//! four feature channels; a feature map of `4n` channels is `n` images, its
//! *groups*. At levels 2 to 4 (`tiny_e2`–`tiny_e4`, `tiny_b2`, `tiny_b3`) a 3×3
//! convolution runs one thread per output pixel computing every output group, so
//! each input texel it fetches feeds all of them. At levels 5 and 6 (`tiny_e5`,
//! `tiny_b0`, `tiny_b1`) and in every transposed convolution it runs one thread
//! per output group (the dispatch's `z`) and per output pixel, or per input
//! pixel for the transposed convolution, which writes the 2×2 output pixels
//! above it: those maps are small (level 6 of a 1080p frame is 30×17, width by
//! height), and a thread computing every group would leave most of the GPU idle.
//!
//! Every loop over taps and input groups is unrolled (`unroll!`), so each
//! weight index is a constant: a loop the compiler keeps turns the weight
//! tables into indexed memory and the inputs into a run-time select.
//!
//! Level `l` of the pyramid is `1/2^l` of the frame reduced `k` times, `k`
//! the engine's flow scale (`resolution_inv_scale` in the constant buffer,
//! 1, 2 or 4: configured 1, 0.5 or 0.25): the whole network runs on a
//! smaller frame, and only `tiny_e2_down`, `tiny_still` and `tiny_blend` read or
//! write the frame itself.
//!
//! 1. Once per real frame, for the new frame only (the engine keeps the last
//!    two frames' features):
//!    - `tiny_e{l}_down`, `tiny_e{l}_res` for levels 2 to 5: a stride-2 3×3
//!      convolution with leaky ReLU from the level above, then a residual
//!      one: eight feature channels per level, two groups of features. Level
//!      2 comes from the frame's colour at level 1 (`2k×2k` averages, edges
//!      repeated), which `tiny_e2_down` samples from the frame as it goes.
//! 2. Once per generated frame, four blocks refine the estimate from level 5
//!    to level 2. Block `k` works at level `5 - k`:
//!    - `tiny_prep*` builds its input: block 0 takes both frames' features
//!      and `t` (17 channels in 5 groups); the others both frames' features
//!      warped by the estimate of the block before, upsampled ×2, then that
//!      estimate itself and `t` (22 channels in 6 groups: `a` features, `b`
//!      features, motion `a.xy b.xy`, then mask and `t`), with the
//!      correlation of the two frames' features over a 3×3 neighbourhood, as
//!      `train/student.py` computes it. Its last value goes in the free
//!      channel after `t` (block 0's group 4 is `(t, c8, 0, 0)`, the others'
//!      group 5 `(mask, t, c8, 0)`), its first eight in two groups of their
//!      own: block 0 takes 7 groups, the others 8. `train/export.py` moves
//!      the weights of these channels to match.
//!    - `tiny_b*_down`: a stride-2 3×3 convolution with leaky ReLU, to
//!      24 channels (blocks 0 and 1) or 16 (blocks 2 and 3) at half the
//!      block's level.
//!    - `tiny_b*_res0`, `tiny_b*_res1`: two residual 3×3 convolutions,
//!      `leaky(conv(x) + x)`.
//!    - `tiny_b*_up`: a stride-2 4×4 transposed convolution back to the
//!      block's level, giving a correction of the motion fields (4 channels:
//!      `a` then `b`, in pixels of that level) and of the mask logit, added
//!      to the estimate the block started from. Block 0 starts from none:
//!      its output is the first estimate.
//! 3. Once per real frame, `tiny_still` writes how static each pixel of the
//!    frame is, from how much the two frames differ around it
//!    (`static_weight`).
//! 4. `tiny_blend` upsamples the level-2 estimate `×4k` to the frame, warps
//!    both frames and blends them by `sigmoid(mask)`, then copies `a` where
//!    the two frames do not differ (`STATIC_COPY`), which keeps a static HUD
//!    sharp over a moving background. With `STATIC_OCCLUDE` the blend also
//!    turns away from a frame whose warp lands on a static pixel, so the HUD
//!    does not leak into the background moving past it.
//!
//! The weights are the trained ones, in `tiny_weights`, generated by
//! `train/export.py`. Convolutions pad with zeros like PyTorch's; the
//! upsamplings and warps sample with a bilinear clamp-to-edge sampler, which
//! is what PyTorch's `interpolate(align_corners=False)` and
//! `grid_sample(align_corners=True, padding_mode="border")` compute.

use spirv_std::glam::{IVec2, UVec2, UVec3, Vec2, Vec4};
use spirv_std::{Sampler, spirv};

use crate::ops::*;
use crate::tiny_weights as w;

/// Weights of a convolution from `I` groups to `O` groups over `K` taps:
/// per tap, per output group, per input group, four columns, column `j`
/// holding what input channel `j` of the group adds to the four outputs.
pub type Taps<const I: usize, const O: usize, const K: usize> = [[[[Vec4; 4]; I]; O]; K];

/// Leaky ReLU with RIFE's slope.
#[inline(always)]
fn leaky(x: Vec4) -> Vec4 {
    x.max(x * 0.2)
}

#[inline(always)]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + exp2(-x * core::f32::consts::LOG2_E))
}

#[inline(always)]
fn size_of(t: &Tex) -> IVec2 {
    let s: UVec2 = t.query_size_lod(0);
    IVec2::new(s.x as i32, s.y as i32)
}

#[inline(always)]
fn size_of_uav(u: &Uav) -> IVec2 {
    let s: UVec2 = u.query_size();
    IVec2::new(s.x as i32, s.y as i32)
}

#[inline(always)]
fn inside(p: IVec2, size: IVec2) -> bool {
    p.x >= 0 && p.y >= 0 && p.x < size.x && p.y < size.y
}

/// Texel `p` of `t`, or zero outside it (a convolution's zero padding).
#[inline(always)]
fn fetch(t: &Tex, p: IVec2, size: IVec2) -> Vec4 {
    let v: Vec4 = t.fetch(p.clamp(IVec2::ZERO, size - 1));
    select(inside(p, size), v, Vec4::ZERO)
}

/// Bilinear sample of `t` at pixel coordinate `p` (texel centers at
/// integers), clamped to the edge.
#[inline(always)]
fn sample_px(t: &Tex, s: &Sampler, p: Vec2, size: IVec2) -> Vec4 {
    sample_lod(t, s, (p + 0.5) / size.as_vec2(), 0.0)
}

/// Sample of the coarser level `t` at the position of pixel `p` of a level
/// `scale` times finer: PyTorch's `interpolate(scale_factor=scale)`.
#[inline(always)]
fn upsample(t: &Tex, s: &Sampler, p: IVec2, scale: f32) -> Vec4 {
    let coarse = (p.as_vec2() + 0.5) / scale;
    sample_lod(t, s, coarse / size_of(t).as_vec2(), 0.0)
}

/// Repeats `$body` once per literal, with `$v` bound to it: a loop the
/// compiler cannot keep.
macro_rules! unroll {
    ($v:ident in [$($n:literal),+] $body:block) => {
        $({
            let $v = $n;
            $body
        })+
    };
}

/// `acc += Σ_i w[i] · x[i]`: what the input groups `x` add to one output
/// group, `w[i]` holding the four columns of input group `i`.
#[inline(always)]
fn mac<const I: usize>(acc: &mut Vec4, x: &[Vec4; I], w: &[[Vec4; 4]; I]) {
    // the unrolled indices stop at the widest input, a block's eight groups
    const { assert!(I <= 8) };
    unroll!(i in [0, 1, 2, 3, 4, 5, 6, 7] {
        if i < I {
            let c = &w[i];
            let v = x[i];
            *acc += c[0] * v.x + c[1] * v.y + c[2] * v.z + c[3] * v.w;
        }
    });
}

/// Offset of tap `t` of a 3×3 kernel from its centre. Rows outer is the order
/// `train/export.py` writes the weight tables in, so `t` indexes them.
#[inline(always)]
fn tap3(t: usize) -> IVec2 {
    IVec2::new(t as i32 % 3 - 1, t as i32 / 3 - 1)
}

#[inline(always)]
fn pixel(id: UVec3) -> IVec2 {
    IVec2::new(id.x as i32, id.y as i32)
}

/// Texel `p` of `t` reduced `2K` times: the mean of its `2K×2K` texels, as
/// `K×K` bilinear taps, each at the corner shared by four texels, which the
/// filter averages; past the edge it repeats the last row or column. `K` is
/// a constant so the taps unroll: a loop bounded at run time made the whole
/// `tiny` chain 10% slower at x2 and flow scale 1.
#[inline(always)]
fn box_mean<const K: i32>(t: &Tex, s: &Sampler, p: IVec2) -> Vec4 {
    const { assert!(K <= 4) };
    let texel = 1.0 / size_of(t).as_vec2();
    let base = p * (2 * K);
    let mut acc = Vec4::ZERO;
    unroll!(j in [0, 1, 2, 3] {
        if j < K {
            unroll!(i in [0, 1, 2, 3] {
                if i < K {
                    let corner = base + IVec2::new(2 * i + 1, 2 * j + 1);
                    acc += sample_lod(t, s, corner.as_vec2() * texel, 0.0);
                }
            });
        }
    });
    acc * (1.0 / (K * K) as f32)
}

/// Texel `p` of pyramid level 1 of `frame` at flow scale `K`, of extent
/// `size`, or zero outside it (a convolution's zero padding).
#[inline(always)]
fn level1<const K: i32>(frame: &Tex, s: &Sampler, p: IVec2, size: IVec2) -> Vec4 {
    select(inside(p, size), box_mean::<K>(frame, s, p), Vec4::ZERO)
}

/// The time of the frame to generate, from the pass's constant buffer.
#[inline(always)]
fn timestamp(cb: &[Vec4; 3]) -> f32 {
    cb[1].w
}

/// The flow scale `k`, from the constant buffer.
#[inline(always)]
fn flow_scale(cb: &[Vec4; 3]) -> f32 {
    cb[1].z
}

/// The 3×3 local correlation of a block's two feature maps, given `ab(n)`,
/// both maps at neighbour `n` of the pixel (`[a0, a1, b0, b1]`, zero outside
/// the image): for each offset `d` in `[-1, 1]²`, `dy` outer and `dx` inner,
/// the mean over the eight channels of `a(p - d) · b(p + d)`. Nine values:
/// the first eight in two groups, then the last.
#[inline(always)]
fn correlation(ab: impl Fn(IVec2) -> [Vec4; 4]) -> ([Vec4; 2], f32) {
    let n = [
        ab(IVec2::new(-1, -1)),
        ab(IVec2::new(0, -1)),
        ab(IVec2::new(1, -1)),
        ab(IVec2::new(-1, 0)),
        ab(IVec2::new(0, 0)),
        ab(IVec2::new(1, 0)),
        ab(IVec2::new(-1, 1)),
        ab(IVec2::new(0, 1)),
        ab(IVec2::new(1, 1)),
    ];
    // offset `d` = tap `t`; `p - d` is tap `8 - t`
    let c = |t: usize| (n[8 - t][0].dot(n[t][2]) + n[8 - t][1].dot(n[t][3])) * 0.125;
    (
        [
            Vec4::new(c(0), c(1), c(2), c(3)),
            Vec4::new(c(4), c(5), c(6), c(7)),
        ],
        c(8),
    )
}

/// Input of block 0: both frames' features at level 5 (two groups each),
/// then `(t, c8, 0, 0)`, then their correlation's first eight values
/// (`correlation`).
#[spirv(compute(threads(8, 8, 1), entry_point_name = "tiny_prep0"))]
pub fn tiny_prep0(
    #[spirv(uniform, descriptor_set = 0, binding = 0)] cb: &[Vec4; 3],
    #[spirv(descriptor_set = 0, binding = 1)] a0: &Tex,
    #[spirv(descriptor_set = 0, binding = 2)] a1: &Tex,
    #[spirv(descriptor_set = 0, binding = 3)] b0: &Tex,
    #[spirv(descriptor_set = 0, binding = 4)] b1: &Tex,
    #[spirv(descriptor_set = 0, binding = 5)] x0: &Uav,
    #[spirv(descriptor_set = 0, binding = 6)] x1: &Uav,
    #[spirv(descriptor_set = 0, binding = 7)] x2: &Uav,
    #[spirv(descriptor_set = 0, binding = 8)] x3: &Uav,
    #[spirv(descriptor_set = 0, binding = 9)] x4: &Uav,
    #[spirv(descriptor_set = 0, binding = 10)] c0: &Uav,
    #[spirv(descriptor_set = 0, binding = 11)] c1: &Uav,
    #[spirv(global_invocation_id)] id: UVec3,
) {
    let p = pixel(id);
    let size = size_of(a0);
    if !inside(p, size) {
        return;
    }
    let ab = |d: IVec2| {
        let q = p + d;
        [
            fetch(a0, q, size),
            fetch(a1, q, size),
            fetch(b0, q, size),
            fetch(b1, q, size),
        ]
    };
    let x = ab(IVec2::ZERO);
    let (c, c8) = correlation(ab);
    unsafe {
        x0.write(p, x[0]);
        x1.write(p, x[1]);
        x2.write(p, x[2]);
        x3.write(p, x[3]);
        x4.write(p, Vec4::new(timestamp(cb), c8, 0.0, 0.0));
        c0.write(p, c[0]);
        c1.write(p, c[1]);
    }
}

/// Input of blocks 1 to 3 at their level: the estimate of the block before,
/// upsampled ×2 (motion in pixels doubles), both frames' features warped by
/// it (two groups each), the estimate itself and `t`, then the warped
/// features' correlation (`correlation`): (warped a, warped b, motion
/// a.xy b.xy, (mask, t, c8, 0), c0–c7). Each neighbour the correlation
/// reads is warped here by its own motion, so no pass waits on another to
/// store the warped features first.
#[spirv(compute(threads(8, 8, 1), entry_point_name = "tiny_prep"))]
pub fn tiny_prep(
    #[spirv(uniform, descriptor_set = 0, binding = 0)] cb: &[Vec4; 3],
    #[spirv(descriptor_set = 0, binding = 1)] s: &Sampler,
    #[spirv(descriptor_set = 0, binding = 2)] a0: &Tex,
    #[spirv(descriptor_set = 0, binding = 3)] a1: &Tex,
    #[spirv(descriptor_set = 0, binding = 4)] b0: &Tex,
    #[spirv(descriptor_set = 0, binding = 5)] b1: &Tex,
    #[spirv(descriptor_set = 0, binding = 6)] flow: &Tex,
    #[spirv(descriptor_set = 0, binding = 7)] mask: &Tex,
    #[spirv(descriptor_set = 0, binding = 8)] x0: &Uav,
    #[spirv(descriptor_set = 0, binding = 9)] x1: &Uav,
    #[spirv(descriptor_set = 0, binding = 10)] x2: &Uav,
    #[spirv(descriptor_set = 0, binding = 11)] x3: &Uav,
    #[spirv(descriptor_set = 0, binding = 12)] x4: &Uav,
    #[spirv(descriptor_set = 0, binding = 13)] x5: &Uav,
    #[spirv(descriptor_set = 0, binding = 14)] c0: &Uav,
    #[spirv(descriptor_set = 0, binding = 15)] c1: &Uav,
    #[spirv(global_invocation_id)] id: UVec3,
) {
    let p = pixel(id);
    let size = size_of(a0);
    if !inside(p, size) {
        return;
    }
    let motion = |q: IVec2| upsample(flow, s, q, 2.0) * 2.0;
    let ab = |d: IVec2| {
        let q = p + d;
        let f = motion(q);
        let at = q.as_vec2() + Vec2::new(f.x, f.y);
        let bt = q.as_vec2() + Vec2::new(f.z, f.w);
        let x = [
            sample_px(a0, s, at, size),
            sample_px(a1, s, at, size),
            sample_px(b0, s, bt, size),
            sample_px(b1, s, bt, size),
        ];
        let keep = inside(q, size);
        [
            select(keep, x[0], Vec4::ZERO),
            select(keep, x[1], Vec4::ZERO),
            select(keep, x[2], Vec4::ZERO),
            select(keep, x[3], Vec4::ZERO),
        ]
    };
    let x = ab(IVec2::ZERO);
    let (c, c8) = correlation(ab);
    let m = upsample(mask, s, p, 2.0).x;
    unsafe {
        x0.write(p, x[0]);
        x1.write(p, x[1]);
        x2.write(p, x[2]);
        x3.write(p, x[3]);
        x4.write(p, motion(p));
        x5.write(p, Vec4::new(m, timestamp(cb), c8, 0.0));
        c0.write(p, c[0]);
        c1.write(p, c[1]);
    }
}

/// Adds tap `$t`'s contribution to output group `$o` (the dispatch's `z`, a
/// run-time value): one arm per group, each indexing the weight table's group
/// with a constant, so the weights stay constants in the shader.
macro_rules! mac_group {
    ($acc:ident, $x:ident, $weights:path, $t:expr, $o:expr, [$($k:literal),+]) => {
        match $o {
            $($k => mac(&mut $acc, &$x, &$weights[$t][$k]),)+
            _ => {}
        }
    };
}

/// The value of the arm for group `o`, zero for none (indexing with `o`
/// itself would make the array indexable memory).
macro_rules! pick {
    ($o:expr, [$($k:literal => $v:expr),+]) => {
        match $o {
            $($k => $v,)+
            _ => Vec4::ZERO,
        }
    };
}

/// Write `v` to output group `o`'s image.
macro_rules! store_group {
    ($o:expr, $p:ident, $v:expr, [$($k:literal => $img:ident),+]) => {
        match $o {
            $($k => unsafe { $img.write($p, $v) },)+
            _ => {}
        }
    };
}

/// A 3×3 convolution entry point, in mode `all` (every output group in one
/// thread, so each fetched texel feeds all of them) or `per_group` (output
/// group `z` in its own thread, for maps too small to keep the GPU busy with
/// one thread per pixel).
/// `down` is stride 2, `leaky(conv(x))` at half the input's resolution; `res`
/// is the residual `leaky(conv(x) + x)` (input group `k` and output group `k`
/// are the same channels).
/// The input is images (`in`, one per group) or, as `level1`, the one group
/// of a frame's pyramid level 1, sampled from the frame at the flow scale of
/// the constant buffer.
macro_rules! conv3x3 {
    ($mode:ident $kind:ident, $(#[$doc:meta])* $name:ident = $entry:literal,
     $weights:path, $bias:path,
     in = [$i0:ident : $bi0:tt $(, $i:ident : $bi:tt)*],
     out = [$($k:literal => $o:ident : $bo:tt),+]) => {
        $(#[$doc])*
        #[spirv(compute(threads(8, 8, 1), entry_point_name = $entry))]
        pub fn $name(
            #[spirv(descriptor_set = 0, binding = $bi0)] $i0: &Tex,
            $(#[spirv(descriptor_set = 0, binding = $bi)] $i: &Tex,)*
            $(#[spirv(descriptor_set = 0, binding = $bo)] $o: &Uav,)+
            #[spirv(global_invocation_id)] id: UVec3,
        ) {
            let p = pixel(id);
            let size = size_of($i0);
            if !inside(p, conv3x3!(@out_size $kind, size)) {
                return;
            }
            conv3x3!(@body $mode $kind, id, p, $weights, $bias,
                q => [fetch($i0, q, size) $(, fetch($i, q, size))*], [$($k => $o),+]);
        }
    };
    ($mode:ident $kind:ident, $(#[$doc:meta])* $name:ident = $entry:literal,
     $weights:path, $bias:path,
     level1 = [$cb:ident : $bc:tt, $s:ident : $bs:tt, $frame:ident : $bf:tt],
     out = [$($k:literal => $o:ident : $bo:tt),+]) => {
        $(#[$doc])*
        #[spirv(compute(threads(8, 8, 1), entry_point_name = $entry))]
        pub fn $name(
            #[spirv(uniform, descriptor_set = 0, binding = $bc)] $cb: &[Vec4; 3],
            #[spirv(descriptor_set = 0, binding = $bs)] $s: &Sampler,
            #[spirv(descriptor_set = 0, binding = $bf)] $frame: &Tex,
            $(#[spirv(descriptor_set = 0, binding = $bo)] $o: &Uav,)+
            #[spirv(global_invocation_id)] id: UVec3,
        ) {
            let p = pixel(id);
            let k = flow_scale($cb) as i32;
            let size = (size_of($frame) + 2 * k - 1) / (2 * k);
            if !inside(p, conv3x3!(@out_size $kind, size)) {
                return;
            }
            // one body per flow scale, each with its taps unrolled
            if k == 1 {
                conv3x3!(@body $mode $kind, id, p, $weights, $bias,
                    q => [level1::<1>($frame, $s, q, size)], [$($k => $o),+]);
            } else if k == 2 {
                conv3x3!(@body $mode $kind, id, p, $weights, $bias,
                    q => [level1::<2>($frame, $s, q, size)], [$($k => $o),+]);
            } else {
                conv3x3!(@body $mode $kind, id, p, $weights, $bias,
                    q => [level1::<4>($frame, $s, q, size)], [$($k => $o),+]);
            }
        }
    };
    (@out_size down, $size:ident) => { ($size + 1) / 2 };
    (@out_size res, $size:ident) => { $size };
    (@centre down, $p:ident) => { $p * 2 };
    (@centre res, $p:ident) => { $p };
    (@body per_group $kind:ident, $id:ident, $p:ident, $weights:path,
     $bias:path, $q:ident => [$($x:expr),+], [$($k:literal => $o:ident),+]) => {
        let o = $id.z;
        let mut acc = pick!(o, [$($k => $bias[$k]),+]);
        unroll!(t in [0, 1, 2, 3, 4, 5, 6, 7, 8] {
            let $q = conv3x3!(@centre $kind, $p) + tap3(t);
            let x = [$($x),+];
            mac_group!(acc, x, $weights, t, o, [$($k),+]);
            conv3x3!(@residual_group $kind, acc, x, t, o, [$($k),+]);
        });
        store_group!(o, $p, leaky(acc), [$($k => $o),+]);
    };
    (@body all $kind:ident, $id:ident, $p:ident, $weights:path,
     $bias:path, $q:ident => [$($x:expr),+], [$($k:literal => $o:ident),+]) => {
        let mut acc = [$($bias[$k]),+];
        unroll!(t in [0, 1, 2, 3, 4, 5, 6, 7, 8] {
            let $q = conv3x3!(@centre $kind, $p) + tap3(t);
            let x = [$($x),+];
            $(mac(&mut acc[$k], &x, &$weights[t][$k]);)+
            conv3x3!(@residual_all $kind, acc, x, t, [$($k),+]);
        });
        $(unsafe { $o.write($p, leaky(acc[$k])) };)+
    };
    // the residual is the centre tap's input, already fetched
    (@residual_group down, $acc:ident, $x:ident, $t:ident, $o:ident, [$($k:literal),+]) => {};
    (@residual_group res, $acc:ident, $x:ident, $t:ident, $o:ident, [$($k:literal),+]) => {
        if $t == 4 {
            $acc += pick!($o, [$($k => $x[$k]),+]);
        }
    };
    (@residual_all down, $acc:ident, $x:ident, $t:ident, [$($k:literal),+]) => {};
    (@residual_all res, $acc:ident, $x:ident, $t:ident, [$($k:literal),+]) => {
        if $t == 4 {
            $($acc[$k] += $x[$k];)+
        }
    };
}

/// A stride-2 3×3 convolution entry point, `leaky(conv(x))` at half the
/// input's resolution, in mode `all` or `per_group` (see `conv3x3!`).
macro_rules! conv_down {
    ($mode:ident, $($rest:tt)*) => { conv3x3!($mode down, $($rest)*); };
}

/// A residual 3×3 convolution entry point, `leaky(conv(x) + x)`, in mode
/// `all` or `per_group` (see `conv3x3!`).
macro_rules! conv_res {
    ($mode:ident, $($rest:tt)*) => { conv3x3!($mode res, $($rest)*); };
}

/// A transposed 4×4 stride-2 convolution entry point, back to twice the
/// input's resolution: `z` 0 computes the motion fields (group 0), `z` 1 the
/// mask logit (group 1, `x`), each plus the estimate the block started from
/// when given (its input's motion group and the `x` of its mask group).
///
/// Output row `2y + py` only takes input rows whose kernel row has the parity
/// of `py + 1`: rows `y` and `y - 1` with kernel rows 1 and 3 for `py = 0`,
/// rows `y + 1` and `y` with kernel rows 0 and 2 for `py = 1`; likewise for
/// columns. Each thread works on one input texel and writes the 2×2 output
/// texels above it.
macro_rules! up4x4 {
    ($(#[$doc:meta])* $name:ident = $entry:literal, $weights:path, $bias:path,
     in = [$i0:ident : $bi0:tt $(, $i:ident : $bi:tt)*],
     $(base = [$bflow:ident : $bbf:tt, $bmask:ident : $bbm:tt],)?
     out = [$flow:ident : $bf:tt, $mask:ident : $bm:tt]) => {
        $(#[$doc])*
        #[spirv(compute(threads(8, 8, 1), entry_point_name = $entry))]
        pub fn $name(
            #[spirv(descriptor_set = 0, binding = $bi0)] $i0: &Tex,
            $(#[spirv(descriptor_set = 0, binding = $bi)] $i: &Tex,)*
            $(#[spirv(descriptor_set = 0, binding = $bbf)] $bflow: &Tex,
              #[spirv(descriptor_set = 0, binding = $bbm)] $bmask: &Tex,)?
            #[spirv(descriptor_set = 0, binding = $bf)] $flow: &Uav,
            #[spirv(descriptor_set = 0, binding = $bm)] $mask: &Uav,
            #[spirv(global_invocation_id)] id: UVec3,
        ) {
            let (p, o) = (pixel(id), id.z);
            let size = size_of($i0);
            if !inside(p, size) || o > 1 {
                return;
            }
            let out_size = size_of_uav($flow);
            unroll!(py in [0, 1] {
                unroll!(px in [0, 1] {
                    let mut acc = select(o == 0, $bias[0], $bias[1]);
                    unroll!(j in [0, 1] {
                        unroll!(i in [0, 1] {
                            let tap = ((2 * j + 1 - py) * 4 + 2 * i + 1 - px) as usize;
                            let q = p + IVec2::new(px - i, py - j);
                            let x = [fetch($i0, q, size) $(, fetch($i, q, size))*];
                            mac_group!(acc, x, $weights, tap, o, [0, 1]);
                        });
                    });
                    let out = p * 2 + IVec2::new(px, py);
                    if inside(out, out_size) {
                        $(
                            let base_flow: Vec4 = $bflow.fetch(out);
                            let base_mask: Vec4 = $bmask.fetch(out);
                            acc += select(
                                o == 0,
                                base_flow,
                                Vec4::new(base_mask.x, 0.0, 0.0, 0.0),
                            );
                        )?
                        if o == 0 {
                            unsafe { $flow.write(out, acc) };
                        } else {
                            unsafe { $mask.write(out, Vec4::new(acc.x, 0.0, 0.0, 0.0)) };
                        }
                    }
                });
            });
        }
    };
}

conv_down!(
    all,
    /// Encoder, level 2: from the frame's colour at level 1.
    tiny_e2_down = "tiny_e2_down", w::E2_DOWN, w::E2_DOWN_BIAS,
    level1 = [cb: 0, s: 1, frame: 2], out = [0 => h0: 3, 1 => h1: 4]
);
conv_res!(
    all,
    tiny_e2_res = "tiny_e2_res", w::E2_RES, w::E2_RES_BIAS,
    in = [x0: 0, x1: 1], out = [0 => h0: 2, 1 => h1: 3]
);

conv_down!(
    all,
    /// Encoder, level 3: from the level-2 features.
    tiny_e3_down = "tiny_e3_down", w::E3_DOWN, w::E3_DOWN_BIAS,
    in = [x0: 0, x1: 1], out = [0 => h0: 2, 1 => h1: 3]
);
conv_res!(
    all,
    tiny_e3_res = "tiny_e3_res", w::E3_RES, w::E3_RES_BIAS,
    in = [x0: 0, x1: 1], out = [0 => h0: 2, 1 => h1: 3]
);

conv_down!(
    all,
    /// Encoder, level 4: from the level-3 features.
    tiny_e4_down = "tiny_e4_down", w::E4_DOWN, w::E4_DOWN_BIAS,
    in = [x0: 0, x1: 1], out = [0 => h0: 2, 1 => h1: 3]
);
conv_res!(
    all,
    tiny_e4_res = "tiny_e4_res", w::E4_RES, w::E4_RES_BIAS,
    in = [x0: 0, x1: 1], out = [0 => h0: 2, 1 => h1: 3]
);

conv_down!(
    per_group,
    /// Encoder, level 5: from the level-4 features.
    tiny_e5_down = "tiny_e5_down", w::E5_DOWN, w::E5_DOWN_BIAS,
    in = [x0: 0, x1: 1], out = [0 => h0: 2, 1 => h1: 3]
);
conv_res!(
    per_group,
    tiny_e5_res = "tiny_e5_res", w::E5_RES, w::E5_RES_BIAS,
    in = [x0: 0, x1: 1], out = [0 => h0: 2, 1 => h1: 3]
);

conv_down!(
    per_group,
    /// Block 0, level 5 → 6: 17 channels and 9 correlations to 24.
    tiny_b0_down = "tiny_b0_down", w::B0_DOWN, w::B0_DOWN_BIAS,
    in = [x0: 0, x1: 1, x2: 2, x3: 3, x4: 4, x5: 5, x6: 6],
    out = [0 => h0: 7, 1 => h1: 8, 2 => h2: 9, 3 => h3: 10, 4 => h4: 11, 5 => h5: 12]
);
conv_res!(
    per_group,
    tiny_b0_res0 = "tiny_b0_res0", w::B0_RES0, w::B0_RES0_BIAS,
    in = [x0: 0, x1: 1, x2: 2, x3: 3, x4: 4, x5: 5],
    out = [0 => h0: 6, 1 => h1: 7, 2 => h2: 8, 3 => h3: 9, 4 => h4: 10, 5 => h5: 11]
);
conv_res!(
    per_group,
    tiny_b0_res1 = "tiny_b0_res1", w::B0_RES1, w::B0_RES1_BIAS,
    in = [x0: 0, x1: 1, x2: 2, x3: 3, x4: 4, x5: 5],
    out = [0 => h0: 6, 1 => h1: 7, 2 => h2: 8, 3 => h3: 9, 4 => h4: 10, 5 => h5: 11]
);
up4x4!(
    /// Block 0, level 6 → 5: the first estimate.
    tiny_b0_up = "tiny_b0_up", w::B0_UP, w::B0_UP_BIAS,
    in = [h0: 0, h1: 1, h2: 2, h3: 3, h4: 4, h5: 5],
    out = [flow: 6, mask: 7]
);

conv_down!(
    per_group,
    /// Block 1, level 4 → 5: 22 channels and 9 correlations to 24.
    tiny_b1_down = "tiny_b1_down", w::B1_DOWN, w::B1_DOWN_BIAS,
    in = [x0: 0, x1: 1, x2: 2, x3: 3, x4: 4, x5: 5, x6: 6, x7: 7],
    out = [0 => h0: 8, 1 => h1: 9, 2 => h2: 10, 3 => h3: 11, 4 => h4: 12, 5 => h5: 13]
);
conv_res!(
    per_group,
    tiny_b1_res0 = "tiny_b1_res0", w::B1_RES0, w::B1_RES0_BIAS,
    in = [x0: 0, x1: 1, x2: 2, x3: 3, x4: 4, x5: 5],
    out = [0 => h0: 6, 1 => h1: 7, 2 => h2: 8, 3 => h3: 9, 4 => h4: 10, 5 => h5: 11]
);
conv_res!(
    per_group,
    tiny_b1_res1 = "tiny_b1_res1", w::B1_RES1, w::B1_RES1_BIAS,
    in = [x0: 0, x1: 1, x2: 2, x3: 3, x4: 4, x5: 5],
    out = [0 => h0: 6, 1 => h1: 7, 2 => h2: 8, 3 => h3: 9, 4 => h4: 10, 5 => h5: 11]
);
up4x4!(
    /// Block 1, level 5 → 4.
    tiny_b1_up = "tiny_b1_up", w::B1_UP, w::B1_UP_BIAS,
    in = [h0: 0, h1: 1, h2: 2, h3: 3, h4: 4, h5: 5], base = [bflow: 6, bmask: 7],
    out = [flow: 8, mask: 9]
);

conv_down!(
    all,
    /// Block 2, level 3 → 4: 22 channels and 9 correlations to 16.
    tiny_b2_down = "tiny_b2_down", w::B2_DOWN, w::B2_DOWN_BIAS,
    in = [x0: 0, x1: 1, x2: 2, x3: 3, x4: 4, x5: 5, x6: 6, x7: 7],
    out = [0 => h0: 8, 1 => h1: 9, 2 => h2: 10, 3 => h3: 11]
);
conv_res!(
    all,
    tiny_b2_res0 = "tiny_b2_res0", w::B2_RES0, w::B2_RES0_BIAS,
    in = [x0: 0, x1: 1, x2: 2, x3: 3],
    out = [0 => h0: 4, 1 => h1: 5, 2 => h2: 6, 3 => h3: 7]
);
conv_res!(
    all,
    tiny_b2_res1 = "tiny_b2_res1", w::B2_RES1, w::B2_RES1_BIAS,
    in = [x0: 0, x1: 1, x2: 2, x3: 3],
    out = [0 => h0: 4, 1 => h1: 5, 2 => h2: 6, 3 => h3: 7]
);
up4x4!(
    /// Block 2, level 4 → 3.
    tiny_b2_up = "tiny_b2_up", w::B2_UP, w::B2_UP_BIAS,
    in = [h0: 0, h1: 1, h2: 2, h3: 3], base = [bflow: 4, bmask: 5],
    out = [flow: 6, mask: 7]
);

conv_down!(
    all,
    /// Block 3, level 2 → 3: 22 channels and 9 correlations to 16.
    tiny_b3_down = "tiny_b3_down", w::B3_DOWN, w::B3_DOWN_BIAS,
    in = [x0: 0, x1: 1, x2: 2, x3: 3, x4: 4, x5: 5, x6: 6, x7: 7],
    out = [0 => h0: 8, 1 => h1: 9, 2 => h2: 10, 3 => h3: 11]
);
conv_res!(
    all,
    tiny_b3_res0 = "tiny_b3_res0", w::B3_RES0, w::B3_RES0_BIAS,
    in = [x0: 0, x1: 1, x2: 2, x3: 3],
    out = [0 => h0: 4, 1 => h1: 5, 2 => h2: 6, 3 => h3: 7]
);
conv_res!(
    all,
    tiny_b3_res1 = "tiny_b3_res1", w::B3_RES1, w::B3_RES1_BIAS,
    in = [x0: 0, x1: 1, x2: 2, x3: 3],
    out = [0 => h0: 4, 1 => h1: 5, 2 => h2: 6, 3 => h3: 7]
);
up4x4!(
    /// Block 3, level 3 → 2: the final estimate.
    tiny_b3_up = "tiny_b3_up", w::B3_UP, w::B3_UP_BIAS,
    in = [h0: 0, h1: 1, h2: 2, h3: 3], base = [bflow: 4, bmask: 5],
    out = [flow: 6, mask: 7]
);

/// Copy the pixels that do not change between the two frames instead of
/// warping them. The motion field is too coarse to follow a HUD line a few
/// pixels wide, so without this a static HUD takes the motion of the
/// background behind it and comes out blurred.
const STATIC_COPY: bool = true;
/// Below this largest difference of the two frames over a pixel's 3×3
/// neighbourhood, the pixel is copied; above `STATIC_HI`, warped; between,
/// a smooth mix. A 3×3 neighbourhood rather than the pixel alone, so a moving
/// texture that matches itself by chance at one pixel is not copied.
const STATIC_LO: f32 = 2.0 / 255.0;
const STATIC_HI: f32 = 8.0 / 255.0;

/// How static pixel `p` is, 1 (copy `a`) to 0 (warp): from the largest
/// difference of `a` and `b` on any colour channel over its 3×3
/// neighbourhood, edges repeated.
#[inline(always)]
fn static_weight(a: &Tex, b: &Tex, p: IVec2, size: IVec2) -> f32 {
    let mut d = 0.0f32;
    unroll!(t in [0, 1, 2, 3, 4, 5, 6, 7, 8] {
        let q = (p + tap3(t)).clamp(IVec2::ZERO, size - 1);
        let va: Vec4 = a.fetch(q);
        let vb: Vec4 = b.fetch(q);
        let e = (va - vb).abs();
        d = d.max(e.x.max(e.y).max(e.z));
    });
    let x = ((d - STATIC_LO) / (STATIC_HI - STATIC_LO)).clamp(0.0, 1.0);
    1.0 - x * x * (3.0 - 2.0 * x)
}

/// Weight each frame's warp by how far its source is from a static pixel.
/// With linear motion the two sources lie on opposite sides of the pixel, so
/// when one lands on a static HUD the other usually sees the background the
/// HUD hides; the motion field is too coarse for the mask to learn this.
const STATIC_OCCLUDE: bool = true;
/// Below this sum of the two weights, both sources are static and the
/// network's mask is kept.
const OCCLUDE_MIN: f32 = 1e-3;

/// `static_weight` of every pixel, for `tiny_blend` to read at the pixel and
/// at both warps' sources. It depends on the two real frames only, and is
/// symmetric in them, so it runs once per real frame.
#[spirv(compute(threads(8, 8, 1), entry_point_name = "tiny_still"))]
pub fn tiny_still(
    #[spirv(descriptor_set = 0, binding = 0)] a: &Tex,
    #[spirv(descriptor_set = 0, binding = 1)] b: &Tex,
    #[spirv(descriptor_set = 0, binding = 2)] still: &Uav,
    #[spirv(global_invocation_id)] id: UVec3,
) {
    let p = pixel(id);
    let size = size_of(a);
    if !inside(p, size) {
        return;
    }
    let w = static_weight(a, b, p, size);
    unsafe { still.write(p, Vec4::new(w, 0.0, 0.0, 0.0)) };
}

/// The generated frame: the level-2 estimate upsampled `×4k` to the frame,
/// both frames warped by their motion, blended by `sigmoid(mask)` (with
/// `STATIC_OCCLUDE`, less of a frame whose source is static); with
/// `STATIC_COPY`, mixed towards `a` by `still`, `tiny_still`'s output.
#[spirv(compute(threads(8, 8, 1), entry_point_name = "tiny_blend"))]
pub fn tiny_blend(
    #[spirv(uniform, descriptor_set = 0, binding = 0)] cb: &[Vec4; 3],
    #[spirv(descriptor_set = 0, binding = 1)] s: &Sampler,
    #[spirv(descriptor_set = 0, binding = 2)] a: &Tex,
    #[spirv(descriptor_set = 0, binding = 3)] b: &Tex,
    #[spirv(descriptor_set = 0, binding = 4)] flow: &Tex,
    #[spirv(descriptor_set = 0, binding = 5)] mask: &Tex,
    #[spirv(descriptor_set = 0, binding = 6)] still: &Tex,
    #[spirv(descriptor_set = 0, binding = 7)] out: &Uav,
    #[spirv(global_invocation_id)] id: UVec3,
) {
    let p = pixel(id);
    let size = size_of(a);
    if !inside(p, size) {
        return;
    }
    let up = 4.0 * flow_scale(cb);
    let f = upsample(flow, s, p, up) * up;
    let m = sigmoid(upsample(mask, s, p, up).x);
    let pa = p.as_vec2() + Vec2::new(f.x, f.y);
    let pb = p.as_vec2() + Vec2::new(f.z, f.w);
    let wa = sample_px(a, s, pa, size);
    let wb = sample_px(b, s, pb, size);
    let blended = wa * m + wb * (1.0 - m);
    let warped = if STATIC_OCCLUDE {
        let ka = m * (1.0 - sample_px(still, s, pa, size).x);
        let kb = (1.0 - m) * (1.0 - sample_px(still, s, pb, size).x);
        let k = ka + kb;
        select(
            k >= OCCLUDE_MIN,
            (wa * ka + wb * kb) / k.max(OCCLUDE_MIN),
            blended,
        )
    } else {
        blended
    };
    let v = if STATIC_COPY {
        let w = fetch(still, p, size).x;
        warped + (fetch(a, p, size) - warped) * w
    } else {
        warped
    };
    unsafe { out.write(p, v) };
}
