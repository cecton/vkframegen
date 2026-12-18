//! The `tiny` network (shaders/fgi/src/tiny.rs) as an engine chain: the
//! project's own frame-generation model, an alternative to the LSFG chain
//! (mipmaps → alpha → beta → gamma/delta → generate) selected by
//! `Model::Tiny`.
//!
//! Per real frame it encodes the new frame into a feature pyramid
//! (`dispatch_frame`, the context's first command buffer), into one of two
//! slots: the next frame's features are in slot `frame_count % 2`, the
//! previous frame's, encoded one frame earlier, in the other (frame 0
//! encodes both). Per generated frame it runs the four refinement blocks at
//! that frame's timestamp and warps and blends into its output
//! (`dispatch_pass`, one command buffer per pass), reading how static each
//! pixel is from the map `tiny_still` writes once per real frame, so it
//! supports every multiplier.

use ash::vk;

use crate::fgi::core::buffer::Buffer;
use crate::fgi::core::commandbuffer::CommandBuffer;
use crate::fgi::core::descriptorset::DescriptorSet;
use crate::fgi::core::image::Image;
use crate::fgi::core::pipeline::Pipeline;
use crate::fgi::core::sampler::Sampler;
use crate::fgi::core::shadermodule::ShaderModule;
use crate::fgi::device::Device;
use crate::fgi::error::{Result, VulkanError};
use crate::fgi::pass::EngineCtx;
use crate::fgi::pass::mipmaps::input_for_frame;
use crate::fgi::utils::BarrierBuilder;

use vk::DescriptorType as D;

/// Pyramid levels of the frames: 1 (half the frame, or a quarter or an
/// eighth at flow scale 0.5 or 0.25) to 5. Level 1 is the frame's colour,
/// which `tiny_e2_down` samples from the frame (no image holds it),
/// levels 2 to 5 its features (`FEATURE_GROUPS` groups of four channels).
const LEVELS: usize = 5;
const FEATURE_GROUPS: usize = 2;
/// Each block's input level, coarse to fine, and its input width in groups
/// of four channels. Fixed by the shaders. An input is both frames'
/// features, then block 0's `t` or the other blocks' motion, mask and `t`,
/// with the correlation's last value in the free channel after `t`; then
/// two groups of correlation.
const BLOCK_LEVEL: [usize; 4] = [5, 4, 3, 2];
const BLOCK_INPUT_GROUPS: [usize; 4] = [7, 8, 8, 8];
/// Where the two correlation groups start in a block's input.
const CORR_AT: [usize; 4] = [5, 6, 6, 6];
/// The groups of the motion and of the mask and `t` in the input of blocks 1
/// to 3: `FLOW_AT` and the one after it.
const FLOW_AT: usize = 4;
const BLOCK_GROUPS: [usize; 4] = [6, 6, 4, 4];
/// The finest level whose 3×3 convolutions are dispatched one thread per
/// output group (`z`); finer ones compute every group in one thread. Fixed by
/// the shaders' `per_group` and `all` modes.
const PER_GROUP_FROM_LEVEL: usize = 5;

/// Format of every intermediate image (pyramid, features, estimates).
const FORMAT: vk::Format = vk::Format::R16G16B16A16_SFLOAT;
/// Format of `tiny_still`'s map: one weight from 0 to 1 per pixel of the
/// frame, which 8 bits hold closely enough for a blend weight.
const STILL_FORMAT: vk::Format = vk::Format::R8_UNORM;

/// Descriptor-type table of each `tiny` shader, in binding order.
pub(crate) fn tiny_shader_table(name: &str) -> Option<Vec<(usize, vk::DescriptorType)>> {
    Some(match name {
        "tiny_e2_down" => vec![
            (1, D::UNIFORM_BUFFER),
            (1, D::SAMPLER),
            (1, D::SAMPLED_IMAGE),
            (FEATURE_GROUPS, D::STORAGE_IMAGE),
        ],
        "tiny_prep0" => vec![
            (1, D::UNIFORM_BUFFER),
            (4, D::SAMPLED_IMAGE),
            (BLOCK_INPUT_GROUPS[0], D::STORAGE_IMAGE),
        ],
        "tiny_prep" => vec![
            (1, D::UNIFORM_BUFFER),
            (1, D::SAMPLER),
            (6, D::SAMPLED_IMAGE),
            (BLOCK_INPUT_GROUPS[1], D::STORAGE_IMAGE),
        ],
        "tiny_still" => vec![(2, D::SAMPLED_IMAGE), (1, D::STORAGE_IMAGE)],
        "tiny_blend" => vec![
            (1, D::UNIFORM_BUFFER),
            (1, D::SAMPLER),
            (5, D::SAMPLED_IMAGE),
            (1, D::STORAGE_IMAGE),
        ],
        _ => {
            if let Some(rest) = name.strip_prefix("tiny_e") {
                let (l, stage) = rest.split_once('_')?;
                let l: usize = l.parse().ok()?;
                return ((2..=LEVELS).contains(&l) && matches!(stage, "down" | "res")).then(|| {
                    vec![
                        (FEATURE_GROUPS, D::SAMPLED_IMAGE),
                        (FEATURE_GROUPS, D::STORAGE_IMAGE),
                    ]
                });
            }
            let rest = name.strip_prefix("tiny_b")?;
            let (k, stage) = rest.split_once('_')?;
            let k: usize = k.parse().ok()?;
            let groups = *BLOCK_GROUPS.get(k)?;
            match stage {
                "down" => vec![
                    (BLOCK_INPUT_GROUPS[k], D::SAMPLED_IMAGE),
                    (groups, D::STORAGE_IMAGE),
                ],
                "res0" | "res1" => vec![(groups, D::SAMPLED_IMAGE), (groups, D::STORAGE_IMAGE)],
                "up" if k == 0 => vec![(groups, D::SAMPLED_IMAGE), (2, D::STORAGE_IMAGE)],
                "up" => vec![(groups + 2, D::SAMPLED_IMAGE), (2, D::STORAGE_IMAGE)],
                _ => return None,
            }
        }
    })
}

/// Snap the engine flow scale `engine` (the inverse of the configured one) to
/// the nearest configured scale of 1, 0.5 or 0.25, and return it as an engine
/// value (1, 2 or 4). The network was trained on an exact box-filtered
/// pyramid, which only a power-of-two reduction of the frame keeps.
pub fn snap_flow_scale(engine: f32) -> f32 {
    let configured = 1.0 / engine;
    if configured >= 0.75 {
        1.0
    } else if configured >= 0.375 {
        2.0
    } else {
        4.0
    }
}

/// Extent of each pyramid level: level 1 is the frame reduced `2 * scale`
/// times, and level `l` halves level `l - 1`, rounding up (index 0 is the
/// frame, `LEVELS + 1` the level block 0 works down to).
fn level_extents(frame: vk::Extent2D, scale: u32) -> Vec<vk::Extent2D> {
    let halve = |e: vk::Extent2D, by: u32| vk::Extent2D {
        width: e.width.div_ceil(by),
        height: e.height.div_ceil(by),
    };
    let mut out = vec![frame, halve(frame, 2 * scale)];
    for l in 2..=LEVELS + 1 {
        out.push(halve(out[l - 1], 2));
    }
    out
}

fn image(device: &Device, extent: vk::Extent2D) -> Result<Image> {
    image_of(device, extent, FORMAT)
}

fn image_of(device: &Device, extent: vk::Extent2D, format: vk::Format) -> Result<Image> {
    Image::new(
        device,
        extent,
        format,
        vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED,
        vk::ImageAspectFlags::COLOR,
    )
}

fn images(device: &Device, extent: vk::Extent2D, count: usize) -> Result<Vec<Image>> {
    (0..count).map(|_| image(device, extent)).collect()
}

/// One dispatch: its pipeline and set, the images it reads and writes (for
/// the barriers), and its grid in threads (`z`: one per output group of a
/// convolution dispatched per group, 1 otherwise).
#[derive(Clone)]
struct Step {
    pipeline: Pipeline,
    set: DescriptorSet,
    reads: Vec<Image>,
    writes: Vec<Image>,
    threads: vk::Extent2D,
    groups: u32,
}

impl Step {
    fn record(&self, buf: &CommandBuffer) -> Result<()> {
        BarrierBuilder::new(buf)
            .add_w2r_all(&self.reads)
            .add_r2w_all(&self.writes)
            .build()?;
        self.pipeline.bind(buf)?;
        self.set.bind(buf.posts(), buf, &self.pipeline)?;
        buf.dispatch(
            self.threads.width.div_ceil(8),
            self.threads.height.div_ceil(8),
            self.groups,
        )
    }
}

/// Builds the steps against the engine's shader and resource pools.
struct Builder<'a, 'b> {
    vk: &'a EngineCtx<'b>,
    sampler: Sampler,
}

impl Builder<'_, '_> {
    fn module(&self, name: &str) -> Result<(ShaderModule, Pipeline)> {
        let table = tiny_shader_table(name).ok_or_else(|| {
            VulkanError::new(
                vk::Result::ERROR_UNKNOWN,
                format!("no descriptor table for shader '{name}'"),
            )
        })?;
        let module = self.vk.shaders.get_shader(&self.vk.device, name, &table)?;
        let pipeline = self.vk.shaders.get_pipeline(&self.vk.device, name)?;
        Ok((module, pipeline))
    }

    /// A step reading the constant buffer `cb` (a pass's timestamp, the flow
    /// scale), then `reads` (after the sampler when `sampled`), and writing
    /// `writes`, over `threads`.
    fn step(
        &self,
        name: &str,
        cb: &Buffer,
        sampled: bool,
        reads: &[&Image],
        writes: &[&Image],
        threads: vk::Extent2D,
    ) -> Result<Step> {
        self.dispatch(name, Some(cb), sampled, reads, writes, threads, 1)
    }

    /// A block's transposed convolution, reading `reads` and writing
    /// `writes` over `threads`, with one `z` per output group, each written
    /// to its own image (the motion fields and the mask).
    fn conv(
        &self,
        name: &str,
        reads: &[&Image],
        writes: &[&Image],
        threads: vk::Extent2D,
    ) -> Result<Step> {
        self.dispatch(
            name,
            None,
            false,
            reads,
            writes,
            threads,
            writes.len() as u32,
        )
    }

    /// A 3×3 convolution writing at `level`, reading `reads` (after the
    /// constant buffer `cb` and the sampler when it reads the frame). Its
    /// shader's mode is fixed by the level, so
    /// the dispatch must follow `PER_GROUP_FROM_LEVEL`: one `z` per output
    /// group from there on, one thread for all groups below it.
    fn conv3x3(
        &self,
        name: &str,
        level: usize,
        cb: Option<&Buffer>,
        reads: &[&Image],
        writes: &[&Image],
        threads: vk::Extent2D,
    ) -> Result<Step> {
        let groups = if level >= PER_GROUP_FROM_LEVEL {
            writes.len() as u32
        } else {
            1
        };
        self.dispatch(name, cb, cb.is_some(), reads, writes, threads, groups)
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch(
        &self,
        name: &str,
        pass: Option<&Buffer>,
        sampled: bool,
        reads: &[&Image],
        writes: &[&Image],
        threads: vk::Extent2D,
        groups: u32,
    ) -> Result<Step> {
        let (module, pipeline) = self.module(name)?;
        let set = DescriptorSet::new(&self.vk.device, &self.vk.descriptor_pool, &module)?;
        let mut update = set.update(&self.vk.device);
        if let Some(buffer) = pass {
            update = update.add_buffer(D::UNIFORM_BUFFER, buffer);
        }
        if sampled {
            update = update.add_sampler(D::SAMPLER, &self.sampler);
        }
        for image in reads {
            update = update.add_image(D::SAMPLED_IMAGE, image);
        }
        for image in writes {
            update = update.add_image(D::STORAGE_IMAGE, image);
        }
        update.build()?;
        Ok(Step {
            pipeline,
            set,
            reads: reads.iter().map(|&i| i.clone()).collect(),
            writes: writes.iter().map(|&i| i.clone()).collect(),
            threads,
            groups,
        })
    }
}

/// The steps of one generated frame: each block's input at that frame's
/// timestamp, per block and frame parity, then the warp and blend into its
/// output, per frame parity.
#[derive(Clone)]
struct Pass {
    prep: Vec<[Step; 2]>,
    blend: [Step; 2],
}

/// The `tiny` chain of one context.
#[derive(Clone)]
pub struct Tiny {
    /// The new frame's features, per frame parity, into that
    /// parity's feature slot (the next frame is `in_img_0` on even frames,
    /// like the LSFG chain).
    encode: [Vec<Step>; 2],
    /// How static each pixel is between the two frames, for the blend.
    still: Step,
    /// Each block's convolutions, shared by the generated frames.
    blocks: Vec<Vec<Step>>,
    passes: Vec<Pass>,
}

impl Tiny {
    /// The chain writing into `out_imgs`, one per generated frame, of the
    /// frames' extent and usable as storage images.
    pub fn with_outputs(
        vk: &EngineCtx<'_>,
        in_img_0: &Image,
        in_img_1: &Image,
        out_imgs: Vec<Image>,
    ) -> Result<Self> {
        if out_imgs.len() != vk.generation_count as usize {
            return Err(VulkanError::new(
                vk::Result::ERROR_INITIALIZATION_FAILED,
                format!(
                    "{} output images for {} generated frames",
                    out_imgs.len(),
                    vk.generation_count
                ),
            ));
        }
        let device = &vk.device;
        let sampler = vk.resources.get_sampler(
            device,
            vk::SamplerAddressMode::CLAMP_TO_EDGE,
            vk::CompareOp::NEVER,
            false,
        )?;
        let b = Builder { vk, sampler };
        // the constant buffer carries the flow scale to the shaders, so it
        // must be one they can run at
        let scale = [1u32, 2, 4]
            .into_iter()
            .find(|&k| k as f32 == vk.flow_scale)
            .ok_or_else(|| {
                VulkanError::new(
                    vk::Result::ERROR_INITIALIZATION_FAILED,
                    format!("tiny: flow scale {} is not 1, 2 or 4", vk.flow_scale),
                )
            })?;
        let extents = level_extents(in_img_0.get_extent(), scale);
        let timestamp = |i: usize| (i + 1) as f32 / (vk.generation_count + 1) as f32;
        // `tiny_e2_down` reads only the flow scale: any pass's buffer will do
        let frame_cb = vk
            .resources
            .get_buffer(device, timestamp(0), false, false)?;

        // the encoder: per level a stride-2 convolution into `down` (level 2
        // from the new frame) and a residual one into the slot's features
        let down: Vec<Vec<Image>> = (2..=LEVELS)
            .map(|l| images(device, extents[l], FEATURE_GROUPS))
            .collect::<Result<_>>()?;
        let slot = || -> Result<Vec<Vec<Image>>> {
            (2..=LEVELS)
                .map(|l| images(device, extents[l], FEATURE_GROUPS))
                .collect()
        };
        let features = [slot()?, slot()?];
        let feature = |slot: usize, level: usize| -> Vec<&Image> {
            features[slot][level - 2].iter().collect()
        };
        let encode_for = |slot: usize| -> Result<Vec<Step>> {
            let frame = input_for_frame(slot as u64, in_img_0, in_img_1);
            let mut steps = Vec::new();
            for l in 2..=LEVELS {
                let from = if l == 2 {
                    vec![frame]
                } else {
                    feature(slot, l - 1)
                };
                let tmp: Vec<&Image> = down[l - 2].iter().collect();
                steps.push(b.conv3x3(
                    &format!("tiny_e{l}_down"),
                    l,
                    (l == 2).then_some(&frame_cb),
                    &from,
                    &tmp,
                    extents[l],
                )?);
                steps.push(b.conv3x3(
                    &format!("tiny_e{l}_res"),
                    l,
                    None,
                    &tmp,
                    &feature(slot, l),
                    extents[l],
                )?);
            }
            Ok(steps)
        };
        let encode = [encode_for(0)?, encode_for(1)?];
        let still = image_of(device, extents[0], STILL_FORMAT)?;
        let still_step = b.dispatch(
            "tiny_still",
            None,
            false,
            &[in_img_0, in_img_1],
            &[&still],
            extents[0],
            1,
        )?;

        // the four blocks' images and convolutions; `estimate` is the
        // (flow, mask) of the block before
        let mut inputs = Vec::new();
        let mut blocks = Vec::new();
        let mut estimate: Option<(Image, Image)> = None;
        let mut estimates = Vec::new();
        for (k, &level) in BLOCK_LEVEL.iter().enumerate() {
            let (at, below, groups) = (extents[level], extents[level + 1], BLOCK_GROUPS[k]);
            let x = images(device, at, BLOCK_INPUT_GROUPS[k])?;
            let x_refs: Vec<&Image> = x.iter().collect();
            let h = images(device, below, groups)?;
            let h2 = images(device, below, groups)?;
            let h_refs: Vec<&Image> = h.iter().collect();
            let h2_refs: Vec<&Image> = h2.iter().collect();
            let (flow, mask) = (image(device, at)?, image(device, at)?);
            debug_assert_eq!(x.len(), CORR_AT[k] + 2);
            let mut up_reads = h_refs.clone();
            if k > 0 {
                up_reads.extend([&x[FLOW_AT], &x[FLOW_AT + 1]]);
            }
            blocks.push(vec![
                b.conv3x3(
                    &format!("tiny_b{k}_down"),
                    level + 1,
                    None,
                    &x_refs,
                    &h_refs,
                    below,
                )?,
                b.conv3x3(
                    &format!("tiny_b{k}_res0"),
                    level + 1,
                    None,
                    &h_refs,
                    &h2_refs,
                    below,
                )?,
                b.conv3x3(
                    &format!("tiny_b{k}_res1"),
                    level + 1,
                    None,
                    &h2_refs,
                    &h_refs,
                    below,
                )?,
                b.conv(&format!("tiny_b{k}_up"), &up_reads, &[&flow, &mask], below)?,
            ]);
            estimates.push(estimate.replace((flow, mask)));
            inputs.push(x);
        }
        let (flow, mask) = estimate.expect("four blocks ran");

        // per generated frame: the blocks' inputs at its timestamp, then the
        // warp and blend into its output
        let mut passes = Vec::with_capacity(out_imgs.len());
        for (i, out) in out_imgs.iter().enumerate() {
            let cb = vk
                .resources
                .get_buffer(device, timestamp(i), false, false)?;
            let mut prep = Vec::with_capacity(BLOCK_LEVEL.len());
            for (k, &level) in BLOCK_LEVEL.iter().enumerate() {
                let x_refs: Vec<&Image> = inputs[k].iter().collect();
                let prep_for = |fc: usize| {
                    let mut reads = feature((fc + 1) % 2, level);
                    reads.extend(feature(fc % 2, level));
                    match &estimates[k] {
                        None => b.step("tiny_prep0", &cb, false, &reads, &x_refs, extents[level]),
                        Some((f, m)) => {
                            reads.extend([f, m]);
                            b.step("tiny_prep", &cb, true, &reads, &x_refs, extents[level])
                        }
                    }
                };
                prep.push([prep_for(0)?, prep_for(1)?]);
            }
            let blend_for = |fc: u64| {
                let next = input_for_frame(fc, in_img_0, in_img_1);
                let prev = input_for_frame(fc + 1, in_img_0, in_img_1);
                b.step(
                    "tiny_blend",
                    &cb,
                    true,
                    &[prev, next, &flow, &mask, &still],
                    &[out],
                    extents[0],
                )
            };
            passes.push(Pass {
                prep,
                blend: [blend_for(0)?, blend_for(1)?],
            });
        }

        Ok(Self {
            encode,
            still: still_step,
            blocks,
            passes,
        })
    }

    /// The new frame's features, once per real frame (both frames' on frame
    /// 0, when the previous frame has none yet), and how static each pixel
    /// is between it and the previous frame.
    pub fn dispatch_frame(&self, buf: &CommandBuffer, frame_count: u64) -> Result<()> {
        let parity = (frame_count % 2) as usize;
        if frame_count == 0 {
            for step in &self.encode[1] {
                step.record(buf)?;
            }
        }
        for step in &self.encode[parity] {
            step.record(buf)?;
        }
        self.still.record(buf)
    }

    /// The four blocks at generated frame `pass_idx`'s timestamp, then the
    /// warp and blend into its output.
    pub fn dispatch_pass(
        &self,
        buf: &CommandBuffer,
        frame_count: u64,
        pass_idx: u64,
    ) -> Result<()> {
        let Some(pass) = self.passes.get(pass_idx as usize) else {
            return Err(VulkanError::new(
                vk::Result::ERROR_UNKNOWN,
                format!("tiny pass index {pass_idx} out of range"),
            ));
        };
        let parity = (frame_count % 2) as usize;
        for (prep, convs) in pass.prep.iter().zip(&self.blocks) {
            prep[parity].record(buf)?;
            for step in convs {
                step.record(buf)?;
            }
        }
        pass.blend[parity].record(buf)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn levels_round_up() {
        let frame = vk::Extent2D {
            width: 1920,
            height: 1080,
        };
        let e = level_extents(frame, 1);
        let h: Vec<u32> = e.iter().map(|e| e.height).collect();
        assert_eq!(h, [1080, 540, 270, 135, 68, 34, 17]);
        assert_eq!(e[6].width, 30);
        let h: Vec<u32> = level_extents(frame, 2).iter().map(|e| e.height).collect();
        assert_eq!(h, [1080, 270, 135, 68, 34, 17, 9]);
        let h: Vec<u32> = level_extents(frame, 4).iter().map(|e| e.height).collect();
        assert_eq!(h, [1080, 135, 68, 34, 17, 9, 5]);
    }

    #[test]
    fn flow_scale_snaps_to_powers_of_two() {
        let snap = |configured: f32| snap_flow_scale(1.0 / configured);
        assert_eq!(snap(1.0), 1.0);
        assert_eq!(snap(0.8), 1.0);
        assert_eq!(snap(0.7), 2.0);
        assert_eq!(snap(0.5), 2.0);
        assert_eq!(snap(0.4), 2.0);
        assert_eq!(snap(0.3), 4.0);
        assert_eq!(snap(0.25), 4.0);
    }

    #[test]
    fn every_shader_has_a_table() {
        for (entry, _) in crate::fgi::shaders_blob::TINY {
            let name = entry.to_string_lossy();
            assert!(tiny_shader_table(&name).is_some(), "{name}");
        }
        assert!(tiny_shader_table("tiny_b4_down").is_none());
        assert!(tiny_shader_table("tiny_e6_down").is_none());
        assert!(tiny_shader_table("tiny_e2_up").is_none());
        assert!(tiny_shader_table("tiny_b0_side").is_none());
    }
}
