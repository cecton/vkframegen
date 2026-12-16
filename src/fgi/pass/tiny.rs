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
//! (`dispatch_pass`, one command buffer per pass), so it supports every
//! multiplier.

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

/// Pyramid levels of the frames: 1 (half) to 5. Level 1 is the frame's
/// colour, which `tiny_e2_down` samples from the frame (no image holds it),
/// levels 2 to 5 its features (`FEATURE_GROUPS` groups of four channels).
const LEVELS: usize = 5;
const FEATURE_GROUPS: usize = 2;
/// Each block's input level, coarse to fine, its input width and its width
/// in groups of four channels. Fixed by the shaders. An input is both
/// frames' features, block 0's `t` or the other blocks' motion, mask and `t`,
/// then three groups of correlation.
const BLOCK_LEVEL: [usize; 4] = [5, 4, 3, 2];
const BLOCK_INPUT_GROUPS: [usize; 4] = [8, 9, 9, 9];
/// Where the correlation groups start in a block's input, and the groups of
/// its motion and mask-and-`t` images.
const CORR_AT: [usize; 4] = [5, 6, 6, 6];
const FLOW_AT: usize = 4;
const BLOCK_GROUPS: [usize; 4] = [6, 6, 4, 4];
/// The finest level whose 3×3 convolutions are dispatched one thread per
/// output group (`z`); finer ones compute every group in one thread. Fixed by
/// the shaders' `per_group` and `all` modes.
const PER_GROUP_FROM_LEVEL: usize = 5;

/// Format of every intermediate image (pyramid, features, estimates).
const FORMAT: vk::Format = vk::Format::R16G16B16A16_SFLOAT;

/// Descriptor-type table of each `tiny` shader, in binding order.
pub(crate) fn tiny_shader_table(name: &str) -> Option<Vec<(usize, vk::DescriptorType)>> {
    Some(match name {
        "tiny_e2_down" => vec![
            (1, D::SAMPLER),
            (1, D::SAMPLED_IMAGE),
            (FEATURE_GROUPS, D::STORAGE_IMAGE),
        ],
        "tiny_prep0" => vec![
            (1, D::UNIFORM_BUFFER),
            (4, D::SAMPLED_IMAGE),
            (5, D::STORAGE_IMAGE),
        ],
        "tiny_prep" => vec![
            (1, D::UNIFORM_BUFFER),
            (1, D::SAMPLER),
            (6, D::SAMPLED_IMAGE),
            (6, D::STORAGE_IMAGE),
        ],
        "tiny_corr" => vec![(4, D::SAMPLED_IMAGE), (3, D::STORAGE_IMAGE)],
        "tiny_blend" => vec![
            (1, D::SAMPLER),
            (4, D::SAMPLED_IMAGE),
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

/// Extent of each pyramid level: level `l` halves level `l - 1`, rounding
/// up (index 0 is the frame, `LEVELS + 1` the level block 0 works down to).
fn level_extents(frame: vk::Extent2D) -> Vec<vk::Extent2D> {
    let mut out = vec![frame];
    for l in 1..=LEVELS + 1 {
        let prev = out[l - 1];
        out.push(vk::Extent2D {
            width: prev.width.div_ceil(2),
            height: prev.height.div_ceil(2),
        });
    }
    out
}

fn image(device: &Device, extent: vk::Extent2D) -> Result<Image> {
    Image::new(
        device,
        extent,
        FORMAT,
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

    /// A step reading `reads` (after the sampler when `sampled`) and writing
    /// `writes`, over `threads`.
    fn step(
        &self,
        name: &str,
        sampled: bool,
        reads: &[&Image],
        writes: &[&Image],
        threads: vk::Extent2D,
    ) -> Result<Step> {
        self.dispatch(name, None, sampled, reads, writes, threads, 1)
    }

    /// A block's input step: like `step`, with the pass's constant buffer
    /// (its timestamp) bound first.
    fn prep(
        &self,
        name: &str,
        pass: &Buffer,
        sampled: bool,
        reads: &[&Image],
        writes: &[&Image],
        threads: vk::Extent2D,
    ) -> Result<Step> {
        self.dispatch(name, Some(pass), sampled, reads, writes, threads, 1)
    }

    /// A block's transposed convolution: like `step`, with one `z` per output
    /// group, each written to its own image (the motion fields and the
    /// mask).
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
    /// sampler when `sampled`). Its shader's mode is fixed by the level, so
    /// the dispatch must follow `PER_GROUP_FROM_LEVEL`: one `z` per output
    /// group from there on, one thread for all groups below it.
    fn conv3x3(
        &self,
        name: &str,
        level: usize,
        sampled: bool,
        reads: &[&Image],
        writes: &[&Image],
        threads: vk::Extent2D,
    ) -> Result<Step> {
        let groups = if level >= PER_GROUP_FROM_LEVEL {
            writes.len() as u32
        } else {
            1
        };
        self.dispatch(name, None, sampled, reads, writes, threads, groups)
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
        let extents = level_extents(in_img_0.get_extent());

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
                    l == 2,
                    &from,
                    &tmp,
                    extents[l],
                )?);
                steps.push(b.conv3x3(
                    &format!("tiny_e{l}_res"),
                    l,
                    false,
                    &tmp,
                    &feature(slot, l),
                    extents[l],
                )?);
            }
            Ok(steps)
        };
        let encode = [encode_for(0)?, encode_for(1)?];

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
            debug_assert_eq!(x.len(), CORR_AT[k] + 3);
            let mut up_reads = h_refs.clone();
            if k > 0 {
                up_reads.extend([&x[FLOW_AT], &x[FLOW_AT + 1]]);
            }
            let corr_in: Vec<&Image> = x[..4].iter().collect();
            let corr_out: Vec<&Image> = x[CORR_AT[k]..].iter().collect();
            blocks.push(vec![
                b.step("tiny_corr", false, &corr_in, &corr_out, at)?,
                b.conv3x3(
                    &format!("tiny_b{k}_down"),
                    level + 1,
                    false,
                    &x_refs,
                    &h_refs,
                    below,
                )?,
                b.conv3x3(
                    &format!("tiny_b{k}_res0"),
                    level + 1,
                    false,
                    &h_refs,
                    &h2_refs,
                    below,
                )?,
                b.conv3x3(
                    &format!("tiny_b{k}_res1"),
                    level + 1,
                    false,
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
            let timestamp = (i + 1) as f32 / (vk.generation_count + 1) as f32;
            let cb = vk.resources.get_buffer(device, timestamp, false, false)?;
            let mut prep = Vec::with_capacity(BLOCK_LEVEL.len());
            for (k, &level) in BLOCK_LEVEL.iter().enumerate() {
                let x_refs: Vec<&Image> = inputs[k][..CORR_AT[k]].iter().collect();
                let prep_for = |fc: usize| {
                    let mut reads = feature((fc + 1) % 2, level);
                    reads.extend(feature(fc % 2, level));
                    match &estimates[k] {
                        None => b.prep("tiny_prep0", &cb, false, &reads, &x_refs, extents[level]),
                        Some((f, m)) => {
                            reads.extend([f, m]);
                            b.prep("tiny_prep", &cb, true, &reads, &x_refs, extents[level])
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
                    true,
                    &[prev, next, &flow, &mask],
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
            blocks,
            passes,
        })
    }

    /// The new frame's features, once per real frame (both frames' on frame
    /// 0, when the previous frame has none yet).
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
        Ok(())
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
        let e = level_extents(vk::Extent2D {
            width: 1920,
            height: 1080,
        });
        let h: Vec<u32> = e.iter().map(|e| e.height).collect();
        assert_eq!(h, [1080, 540, 270, 135, 68, 34, 17]);
        assert_eq!(e[6].width, 30);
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
