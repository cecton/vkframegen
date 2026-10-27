//! The `tiny` network (shaders/fgi/src/tiny.rs) as an engine chain: the
//! project's own frame-generation model, an alternative to the LSFG chain
//! (mipmaps → alpha → beta → gamma/delta → generate) selected by
//! `Model::Tiny`.
//!
//! Per real frame it builds the pyramids of both frames and runs the four
//! refinement blocks (`dispatch_frame`, the context's first command buffer);
//! per generated frame it warps and blends into that frame's output
//! (`dispatch_pass`, one command buffer per pass). The network was trained
//! for the middle frame only, so it supports one generated frame per real
//! frame (x2).

use std::os::fd::OwnedFd;

use ash::vk;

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

/// Pyramid levels of the frames: 1 (half) to 5.
const LEVELS: usize = 5;
/// Each block's input level, coarse to fine, and its width in groups of
/// four channels. Fixed by the shaders.
const BLOCK_LEVEL: [usize; 4] = [5, 4, 3, 2];
const BLOCK_GROUPS: [usize; 4] = [6, 6, 4, 4];

/// Format of every intermediate image (pyramid, features, estimates).
const FORMAT: vk::Format = vk::Format::R16G16B16A16_SFLOAT;

/// Descriptor-type table of each `tiny` shader, in binding order.
pub(crate) fn tiny_shader_table(name: &str) -> Option<Vec<(usize, vk::DescriptorType)>> {
    let input_groups = |k: usize| if k == 0 { 2 } else { 3 };
    Some(match name {
        "tiny_pool" => vec![
            (1, D::SAMPLER),
            (2, D::SAMPLED_IMAGE),
            (2, D::STORAGE_IMAGE),
        ],
        "tiny_prep0" => vec![(2, D::SAMPLED_IMAGE), (2, D::STORAGE_IMAGE)],
        "tiny_prep" => vec![
            (1, D::SAMPLER),
            (4, D::SAMPLED_IMAGE),
            (3, D::STORAGE_IMAGE),
        ],
        "tiny_blend" => vec![
            (1, D::SAMPLER),
            (4, D::SAMPLED_IMAGE),
            (1, D::STORAGE_IMAGE),
        ],
        _ => {
            let rest = name.strip_prefix("tiny_b")?;
            let (k, stage) = rest.split_once('_')?;
            let k: usize = k.parse().ok()?;
            let groups = *BLOCK_GROUPS.get(k)?;
            match stage {
                "down" => vec![
                    (input_groups(k), D::SAMPLED_IMAGE),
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
/// convolution, 1 otherwise).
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
        self.dispatch(name, sampled, reads, writes, threads, 1)
    }

    /// A convolution of a block: like `step`, with one `z` per output group,
    /// each written to its own image (the transposed convolution's two
    /// groups are the motion fields and the mask).
    fn conv(
        &self,
        name: &str,
        reads: &[&Image],
        writes: &[&Image],
        threads: vk::Extent2D,
    ) -> Result<Step> {
        self.dispatch(name, false, reads, writes, threads, writes.len() as u32)
    }

    fn dispatch(
        &self,
        name: &str,
        sampled: bool,
        reads: &[&Image],
        writes: &[&Image],
        threads: vk::Extent2D,
        groups: u32,
    ) -> Result<Step> {
        let (module, pipeline) = self.module(name)?;
        let set = DescriptorSet::new(&self.vk.device, &self.vk.descriptor_pool, &module)?;
        let mut update = set.update(&self.vk.device);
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

/// The `tiny` chain of one context.
#[derive(Clone)]
pub struct Tiny {
    /// Pyramid level 1 of both frames, per frame parity (the next frame is
    /// `in_img_0` on even frames, like the LSFG chain).
    first_pool: [Step; 2],
    /// Pyramid levels 2 to 5, then the four blocks.
    network: Vec<Step>,
    /// The final warp and blend, per generated frame and frame parity.
    blend: Vec<[Step; 2]>,
}

impl Tiny {
    /// The chain writing into the generated frames imported from `fds` (no
    /// fds: plain allocations, for headless engine use).
    pub fn new(
        vk: &EngineCtx<'_>,
        in_img_0: &Image,
        in_img_1: &Image,
        fds: Vec<OwnedFd>,
        format: vk::Format,
    ) -> Result<Self> {
        let extent = in_img_0.get_extent();
        let headless = fds.is_empty();
        let mut fds = fds.into_iter();
        let mut out_imgs = Vec::with_capacity(vk.generation_count as usize);
        for i in 0..vk.generation_count {
            let fd = if headless {
                None
            } else {
                Some(fds.next().ok_or_else(|| {
                    VulkanError::new(
                        vk::Result::ERROR_INITIALIZATION_FAILED,
                        format!("fd missing for generation index {i}"),
                    )
                })?)
            };
            out_imgs.push(Image::from_fd(
                &vk.device,
                extent,
                format,
                vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED,
                vk::ImageAspectFlags::COLOR,
                fd,
            )?);
        }
        Self::with_outputs(vk, in_img_0, in_img_1, out_imgs)
    }

    /// The chain writing into `out_imgs`, one per generated frame, of the
    /// frames' extent and usable as storage images.
    pub fn with_outputs(
        vk: &EngineCtx<'_>,
        in_img_0: &Image,
        in_img_1: &Image,
        out_imgs: Vec<Image>,
    ) -> Result<Self> {
        if vk.generation_count != 1 || out_imgs.len() != 1 {
            return Err(VulkanError::new(
                vk::Result::ERROR_INITIALIZATION_FAILED,
                format!(
                    "the tiny model generates the middle frame only, not {} frames",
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

        // pyramids of the previous (a) and next (b) frame, levels 1..=5
        let pa: Vec<Image> = (1..=LEVELS)
            .map(|l| image(device, extents[l]))
            .collect::<Result<_>>()?;
        let pb: Vec<Image> = (1..=LEVELS)
            .map(|l| image(device, extents[l]))
            .collect::<Result<_>>()?;
        let pool_for = |fc: u64| {
            let next = input_for_frame(fc, in_img_0, in_img_1);
            let prev = input_for_frame(fc + 1, in_img_0, in_img_1);
            b.step(
                "tiny_pool",
                true,
                &[prev, next],
                &[&pa[0], &pb[0]],
                extents[1],
            )
        };
        let first_pool = [pool_for(0)?, pool_for(1)?];
        let mut network = Vec::new();
        for l in 2..=LEVELS {
            network.push(b.step(
                "tiny_pool",
                true,
                &[&pa[l - 2], &pb[l - 2]],
                &[&pa[l - 1], &pb[l - 1]],
                extents[l],
            )?);
        }

        // the four blocks; `estimate` is the (flow, mask) of the block before
        let mut estimate: Option<(Image, Image)> = None;
        for (k, (&level, &groups)) in BLOCK_LEVEL.iter().zip(&BLOCK_GROUPS).enumerate() {
            let at = extents[level];
            let below = extents[level + 1];
            let (a, bb) = (&pa[level - 1], &pb[level - 1]);
            let x = images(device, at, if k == 0 { 2 } else { 3 })?;
            let x_refs: Vec<&Image> = x.iter().collect();
            match &estimate {
                None => network.push(b.step("tiny_prep0", false, &[a, bb], &x_refs, at)?),
                Some((flow, mask)) => {
                    network.push(b.step("tiny_prep", true, &[a, bb, flow, mask], &x_refs, at)?)
                }
            }
            let h = images(device, below, groups)?;
            let h2 = images(device, below, groups)?;
            let h_refs: Vec<&Image> = h.iter().collect();
            let h2_refs: Vec<&Image> = h2.iter().collect();
            network.push(b.conv(&format!("tiny_b{k}_down"), &x_refs, &h_refs, below)?);
            network.push(b.conv(&format!("tiny_b{k}_res0"), &h_refs, &h2_refs, below)?);
            network.push(b.conv(&format!("tiny_b{k}_res1"), &h2_refs, &h_refs, below)?);
            let (flow, mask) = (image(device, at)?, image(device, at)?);
            let mut up_reads = h_refs.clone();
            if k > 0 {
                up_reads.extend([&x[1], &x[2]]);
            }
            network.push(b.conv(&format!("tiny_b{k}_up"), &up_reads, &[&flow, &mask], below)?);
            estimate = Some((flow, mask));
        }
        let (flow, mask) = estimate.expect("four blocks ran");

        let mut blend = Vec::with_capacity(out_imgs.len());
        for out in &out_imgs {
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
            blend.push([blend_for(0)?, blend_for(1)?]);
        }

        Ok(Self {
            first_pool,
            network,
            blend,
        })
    }

    /// The pyramids and the four blocks, once per real frame.
    pub fn dispatch_frame(&self, buf: &CommandBuffer, frame_count: u64) -> Result<()> {
        self.first_pool[(frame_count % 2) as usize].record(buf)?;
        for step in &self.network {
            step.record(buf)?;
        }
        Ok(())
    }

    /// The warp and blend into generated frame `pass_idx`.
    pub fn dispatch_pass(
        &self,
        buf: &CommandBuffer,
        frame_count: u64,
        pass_idx: u64,
    ) -> Result<()> {
        let Some(steps) = self.blend.get(pass_idx as usize) else {
            return Err(VulkanError::new(
                vk::Result::ERROR_UNKNOWN,
                format!("tiny pass index {pass_idx} out of range"),
            ));
        };
        steps[(frame_count % 2) as usize].record(buf)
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
        assert!(tiny_shader_table("tiny_b0_side").is_none());
    }
}
