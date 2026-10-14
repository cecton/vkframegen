use std::ffi::c_void;
use std::os::fd::RawFd;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use ash::vk::{self, Handle as _};

use crate::devctx::{MULTIPLIER, X2_OUTS, device_uuid_for, engine_flow_scale};
use crate::fgi as engine;
use crate::fgi::FgiResult as Result;
use crate::fgi::VulkanError;
use crate::hooks::{DevCtx, env_disabled, rate_limit};
use crate::layer;
use crate::mini;
use crate::{log_debug, log_error, log_info, log_trace, log_warn};

pub const SLOT_COUNT: usize = 8;

/// Swapchain format choice, mirroring the reference context.cpp
/// (`R8G8B8A8_UNORM` with HDR, `R16G16B16A16_SFLOAT` otherwise).
pub fn format_for(hdr: bool) -> vk::Format {
    if hdr {
        vk::Format::R8G8B8A8_UNORM
    } else {
        vk::Format::R16G16B16A16_SFLOAT
    }
}

/// 8-slot pass table index (reference `passInfos.at(frameIdx % 8)`).
pub fn slot_of(frame_idx: u64) -> usize {
    (frame_idx % SLOT_COUNT as u64) as usize
}

/// Feed slot selector: write to `frame_0` when `fc % 2 == 0`.
pub fn feed_slot(frame_idx: u64) -> usize {
    (frame_idx % 2) as usize
}

/// Precopy wait list: game render semaphores plus the previous slot's
/// preCopySemaphores[1] (frame serialization) when `frame_idx > 0`.
pub fn pre_copy_waits(
    game_render_semaphores: &[vk::Semaphore],
    frame_idx: u64,
    prev_slot_pre_copy: Option<vk::Semaphore>,
) -> Vec<vk::Semaphore> {
    let mut waits = game_render_semaphores.to_vec();
    if frame_idx > 0 {
        waits.extend(prev_slot_pre_copy);
    }
    waits
}

/// Vulkan result accepted for swapchain acquire/present operations.
pub fn swap_ok(res: vk::Result) -> Result<()> {
    if res == vk::Result::SUCCESS || res == vk::Result::SUBOPTIMAL_KHR {
        Ok(())
    } else {
        Err(VulkanError::new(res, "swapchain operation failed"))
    }
}

/// Unwrap a slot semaphore handle loudly: a missing slot would silently
/// submit/present a NULL semaphore (host-visible UB), so it is a hard error.
pub fn unwrap_sema(
    slot: &Option<mini::Semaphore>,
    what: &'static str,
) -> Result<vk::Semaphore> {
    slot.as_ref()
        .map(|s| s.handle())
        .ok_or_else(|| {
            let e = VulkanError::new(
                vk::Result::ERROR_INITIALIZATION_FAILED,
                format!("swapctx: {what} semaphore handle missing"),
            );
            if rate_limit("swapctx.missing_sema", 5) {
                log_error!("{e}");
            }
            e
        })
}

type OptSem = Option<mini::Semaphore>;
type OptBuf = Option<mini::CommandBuffer>;

/// Block until all queued device work completes (`vkDeviceWaitIdle` through
/// the owning device's captured chain table). Teardown paths must call this
/// before dropping SwapState resources: the Arc drop frees the mini command
/// buffers/semaphores/pool, and freeing an in-flight command buffer is the
/// real-device teardown crash this guards against.
/// A missing fn pointer makes the wait impossible; log rate-limited and
/// continue (never crash the host on a teardown safety net).
pub fn wait_device_idle(dev: &DevCtx) -> Result<()> {
    let Some(wait_idle) = dev.next.device_wait_idle else {
        if rate_limit("swapctx.no_wait_idle_fn", 5) {
            log_warn!(
                "swapctx: no chain vkDeviceWaitIdle for device {:#x}; skipping idle wait",
                dev.device.as_raw()
            );
        }
        return Ok(());
    };
    log_debug!(
        "swapctx: vkDeviceWaitIdle device {:#x} (teardown safety)",
        dev.device.as_raw()
    );
    let res = unsafe { wait_idle(dev.device) };
    if res != vk::Result::SUCCESS {
        return Err(VulkanError::new(res, "swapctx: vkDeviceWaitIdle failed"));
    }
    Ok(())
}

pub struct PassInfo {
    pub pre_copy_buf: OptBuf,
    pub pre_copy_semaphores: [OptSem; 2],
    pub render_semaphores: Vec<OptSem>,
    pub acquire_semaphores: Vec<OptSem>,
    pub post_copy_bufs: Vec<OptBuf>,
    pub post_copy_semaphores: Vec<OptSem>,
    pub prev_post_copy_semaphores: Vec<OptSem>,
}

impl PassInfo {
    /// Per-slot vectors sized to `multiplier - 1` (x2: `X2_OUTS`), contents
    /// created fresh each frame inside `present` exactly like the reference.
    pub fn new_with_outs(outs: usize) -> PassInfo {
        let vec_outs = |outs: usize| -> Vec<OptSem> { (0..outs).map(|_| None).collect() };
        PassInfo {
            pre_copy_buf: None,
            pre_copy_semaphores: [const { None }, const { None }],
            render_semaphores: vec_outs(outs),
            acquire_semaphores: vec_outs(outs),
            post_copy_semaphores: vec_outs(outs),
            prev_post_copy_semaphores: vec_outs(outs),
            post_copy_bufs: (0..outs).map(|_| None).collect(),
        }
    }
}

struct EnvGuard;

impl Drop for EnvGuard {
    fn drop(&mut self) {
        unsafe { std::env::remove_var("VKFRAMEGEN_DISABLE") };
    }
}

pub struct SwapState {
    dev: DevCtx,
    swapchain: vk::SwapchainKHR,
    swapchain_images: Vec<vk::Image>,
    extent: vk::Extent2D,
    frame_0: mini::Image,
    frame_1: mini::Image,
    out_n: Vec<mini::Image>,
    ctx_id: i32,
    frame_idx: AtomicU64,
    pass_infos: [PassInfo; SLOT_COUNT],
    // declared AFTER pass_infos on purpose: Rust drops fields in declaration
    // order, and the PassInfo command buffers must be freed while the pool is
    // still alive (C++ reference gets this for free from reverse-declaration
    // destruction); freeing from a destroyed pool is the RADV teardown crash.
    cmd_pool: mini::CommandPool,
}

impl SwapState {
    /// Create the swapchain context (one per swapchain): export images for
    /// the engine feed, initialize the x2 engine for this device's uuid, and
    /// build the 8-slot pass table.
    ///
    /// # Safety
    /// `device`/`swapchain`/`images` must be live handles; single-threaded.
    pub unsafe fn new(
        dev: DevCtx,
        swapchain: vk::SwapchainKHR,
        extent: vk::Extent2D,
        images: Vec<vk::Image>,
    ) -> Result<Arc<Mutex<SwapState>>> {
        if env_disabled() {
            return Err(VulkanError::new(
                vk::Result::ERROR_INITIALIZATION_FAILED,
                "swapctx: re-entrancy guard active",
            ));
        }
        let cfg = layer::read();
        log_info!(
            "swapctx: new swapchain {:#x} extent={{w:{} h:{}}} images={} hdr={} flow_scale={}",
            swapchain.as_raw(),
            extent.width,
            extent.height,
            images.len(),
            cfg.hdr,
            cfg.flow_scale
        );
        let format = format_for(cfg.hdr);
        let next = dev.next;
        let device = dev.device;
        let physical_device = dev.physical_device;

        let fail = |e: VulkanError| {
            log_error!("swapctx: creation failed: {e}");
            e
        };

        // prepare textures for the framegen engine (export fds cross into the engine)
        let mut fds: [RawFd; 2] = [-1, -1];
        let frame_0 = unsafe {
            mini::Image::export_new(
                next,
                device,
                &dev.pd_mem_props,
                extent,
                format,
                vk::ImageUsageFlags::TRANSFER_DST,
                vk::ImageAspectFlags::COLOR,
                &mut fds[0],
            )
        }
        .map_err(fail)?;
        let frame_1 = unsafe {
            mini::Image::export_new(
                next,
                device,
                &dev.pd_mem_props,
                extent,
                format,
                vk::ImageUsageFlags::TRANSFER_DST,
                vk::ImageAspectFlags::COLOR,
                &mut fds[1],
            )
        }
        .map_err(fail)?;

        let mut out_fds: Vec<RawFd> = vec![-1; X2_OUTS];
        let mut out_n = Vec::with_capacity(X2_OUTS);
        for fd in out_fds.iter_mut() {
            out_n.push(
                unsafe {
                    mini::Image::export_new(
                        next,
                        device,
                        &dev.pd_mem_props,
                        extent,
                        format,
                        vk::ImageUsageFlags::TRANSFER_SRC,
                        vk::ImageAspectFlags::COLOR,
                        fd,
                    )
                }
                .map_err(fail)?,
            );
        }

        // initialize the engine under the re-entrancy guard
        let uuid = device_uuid_for(physical_device).map_err(fail)?;
        let _guard = EnvGuard;
        unsafe { std::env::set_var("VKFRAMEGEN_DISABLE", "1") };

        let generation_count = MULTIPLIER - 1;
        // Engine initialization failure is terminal for the process
        // (AGENTS contract): flip force_2x once, then passthrough everything.
        unsafe {
            engine::initialize(
                uuid,
                cfg.hdr,
                engine_flow_scale(cfg.flow_scale),
                u64::from(generation_count),
            )
        }
        .map_err(|e| {
            crate::config::disable_force_2x("engine initialize failed");
            fail(e)
        })?;
        let ctx_id = engine::create_context(fds[0], fds[1], &out_fds, extent, format)
            .map_err(|e| {
                crate::config::disable_force_2x("engine context creation failed");
                fail(e)
            })?;
        drop(_guard);

        // prepare render passes
        let cmd_pool =
            unsafe { mini::CommandPool::new(next, device, dev.graphics_family) }.map_err(fail)?;
        let pass_infos = std::array::from_fn(|_| PassInfo::new_with_outs(X2_OUTS));

        log_info!("swapctx: created engine context id {ctx_id}");
        Ok(Arc::new(Mutex::new(SwapState {
            dev,
            swapchain,
            swapchain_images: images,
            extent,
            frame_0,
            frame_1,
            out_n,
            ctx_id,
            frame_idx: AtomicU64::new(0),
            pass_infos,
            cmd_pool,
        })))
    }

    #[inline]
    pub fn ctx_id(&self) -> i32 {
        self.ctx_id
    }

    #[inline]
    pub fn dev_ctx(&self) -> DevCtx {
        self.dev
    }

    #[inline]
    pub fn frame_idx(&self) -> u64 {
        self.frame_idx.load(Ordering::Relaxed)
    }

    /// The present protocol, ported from reference `LsContext::present`
    /// (6-step dance, x2-limited to one intermediary frame).
    ///
    /// # Safety
    /// `queue` must be the graphics queue of the owning device; `p_next` must
    /// remain valid for the duration of the call.
    pub unsafe fn present(
        &mut self,
        p_next: *const c_void,
        queue: vk::Queue,
        game_render_semaphores: &[vk::Semaphore],
        present_idx: u32,
    ) -> Result<vk::Result> {
        let next = self.dev.next;
        let device = self.dev.device;
        let graphics_queue = self.dev.graphics_queue;
        let swapchain = self.swapchain;
        let extent = self.extent;
        log_trace!(
            "swapctx: present frame_idx={} present_idx={} game semas={}",
            self.frame_idx(),
            present_idx,
            game_render_semaphores.len()
        );
        let frame_idx = self.frame_idx();
        let si = slot_of(frame_idx);
        let prev_si = if frame_idx > 0 {
            Some(slot_of(frame_idx - 1))
        } else {
            None
        };
        if present_idx as usize >= self.swapchain_images.len() {
            log_error!(
                "swapctx: presentIdx {present_idx} out of range ({})",
                self.swapchain_images.len()
            );
            return Err(VulkanError::new(vk::Result::ERROR_UNKNOWN, "present index out of range"));
        }
        let dst = if feed_slot(frame_idx) == 0 {
            self.frame_0.handle()
        } else {
            self.frame_1.handle()
        };
        let out_handles: Vec<vk::Image> =
            self.out_n.iter().map(|img| img.handle()).collect();
        let images_len = self.swapchain_images.len() as u32;

        // 1. copy swapchain image to frame_0/frame_1
        let mut pre_copy_semaphore_fd: RawFd = -1;
        self.pass_infos[si].pre_copy_semaphores[0] = Some(
            unsafe { mini::Semaphore::export(next, device, &mut pre_copy_semaphore_fd) }?,
        );
        self.pass_infos[si].pre_copy_semaphores[1] =
            Some(unsafe { mini::Semaphore::plain(next, device) }?);
        let pre_copy_buf = unsafe { mini::CommandBuffer::new(next, device, &self.cmd_pool) }?;
        pre_copy_buf.begin()?;

        let src = self.swapchain_images[present_idx as usize];
        unsafe {
            mini::copy_image(
                next,
                pre_copy_buf.handle(),
                src,
                dst,
                extent.width,
                extent.height,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                true,
                false,
            )
        }?;
        pre_copy_buf.end()?;

        let prev_pre_copy_semaphore = prev_si.and_then(|idx| {
            self.pass_infos[idx].pre_copy_semaphores[1].as_ref().map(|s| s.handle())
        });
        let waits = pre_copy_waits(game_render_semaphores, frame_idx, prev_pre_copy_semaphore);
        let signal0 = unwrap_sema(
            &self.pass_infos[si].pre_copy_semaphores[0],
            "pre_copy[0] signal",
        )?;
        let signal1 = unwrap_sema(
            &self.pass_infos[si].pre_copy_semaphores[1],
            "pre_copy[1] signal",
        )?;
        let signals = [signal0, signal1];
        pre_copy_buf.submit(graphics_queue, &waits, &signals)?;
        self.pass_infos[si].pre_copy_buf = Some(pre_copy_buf);

        // 2. render intermediary frames via the engine
        let mut render_fds: Vec<RawFd> = vec![-1; X2_OUTS];
        for (r, fd) in render_fds.iter_mut().enumerate() {
            self.pass_infos[si].render_semaphores[r] = Some(
                unsafe { mini::Semaphore::export(next, device, fd) }?,
            );
        }
        let ctx_id = self.ctx_id;
        // fd hygiene: hand every exported fd to the engine through an exactly
        // once FdClaim. The imports consume the fds (driver closes on
        // success, the import helper closes on its own failure); any fd the
        // engine never reached (pre-import error) is closed by the claim
        // drops here on the error return — never a leak, never double-close.
        let mut in_gold = unsafe { engine::FdClaim::claim(pre_copy_semaphore_fd) };
        let mut out_gold: Vec<engine::FdClaim> = render_fds
            .iter()
            .map(|&fd| unsafe { engine::FdClaim::claim(fd) })
            .collect();
        drop(render_fds);
        engine::present_context(ctx_id, &mut in_gold, &mut out_gold)?;

        for (i, &src_out) in out_handles.iter().enumerate() {
            // 3. acquire next swapchain image
            self.pass_infos[si].acquire_semaphores[i] =
                Some(unsafe { mini::Semaphore::plain(next, device) }?);
            let Some(acquire_next_image) = next.acquire_next_image else {
                if rate_limit("swapctx.no_acquire_fn", 5) {
                    log_error!("swapctx: no chain vkAcquireNextImageKHR");
                }
                return Err(VulkanError::new(
                    vk::Result::ERROR_INITIALIZATION_FAILED,
                    "no chain vkAcquireNextImageKHR",
                ));
            };
            let mut image_idx: u32 = 0;
            let acquire_sema = unwrap_sema(
                &self.pass_infos[si].acquire_semaphores[i],
                "acquire wait",
            )?;
            let ares = unsafe {
                acquire_next_image(
                    device,
                    swapchain,
                    u64::MAX,
                    acquire_sema,
                    vk::Fence::null(),
                    &mut image_idx,
                )
            };
            if ares != vk::Result::SUCCESS && ares != vk::Result::SUBOPTIMAL_KHR {
                if rate_limit("swapctx.acquire_failed", 5) {
                    log_error!("swapctx: vkAcquireNextImageKHR failed: {ares:?}");
                }
                return Err(VulkanError::new(ares, "Failed to acquire next swapchain image"));
            }
            if image_idx >= images_len {
                if rate_limit("swapctx.acquire_idx_range", 5) {
                    log_error!("swapctx: acquired image idx {image_idx} out of range ({images_len})");
                }
                return Err(VulkanError::new(
                    vk::Result::ERROR_UNKNOWN,
                    "acquired image out of range",
                ));
            }

            // 4. copy output image to swapchain image
            self.pass_infos[si].post_copy_semaphores[i] =
                Some(unsafe { mini::Semaphore::plain(next, device) }?);
            self.pass_infos[si].prev_post_copy_semaphores[i] =
                Some(unsafe { mini::Semaphore::plain(next, device) }?);
            let post_copy_buf =
                unsafe { mini::CommandBuffer::new(next, device, &self.cmd_pool) }?;
            post_copy_buf.begin()?;

            let dst_image = self.swapchain_images[image_idx as usize];
            unsafe {
                mini::copy_image(
                    next,
                    post_copy_buf.handle(),
                    src_out,
                    dst_image,
                    extent.width,
                    extent.height,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                    false,
                    true,
                )
            }?;
            post_copy_buf.end()?;

            let wait0 = unwrap_sema(
                &self.pass_infos[si].acquire_semaphores[i],
                "post_copy wait0 (acquire)",
            )?;
            let wait1 = unwrap_sema(
                &self.pass_infos[si].render_semaphores[i],
                "post_copy wait1 (render)",
            )?;
            let waits = [wait0, wait1];
            let sig0 = unwrap_sema(
                &self.pass_infos[si].post_copy_semaphores[i],
                "post_copy signal0",
            )?;
            let sig1 = unwrap_sema(
                &self.pass_infos[si].prev_post_copy_semaphores[i],
                "post_copy signal1 (prev)",
            )?;
            let signals = [sig0, sig1];
            post_copy_buf.submit(graphics_queue, &waits, &signals)?;
            self.pass_infos[si].post_copy_bufs[i] = Some(post_copy_buf);

            // 5. present swapchain image
            let mut wait_semaphores = vec![unwrap_sema(
                &self.pass_infos[si].post_copy_semaphores[i],
                "present wait (post_copy)",
            )?];
            if i != 0 {
                wait_semaphores.push(unwrap_sema(
                    &self.pass_infos[si].prev_post_copy_semaphores[i - 1],
                    "present wait (prev_post_copy serial)",
                )?);
            }

            let present_indices = [image_idx];
            let mut present_info = vk::PresentInfoKHR::default()
                .wait_semaphores(&wait_semaphores)
                .swapchains(std::slice::from_ref(&swapchain))
                .image_indices(&present_indices);
            // app pNext only on the first present
            if i == 0 {
                present_info.p_next = p_next;
            }
            let Some(queue_present) = next.queue_present else {
                if rate_limit("swapctx.no_present_fn", 5) {
                    log_error!("swapctx: no chain vkQueuePresentKHR");
                }
                return Err(VulkanError::new(
                    vk::Result::ERROR_INITIALIZATION_FAILED,
                    "no chain vkQueuePresentKHR",
                ));
            };
            let pres = unsafe { queue_present(queue, &present_info) };
            if pres != vk::Result::SUCCESS && pres != vk::Result::SUBOPTIMAL_KHR {
                if rate_limit("swapctx.present_failed", 5) {
                    log_error!("swapctx: QueuePresentKHR failed: {pres:?}");
                }
                return Err(VulkanError::new(pres, "Failed to present swapchain image"));
            }
        }

        // 6. present actual next frame (the game's real frame)
        let last_prev_post_copy_semaphore = unwrap_sema(
            &self.pass_infos[si].prev_post_copy_semaphores[X2_OUTS - 1],
            "final present wait (last prev_post_copy)",
        )?;
        let wait_semaphores = [last_prev_post_copy_semaphore];
        let present_indices = [present_idx];
        let present_info = vk::PresentInfoKHR::default()
            .wait_semaphores(&wait_semaphores)
            .swapchains(std::slice::from_ref(&swapchain))
            .image_indices(&present_indices);
        let Some(queue_present) = next.queue_present else {
            if rate_limit("swapctx.no_present_fn_final", 5) {
                log_error!("swapctx: no chain vkQueuePresentKHR (final present)");
            }
            return Err(VulkanError::new(
                vk::Result::ERROR_INITIALIZATION_FAILED,
                "no chain vkQueuePresentKHR (final present)",
            ));
        };
        let res = unsafe { queue_present(queue, &present_info) };
        if res != vk::Result::SUCCESS && res != vk::Result::SUBOPTIMAL_KHR {
            if rate_limit("swapctx.present_failed_final", 5) {
                log_error!("swapctx: final QueuePresentKHR failed: {res:?}");
            }
            return Err(VulkanError::new(res, "Failed to present swapchain image"));
        }

        self.frame_idx.store(frame_idx + 1, Ordering::Relaxed);
        log_debug!("swapctx: present ok res={res:?} next frame_idx={}", frame_idx + 1);
        Ok(res)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn x2_outs_is_one() {
        assert_eq!(X2_OUTS, 1);
        assert_eq!(MULTIPLIER, 2);
    }

    #[test]
    fn slot_wraps_at_8() {
        assert_eq!(slot_of(0), 0);
        assert_eq!(slot_of(7), 7);
        assert_eq!(slot_of(8), 0);
        assert_eq!(slot_of(9), 1);
        assert_eq!(slot_of(u64::MAX), (u64::MAX % 8) as usize);
    }

    #[test]
    fn feed_slot_alternates() {
        assert_eq!(feed_slot(0), 0);
        assert_eq!(feed_slot(1), 1);
        assert_eq!(feed_slot(2), 0);
        assert_eq!(feed_slot(3), 1);
    }

    #[test]
    fn format_ldr_is_rgba16f() {
        assert_eq!(format_for(false), vk::Format::R16G16B16A16_SFLOAT);
    }

    #[test]
    fn format_hdr_is_rgba8_unorm() {
        assert_eq!(format_for(true), vk::Format::R8G8B8A8_UNORM);
    }

    #[test]
    fn precopy_waits_first_frame_no_serialization() {
        let waits = pre_copy_waits(&[], 0, Some(vk::Semaphore::from_raw(7)));
        assert_eq!(waits.len(), 0);
    }

    #[test]
    fn precopy_waits_appends_prev_slot_when_frame_gt0() {
        let sem0 = vk::Semaphore::from_raw(1);
        let sem1 = vk::Semaphore::from_raw(2);
        let prev = vk::Semaphore::from_raw(3);
        let waits = pre_copy_waits(&[sem0, sem1], 4, Some(prev));
        assert_eq!(waits.len(), 3);
        assert_eq!(waits[2], prev);
    }

    #[test]
    fn precopy_waits_missing_prev_slot_no_panic() {
        let waits = pre_copy_waits(&[], 10, None);
        assert_eq!(waits.len(), 0);
    }

    #[test]
    fn swap_ok_accepts_success_and_suboptimal() {
        assert!(swap_ok(vk::Result::SUCCESS).is_ok());
        assert!(swap_ok(vk::Result::SUBOPTIMAL_KHR).is_ok());
        assert!(swap_ok(vk::Result::ERROR_DEVICE_LOST).is_err());
    }

    #[test]
    fn pass_info_sized_to_outs() {
        let pass = PassInfo::new_with_outs(X2_OUTS);
        assert_eq!(pass.render_semaphores.len(), 1);
        assert_eq!(pass.acquire_semaphores.len(), 1);
        assert_eq!(pass.post_copy_bufs.len(), 1);
        assert_eq!(pass.post_copy_semaphores.len(), 1);
        assert_eq!(pass.prev_post_copy_semaphores.len(), 1);
        assert!(pass.render_semaphores[0].is_none());
        assert!(pass.pre_copy_buf.is_none());
        assert!(pass.pre_copy_semaphores[0].is_none());
    }

    #[test]
    fn slot_count_matches_reference() {
        assert_eq!(SLOT_COUNT, 8);
    }
}
