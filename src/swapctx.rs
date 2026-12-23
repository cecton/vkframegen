// Parts ported from lsfg-vk (MIT);
// see THIRD-PARTY-NOTICES.md.

use std::ffi::c_void;
use std::os::fd::{FromRawFd, OwnedFd, RawFd};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use ash::vk::{self, Handle as _};

use crate::devctx::{device_uuid_for, engine_flow_scale};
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

/// Upper bound of one pacing wait: long enough for a frame at any playable
/// rate to reach the screen, short enough that a WSI which stops reporting
/// presents cannot stall the game for long.
pub const PACING_TIMEOUT_NS: u64 = 100_000_000;

/// Consecutive timed-out pacing waits, with no wait ever succeeded on the
/// swapchain, after which pacing is turned off for it: the WSI does not
/// report presents, and every frame would otherwise lose the whole timeout.
/// Once a wait has succeeded the WSI is known to report them, so a timeout
/// is a GPU hitch (a loading screen, shader compilation) and only moves on
/// to the next frame.
pub const PACING_MAX_TIMEOUTS: u32 = 3;

/// Present pacing state of one swapchain. Every real frame is presented
/// with an increasing present id, and the present returns to the game only
/// once the previous real frame has reached the screen
/// (`vkWaitForPresentKHR`). Under FIFO the game is then held back before it
/// reads input for the next frame, rather than queueing finished frames in
/// the swapchain, which keeps input latency low at any refresh rate. The
/// generated frames carry no id.
#[derive(Debug, Default)]
pub struct Pacing {
    enabled: bool,
    /// last id handed out: a present id is used up once submitted, even
    /// when its present fails (ids must exceed every submitted one)
    last_issued: u64,
    /// id of the last real frame presented successfully, the only kind
    /// worth waiting for
    last_presented: u64,
    timeouts: u32,
    /// a wait has succeeded on this swapchain: the WSI reports presents
    seen_success: bool,
}

impl Pacing {
    pub fn new(enabled: bool) -> Self {
        Self {
            enabled,
            ..Self::default()
        }
    }

    pub fn enabled(&self) -> bool {
        self.enabled
    }

    /// Present id for the next real frame, `None` when pacing is off. The
    /// id is used up from here on, whether its present succeeds or not.
    pub fn next_id(&mut self) -> Option<u64> {
        if !self.enabled {
            return None;
        }
        self.last_issued += 1;
        Some(self.last_issued)
    }

    /// Records that the real frame carrying `id` was presented; returns the
    /// id of the previous successfully presented real frame, the one to
    /// wait for (none on the first frame).
    pub fn presented(&mut self, id: u64) -> Option<u64> {
        let prev = self.last_presented;
        self.last_presented = id;
        (prev != 0).then_some(prev)
    }

    /// Accounts the result of a wait. Turns pacing off for good on an error,
    /// or after [`PACING_MAX_TIMEOUTS`] consecutive timeouts while no wait
    /// has ever succeeded, and then returns the reason.
    pub fn waited(&mut self, res: vk::Result) -> Option<String> {
        match res {
            vk::Result::SUCCESS | vk::Result::SUBOPTIMAL_KHR => {
                self.seen_success = true;
                None
            }
            vk::Result::TIMEOUT if self.seen_success => None,
            vk::Result::TIMEOUT => {
                self.timeouts += 1;
                (self.timeouts >= PACING_MAX_TIMEOUTS).then(|| {
                    self.enabled = false;
                    format!("{} consecutive waits timed out", self.timeouts)
                })
            }
            other => {
                self.enabled = false;
                Some(format!("wait failed: {other:?}"))
            }
        }
    }
}

/// Present pacing of one swapchain: its [`Pacing`] state and the handles
/// the wait needs. The frame-generating [`SwapState`] paces its real frames
/// with it; with a multiplier of 1 it is all the layer keeps for the
/// swapchain, and [`PacedSwapchain::present`] presents the app's frames.
pub struct PacedSwapchain {
    dev: DevCtx,
    swapchain: vk::SwapchainKHR,
    pacing: Pacing,
}

impl PacedSwapchain {
    pub fn new(dev: DevCtx, swapchain: vk::SwapchainKHR) -> Self {
        let pacing = Pacing::new(dev.pacing && dev.next.wait_for_present.is_some());
        log_info!(
            "swapctx: present pacing {}",
            if pacing.enabled() { "on" } else { "off" }
        );
        Self {
            dev,
            swapchain,
            pacing,
        }
    }

    /// See [`Pacing::next_id`].
    pub fn next_id(&mut self) -> Option<u64> {
        self.pacing.next_id()
    }

    /// After the real frame `id` was presented, wait until the previous
    /// real frame is on screen. Never fails the present: a failing wait
    /// turns pacing off for this swapchain instead.
    pub fn pace(&mut self, id: u64) {
        let Some(prev) = self.pacing.presented(id) else {
            return;
        };
        let Some(wait_for_present) = self.dev.next.wait_for_present else {
            return;
        };
        let res =
            unsafe { wait_for_present(self.dev.device, self.swapchain, prev, PACING_TIMEOUT_NS) };
        log_debug!("swapctx: pacing waited for present_id={prev}: {res:?}");
        if let Some(why) = self.pacing.waited(res) {
            log_warn!(
                "swapctx: present pacing off for swapchain {:#x}: {why}",
                self.swapchain.as_raw()
            );
        }
    }

    /// The app's present without frame generation (multiplier 1): the app's
    /// present info through the chain, with a `VkPresentIdKHR` in front of
    /// its pNext chain while pacing is on (the id for the first swapchain,
    /// the one this state belongs to; 0, no id, for any other), then the
    /// pacing wait. Returns the chain's result; pacing never fails it.
    ///
    /// # Safety
    /// `info` must be a valid present info whose first swapchain is this
    /// one; `queue` a queue of the owning device.
    pub unsafe fn present(
        &mut self,
        queue: vk::Queue,
        info: &vk::PresentInfoKHR<'_>,
    ) -> vk::Result {
        let Some(queue_present) = self.dev.next.queue_present else {
            if rate_limit("swapctx.no_present_fn_paced", 5) {
                log_error!("swapctx: no chain vkQueuePresentKHR (paced present)");
            }
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        };
        let pacing_id = self.pacing.next_id().filter(|_| info.swapchain_count > 0);
        let mut ids = vec![0; info.swapchain_count as usize];
        if let (Some(id), Some(first)) = (pacing_id, ids.first_mut()) {
            *first = id;
        }
        let mut present_id = vk::PresentIdKHR::default().present_ids(&ids);
        present_id.p_next = info.p_next;
        let mut patched = *info;
        if pacing_id.is_some() {
            patched.p_next = (&raw const present_id).cast();
        }
        log_debug!(
            "swapctx: present without framegen present_id={}",
            pacing_id.unwrap_or(0)
        );
        let res = unsafe { queue_present(queue, &patched) };
        if let Some(id) = pacing_id
            && (res == vk::Result::SUCCESS || res == vk::Result::SUBOPTIMAL_KHR)
        {
            self.pace(id);
        }
        res
    }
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
pub fn unwrap_sema(slot: &Option<mini::Semaphore>, what: &'static str) -> Result<vk::Semaphore> {
    slot.as_ref().map(|s| s.handle()).ok_or_else(|| {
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
    /// Per-slot vectors sized to `multiplier - 1`, contents created fresh
    /// each frame inside `present` exactly like the reference.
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
    paced: PacedSwapchain,
    pass_infos: [PassInfo; SLOT_COUNT],
    // declared AFTER pass_infos on purpose: Rust drops fields in declaration
    // order, and the PassInfo command buffers must be freed while the pool is
    // still alive (C++ reference gets this for free from reverse-declaration
    // destruction); freeing from a destroyed pool is the RADV teardown crash.
    cmd_pool: mini::CommandPool,
}

impl SwapState {
    /// Create the swapchain context (one per swapchain, multiplier 2 or
    /// more): export images for the engine feed, one output per generated
    /// frame, initialize the engine for this device's uuid, and build the
    /// 8-slot pass table.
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
            "swapctx: new swapchain {:#x} extent={{w:{} h:{}}} images={} hdr={} flow_scale={} multiplier={}",
            swapchain.as_raw(),
            extent.width,
            extent.height,
            images.len(),
            cfg.hdr,
            cfg.flow_scale,
            cfg.multiplier
        );
        if cfg.multiplier < 2 {
            return Err(VulkanError::new(
                vk::Result::ERROR_INITIALIZATION_FAILED,
                "swapctx: multiplier 1 generates no frames",
            ));
        }
        let outs = (cfg.multiplier - 1) as usize;
        let format = format_for(cfg.hdr);
        let next = dev.next;
        let device = dev.device;
        let physical_device = dev.physical_device;

        let fail = |e: VulkanError| {
            log_error!("swapctx: creation failed: {e}");
            e
        };

        // prepare textures for the framegen engine (export fds cross into the
        // engine). Each fd is owned the moment it is exported, so any early
        // return below closes it; create_context takes them over.
        let export = |usage: vk::ImageUsageFlags| -> Result<(mini::Image, OwnedFd)> {
            let mut fd: RawFd = -1;
            let image = unsafe {
                mini::Image::export_new(
                    next,
                    device,
                    &dev.pd_mem_props,
                    extent,
                    format,
                    usage,
                    vk::ImageAspectFlags::COLOR,
                    &mut fd,
                )
            }
            .map_err(fail)?;
            // invariant: a successful export hands back a fresh fd we own
            Ok((image, unsafe { OwnedFd::from_raw_fd(fd) }))
        };
        let (frame_0, fd_0) = export(vk::ImageUsageFlags::TRANSFER_DST)?;
        let (frame_1, fd_1) = export(vk::ImageUsageFlags::TRANSFER_DST)?;

        let mut out_fds: Vec<OwnedFd> = Vec::with_capacity(outs);
        let mut out_n = Vec::with_capacity(outs);
        for _ in 0..outs {
            let (image, fd) = export(vk::ImageUsageFlags::TRANSFER_SRC)?;
            out_n.push(image);
            out_fds.push(fd);
        }

        // initialize the engine (it keeps this layer's hooks out of its
        // private instance and device itself; see hooks::EngineInstanceGuard)
        let uuid = device_uuid_for(physical_device).map_err(fail)?;

        // Engine initialization failure is terminal for the process
        // (AGENTS contract): flip force_2x once, then passthrough everything.
        unsafe {
            engine::initialize(
                uuid,
                cfg.hdr,
                engine_flow_scale(cfg.flow_scale),
                outs as u64,
                cfg.model,
            )
        }
        .map_err(|e| {
            crate::config::disable_force_2x("engine initialize failed");
            fail(e)
        })?;
        let ctx_id = engine::create_context(Some(fd_0), Some(fd_1), out_fds, extent, format)
            .map_err(|e| {
                crate::config::disable_force_2x("engine context creation failed");
                fail(e)
            })?;

        // prepare render passes. The engine context exists by now: on
        // failure delete it here, nothing else knows its id (the swapchain
        // is then registered degraded, without a context).
        let cmd_pool = match unsafe { mini::CommandPool::new(next, device, dev.graphics_family) } {
            Ok(pool) => pool,
            Err(e) => {
                if let Err(del) = engine::delete_context(ctx_id) {
                    log_warn!("swapctx: delete_context({ctx_id}) after failed setup: {del}");
                }
                return Err(fail(e));
            }
        };
        let pass_infos = std::array::from_fn(|_| PassInfo::new_with_outs(outs));

        log_info!("swapctx: created engine context id {ctx_id}");
        let paced = PacedSwapchain::new(dev, swapchain);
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
            paced,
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
    /// (6-step dance, one generated frame per engine output).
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
        unsafe {
            self.present_with(
                p_next,
                queue,
                game_render_semaphores,
                present_idx,
                engine::present_context,
            )
        }
    }

    /// `present` with the engine call injected (test seam: the protocol
    /// tests drive the routine against a stub engine and stub driver).
    ///
    /// # Safety
    /// Same contract as [`SwapState::present`].
    pub(crate) unsafe fn present_with(
        &mut self,
        p_next: *const c_void,
        queue: vk::Queue,
        game_render_semaphores: &[vk::Semaphore],
        present_idx: u32,
        engine_present: impl FnOnce(i32, &mut engine::FdClaim, &mut [engine::FdClaim]) -> Result<()>,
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
            return Err(VulkanError::new(
                vk::Result::ERROR_UNKNOWN,
                "present index out of range",
            ));
        }
        let dst = if feed_slot(frame_idx) == 0 {
            self.frame_0.handle()
        } else {
            self.frame_1.handle()
        };
        let out_handles: Vec<vk::Image> = self.out_n.iter().map(|img| img.handle()).collect();
        let images_len = self.swapchain_images.len() as u32;

        // 1. copy swapchain image to frame_0/frame_1
        let mut pre_copy_semaphore_fd: RawFd = -1;
        self.pass_infos[si].pre_copy_semaphores[0] =
            Some(unsafe { mini::Semaphore::export(next, device, &mut pre_copy_semaphore_fd) }?);
        // fd hygiene: every exported fd is claimed the moment it exists, so
        // any early return before the engine import closes it exactly once
        // (the import consumes it: driver closes on success, the import
        // helper closes on its own failure) — never a leak, never a double
        // close.
        let mut in_gold = unsafe { engine::FdClaim::claim(pre_copy_semaphore_fd) };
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
            self.pass_infos[idx].pre_copy_semaphores[1]
                .as_ref()
                .map(|s| s.handle())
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
        let outs = self.out_n.len();
        let mut out_gold: Vec<engine::FdClaim> = Vec::with_capacity(outs);
        for r in 0..outs {
            let mut fd: RawFd = -1;
            self.pass_infos[si].render_semaphores[r] =
                Some(unsafe { mini::Semaphore::export(next, device, &mut fd) }?);
            out_gold.push(unsafe { engine::FdClaim::claim(fd) });
        }
        let ctx_id = self.ctx_id;
        engine_present(ctx_id, &mut in_gold, &mut out_gold)?;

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
            let acquire_sema =
                unwrap_sema(&self.pass_infos[si].acquire_semaphores[i], "acquire wait")?;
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
                return Err(VulkanError::new(
                    ares,
                    "Failed to acquire next swapchain image",
                ));
            }
            if image_idx >= images_len {
                if rate_limit("swapctx.acquire_idx_range", 5) {
                    log_error!(
                        "swapctx: acquired image idx {image_idx} out of range ({images_len})"
                    );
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
            let post_copy_buf = unsafe { mini::CommandBuffer::new(next, device, &self.cmd_pool) }?;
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
            log_debug!(
                "swapctx: present generated {i} frame_idx={frame_idx} image_idx={image_idx} waits={}",
                wait_semaphores.len()
            );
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
            &self.pass_infos[si].prev_post_copy_semaphores[outs - 1],
            "final present wait (last prev_post_copy)",
        )?;
        let wait_semaphores = [last_prev_post_copy_semaphore];
        let present_indices = [present_idx];
        let pacing_id = self.paced.next_id();
        let present_ids = [pacing_id.unwrap_or(0)];
        let mut present_id_info = vk::PresentIdKHR::default().present_ids(&present_ids);
        let mut present_info = vk::PresentInfoKHR::default()
            .wait_semaphores(&wait_semaphores)
            .swapchains(std::slice::from_ref(&swapchain))
            .image_indices(&present_indices);
        if pacing_id.is_some() {
            present_info = present_info.push_next(&mut present_id_info);
        }
        let Some(queue_present) = next.queue_present else {
            if rate_limit("swapctx.no_present_fn_final", 5) {
                log_error!("swapctx: no chain vkQueuePresentKHR (final present)");
            }
            return Err(VulkanError::new(
                vk::Result::ERROR_INITIALIZATION_FAILED,
                "no chain vkQueuePresentKHR (final present)",
            ));
        };
        log_debug!(
            "swapctx: present real frame_idx={frame_idx} image_idx={present_idx} waits={} present_id={}",
            wait_semaphores.len(),
            present_ids[0]
        );
        let res = unsafe { queue_present(queue, &present_info) };
        if res != vk::Result::SUCCESS && res != vk::Result::SUBOPTIMAL_KHR {
            if rate_limit("swapctx.present_failed_final", 5) {
                log_error!("swapctx: final QueuePresentKHR failed: {res:?}");
            }
            return Err(VulkanError::new(res, "Failed to present swapchain image"));
        }

        self.frame_idx.store(frame_idx + 1, Ordering::Relaxed);
        log_debug!(
            "swapctx: present ok res={res:?} next frame_idx={}",
            frame_idx + 1
        );
        if let Some(id) = pacing_id {
            self.paced.pace(id);
        }
        Ok(res)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// GPU-free protocol tests: `SwapState::present_with` runs against a
    /// stub `NextDevice` whose entry points record every submit / acquire /
    /// present, and a stub engine; assertions are by semaphore role.
    mod protocol {
        use super::*;
        use crate::hooks::NextDevice;
        use std::cell::RefCell;
        use std::collections::HashMap;
        use std::os::fd::{FromRawFd, IntoRawFd, OwnedFd};

        #[derive(Debug, Clone, PartialEq)]
        enum Ev {
            Submit {
                waits: Vec<u64>,
                signals: Vec<u64>,
            },
            Engine {
                in_sem: Option<u64>,
                out_sems: Vec<u64>,
            },
            Acquire {
                signal: u64,
            },
            Present {
                waits: Vec<u64>,
                image: u32,
                app_pnext: bool,
            },
        }

        const GAME_SEM: u64 = 0x77;
        const ACQUIRED_IMAGE: u32 = 2;
        const SWAP_IMAGES: u32 = 3;

        thread_local! {
            static EVS: RefCell<Vec<Ev>> = const { RefCell::new(Vec::new()) };
            static NEXT_HANDLE: RefCell<u64> = const { RefCell::new(0x1000) };
            static FD_SEM: RefCell<HashMap<i32, u64>> = RefCell::new(HashMap::new());
            static EXPORTED: RefCell<usize> = const { RefCell::new(0) };
            /// fail the n-th vkGetSemaphoreFdKHR call (1-based; 0 = never)
            static FAIL_FD_AT: RefCell<usize> = const { RefCell::new(0) };
            static MEM_EXPORTED: RefCell<usize> = const { RefCell::new(0) };
            /// fail the n-th vkGetMemoryFdKHR call (1-based; 0 = never)
            static FAIL_MEM_FD_AT: RefCell<usize> = const { RefCell::new(0) };
            /// decode present pNext chains (only for tests passing a valid
            /// app pNext; the others pass a dangling one)
            static DECODE_PNEXT: RefCell<bool> = const { RefCell::new(false) };
            /// present id of every present, 0 when it carries none
            static PRESENT_IDS: RefCell<Vec<u64>> = const { RefCell::new(Vec::new()) };
            /// present id of every vkWaitForPresentKHR call
            static WAITS: RefCell<Vec<u64>> = const { RefCell::new(Vec::new()) };
            static WAIT_RESULT: RefCell<vk::Result> = const { RefCell::new(vk::Result::SUCCESS) };
            static PRESENTS: RefCell<usize> = const { RefCell::new(0) };
            /// fail the n-th vkQueuePresentKHR call (1-based; 0 = never)
            static FAIL_PRESENT_AT: RefCell<usize> = const { RefCell::new(0) };
        }

        fn record(ev: Ev) {
            EVS.with(|e| e.borrow_mut().push(ev));
        }
        fn fresh() -> u64 {
            NEXT_HANDLE.with(|n| {
                *n.borrow_mut() += 1;
                *n.borrow()
            })
        }
        fn raws(p: *const vk::Semaphore, n: u32) -> Vec<u64> {
            if n == 0 {
                return Vec::new();
            }
            unsafe { std::slice::from_raw_parts(p, n as usize) }
                .iter()
                .map(|s| s.as_raw())
                .collect()
        }

        /// Per-test-thread marker directory: exported fds point at files in
        /// it, so leak checks find them in /proc/self/fd regardless of
        /// fd-number reuse by tests running in parallel.
        fn marker_dir() -> std::path::PathBuf {
            std::env::temp_dir().join(format!(
                "vkframegen-test-{}-{:?}",
                std::process::id(),
                std::thread::current().id()
            ))
        }
        fn marked_fd() -> i32 {
            let dir = marker_dir();
            std::fs::create_dir_all(&dir).unwrap();
            let n = EXPORTED.with(|e| {
                *e.borrow_mut() += 1;
                *e.borrow()
            });
            std::fs::File::create(dir.join(format!("sem{n}")))
                .unwrap()
                .into_raw_fd()
        }
        fn open_marked() -> usize {
            let dir = marker_dir();
            std::fs::read_dir("/proc/self/fd")
                .unwrap()
                .filter_map(|e| std::fs::read_link(e.ok()?.path()).ok())
                .filter(|t| t.starts_with(&dir))
                .count()
        }
        /// Image fds are marked too, on their own counter so semaphore
        /// failure injection keeps counting semaphore exports only.
        fn marked_mem_fd() -> i32 {
            let dir = marker_dir();
            std::fs::create_dir_all(&dir).unwrap();
            let n = MEM_EXPORTED.with(|e| {
                *e.borrow_mut() += 1;
                *e.borrow()
            });
            std::fs::File::create(dir.join(format!("mem{n}")))
                .unwrap()
                .into_raw_fd()
        }

        unsafe extern "system" fn create_semaphore(
            _: vk::Device,
            _: *const vk::SemaphoreCreateInfo<'_>,
            _: *const vk::AllocationCallbacks<'_>,
            out: *mut vk::Semaphore,
        ) -> vk::Result {
            unsafe { *out = vk::Semaphore::from_raw(fresh()) };
            vk::Result::SUCCESS
        }
        unsafe extern "system" fn destroy_semaphore(
            _: vk::Device,
            _: vk::Semaphore,
            _: *const vk::AllocationCallbacks<'_>,
        ) {
        }
        unsafe extern "system" fn get_semaphore_fd(
            _: vk::Device,
            info: *const vk::SemaphoreGetFdInfoKHR<'_>,
            fd: *mut i32,
        ) -> vk::Result {
            let call = EXPORTED.with(|e| *e.borrow()) + 1;
            if FAIL_FD_AT.with(|f| *f.borrow()) == call {
                return vk::Result::ERROR_OUT_OF_HOST_MEMORY;
            }
            let f = marked_fd();
            FD_SEM.with(|m| {
                m.borrow_mut()
                    .insert(f, unsafe { (*info).semaphore.as_raw() })
            });
            unsafe { *fd = f };
            vk::Result::SUCCESS
        }
        unsafe extern "system" fn allocate_cmd(
            _: vk::Device,
            _: *const vk::CommandBufferAllocateInfo<'_>,
            out: *mut vk::CommandBuffer,
        ) -> vk::Result {
            unsafe { *out = vk::CommandBuffer::from_raw(fresh()) };
            vk::Result::SUCCESS
        }
        unsafe extern "system" fn free_cmd(
            _: vk::Device,
            _: vk::CommandPool,
            _: u32,
            _: *const vk::CommandBuffer,
        ) {
        }
        unsafe extern "system" fn begin_cmd(
            _: vk::CommandBuffer,
            _: *const vk::CommandBufferBeginInfo<'_>,
        ) -> vk::Result {
            vk::Result::SUCCESS
        }
        unsafe extern "system" fn end_cmd(_: vk::CommandBuffer) -> vk::Result {
            vk::Result::SUCCESS
        }
        unsafe extern "system" fn set_loader_data(_: vk::Device, _: *mut c_void) -> vk::Result {
            vk::Result::SUCCESS
        }
        unsafe extern "system" fn barrier(
            _: vk::CommandBuffer,
            _: vk::PipelineStageFlags,
            _: vk::PipelineStageFlags,
            _: vk::DependencyFlags,
            _: u32,
            _: *const vk::MemoryBarrier<'_>,
            _: u32,
            _: *const vk::BufferMemoryBarrier<'_>,
            _: u32,
            _: *const vk::ImageMemoryBarrier<'_>,
        ) {
        }
        unsafe extern "system" fn blit(
            _: vk::CommandBuffer,
            _: vk::Image,
            _: vk::ImageLayout,
            _: vk::Image,
            _: vk::ImageLayout,
            _: u32,
            _: *const vk::ImageBlit,
            _: vk::Filter,
        ) {
        }
        unsafe extern "system" fn queue_submit(
            _: vk::Queue,
            _: u32,
            s: *const vk::SubmitInfo<'_>,
            _: vk::Fence,
        ) -> vk::Result {
            let s = unsafe { &*s };
            record(Ev::Submit {
                waits: raws(s.p_wait_semaphores, s.wait_semaphore_count),
                signals: raws(s.p_signal_semaphores, s.signal_semaphore_count),
            });
            vk::Result::SUCCESS
        }
        unsafe extern "system" fn acquire(
            _: vk::Device,
            _: vk::SwapchainKHR,
            _: u64,
            sem: vk::Semaphore,
            _: vk::Fence,
            idx: *mut u32,
        ) -> vk::Result {
            unsafe { *idx = ACQUIRED_IMAGE };
            record(Ev::Acquire {
                signal: sem.as_raw(),
            });
            vk::Result::SUCCESS
        }
        unsafe extern "system" fn queue_present(
            _: vk::Queue,
            p: *const vk::PresentInfoKHR<'_>,
        ) -> vk::Result {
            let p = unsafe { &*p };
            if DECODE_PNEXT.with(|d| *d.borrow()) {
                let mut id = 0;
                let mut node = p.p_next.cast::<vk::BaseInStructure>();
                while !node.is_null() {
                    let cur = unsafe { &*node };
                    if cur.s_type == vk::StructureType::PRESENT_ID_KHR {
                        id = unsafe { *(*node.cast::<vk::PresentIdKHR>()).p_present_ids };
                    }
                    node = cur.p_next;
                }
                PRESENT_IDS.with(|v| v.borrow_mut().push(id));
            }
            let call = PRESENTS.with(|n| {
                *n.borrow_mut() += 1;
                *n.borrow()
            });
            if FAIL_PRESENT_AT.with(|f| *f.borrow()) == call {
                return vk::Result::ERROR_OUT_OF_DATE_KHR;
            }
            record(Ev::Present {
                waits: raws(p.p_wait_semaphores, p.wait_semaphore_count),
                image: unsafe { *p.p_image_indices },
                app_pnext: !p.p_next.is_null(),
            });
            vk::Result::SUCCESS
        }
        unsafe extern "system" fn wait_for_present(
            _: vk::Device,
            _: vk::SwapchainKHR,
            id: u64,
            timeout: u64,
        ) -> vk::Result {
            assert_eq!(timeout, PACING_TIMEOUT_NS);
            WAITS.with(|w| w.borrow_mut().push(id));
            WAIT_RESULT.with(|r| *r.borrow())
        }
        unsafe extern "system" fn create_pool(
            _: vk::Device,
            _: *const vk::CommandPoolCreateInfo<'_>,
            _: *const vk::AllocationCallbacks<'_>,
            out: *mut vk::CommandPool,
        ) -> vk::Result {
            unsafe { *out = vk::CommandPool::from_raw(fresh()) };
            vk::Result::SUCCESS
        }
        unsafe extern "system" fn destroy_pool(
            _: vk::Device,
            _: vk::CommandPool,
            _: *const vk::AllocationCallbacks<'_>,
        ) {
        }
        unsafe extern "system" fn create_image(
            _: vk::Device,
            _: *const vk::ImageCreateInfo<'_>,
            _: *const vk::AllocationCallbacks<'_>,
            out: *mut vk::Image,
        ) -> vk::Result {
            unsafe { *out = vk::Image::from_raw(fresh()) };
            vk::Result::SUCCESS
        }
        unsafe extern "system" fn destroy_image(
            _: vk::Device,
            _: vk::Image,
            _: *const vk::AllocationCallbacks<'_>,
        ) {
        }
        unsafe extern "system" fn mem_reqs(
            _: vk::Device,
            _: vk::Image,
            r: *mut vk::MemoryRequirements,
        ) {
            unsafe {
                (*r).memory_type_bits = 1;
                (*r).size = 64;
            }
        }
        unsafe extern "system" fn allocate_memory(
            _: vk::Device,
            _: *const vk::MemoryAllocateInfo<'_>,
            _: *const vk::AllocationCallbacks<'_>,
            out: *mut vk::DeviceMemory,
        ) -> vk::Result {
            unsafe { *out = vk::DeviceMemory::from_raw(fresh()) };
            vk::Result::SUCCESS
        }
        unsafe extern "system" fn bind_image_mem(
            _: vk::Device,
            _: vk::Image,
            _: vk::DeviceMemory,
            _: u64,
        ) -> vk::Result {
            vk::Result::SUCCESS
        }
        unsafe extern "system" fn free_memory(
            _: vk::Device,
            _: vk::DeviceMemory,
            _: *const vk::AllocationCallbacks<'_>,
        ) {
        }
        unsafe extern "system" fn get_memory_fd(
            _: vk::Device,
            _: *const vk::MemoryGetFdInfoKHR<'_>,
            fd: *mut i32,
        ) -> vk::Result {
            let call = MEM_EXPORTED.with(|e| *e.borrow()) + 1;
            if FAIL_MEM_FD_AT.with(|f| *f.borrow()) == call {
                return vk::Result::ERROR_OUT_OF_HOST_MEMORY;
            }
            unsafe { *fd = marked_mem_fd() };
            vk::Result::SUCCESS
        }

        fn stub_dev() -> DevCtx {
            // invariant: NextDevice is all Option<fn>; zeroed == every slot None
            let mut n: NextDevice = unsafe { std::mem::zeroed() };
            n.create_semaphore = Some(create_semaphore);
            n.destroy_semaphore = Some(destroy_semaphore);
            n.get_semaphore_fd = Some(get_semaphore_fd);
            n.allocate_cmd = Some(allocate_cmd);
            n.free_cmd = Some(free_cmd);
            n.begin_cmd = Some(begin_cmd);
            n.end_cmd = Some(end_cmd);
            n.set_device_loader_data = Some(set_loader_data);
            n.cmd_pipeline_barrier = Some(barrier);
            n.cmd_blit_image = Some(blit);
            n.queue_submit = Some(queue_submit);
            n.acquire_next_image = Some(acquire);
            n.queue_present = Some(queue_present);
            n.create_cmd_pool = Some(create_pool);
            n.destroy_cmd_pool = Some(destroy_pool);
            n.create_image = Some(create_image);
            n.destroy_image = Some(destroy_image);
            n.image_mem_reqs = Some(mem_reqs);
            n.allocate_memory = Some(allocate_memory);
            n.bind_image_mem = Some(bind_image_mem);
            n.free_memory = Some(free_memory);
            n.get_memory_fd = Some(get_memory_fd);
            let mut memory_types = [vk::MemoryType::default(); vk::MAX_MEMORY_TYPES];
            memory_types[0].property_flags = vk::MemoryPropertyFlags::DEVICE_LOCAL;
            let pd_mem_props = vk::PhysicalDeviceMemoryProperties {
                memory_type_count: 1,
                memory_types,
                ..Default::default()
            };
            DevCtx {
                device: vk::Device::from_raw(1),
                next: n,
                physical_device: vk::PhysicalDevice::from_raw(2),
                graphics_queue: vk::Queue::from_raw(3),
                graphics_family: 0,
                pd_mem_props,
                pacing: false,
            }
        }

        fn stub_state(outs: usize) -> SwapState {
            let dev = stub_dev();
            let swapchain = vk::SwapchainKHR::from_raw(4);
            let extent = vk::Extent2D {
                width: 8,
                height: 8,
            };
            let image = || {
                let mut fd = -1;
                let img = unsafe {
                    mini::Image::export_new(
                        dev.next,
                        dev.device,
                        &dev.pd_mem_props,
                        extent,
                        format_for(false),
                        vk::ImageUsageFlags::TRANSFER_DST,
                        vk::ImageAspectFlags::COLOR,
                        &mut fd,
                    )
                }
                .unwrap();
                drop(unsafe { OwnedFd::from_raw_fd(fd) });
                img
            };
            SwapState {
                dev,
                swapchain,
                swapchain_images: (0..u64::from(SWAP_IMAGES))
                    .map(|i| vk::Image::from_raw(0x9000 + i))
                    .collect(),
                extent,
                frame_0: image(),
                frame_1: image(),
                out_n: (0..outs).map(|_| image()).collect(),
                ctx_id: 7,
                frame_idx: AtomicU64::new(0),
                paced: PacedSwapchain {
                    dev,
                    swapchain,
                    pacing: Pacing::default(),
                },
                pass_infos: std::array::from_fn(|_| PassInfo::new_with_outs(outs)),
                cmd_pool: unsafe { mini::CommandPool::new(dev.next, dev.device, 0) }.unwrap(),
            }
        }

        /// Stub engine: consumes the claims exactly like the real import
        /// would and records which semaphores crossed the boundary.
        fn stub_engine(
            _: i32,
            inp: &mut engine::FdClaim,
            outs: &mut [engine::FdClaim],
        ) -> Result<()> {
            let sem = |c: &mut engine::FdClaim| {
                let fd = c.take_raw();
                let s = FD_SEM.with(|m| m.borrow()[&fd]);
                drop(unsafe { OwnedFd::from_raw_fd(fd) });
                s
            };
            record(Ev::Engine {
                in_sem: inp.is_some().then(|| sem(inp)),
                out_sems: outs.iter_mut().map(sem).collect(),
            });
            Ok(())
        }

        /// The reference present routine (lsfg-vk src/context.cpp
        /// `LsContext::present`) with `outs` generated frames, asserted by
        /// semaphore role rather than by handle value, over more than one
        /// wrap of the 8-slot pass table.
        fn check_reference_protocol(outs: usize) {
            let mut st = stub_state(outs);
            let mut prev_pre_copy_1 = None;
            for f in 0..(SLOT_COUNT as u32 + 2) {
                EVS.with(|e| e.borrow_mut().clear());
                let app_idx = f % SWAP_IMAGES;
                let res = unsafe {
                    st.present_with(
                        std::ptr::dangling(),
                        vk::Queue::from_raw(3),
                        &[vk::Semaphore::from_raw(GAME_SEM)],
                        app_idx,
                        stub_engine,
                    )
                };
                assert_eq!(res.unwrap(), vk::Result::SUCCESS);
                let ev = EVS.with(|e| e.borrow().clone());
                assert_eq!(ev.len(), 3 + 3 * outs, "frame {f}: call count {ev:#?}");
                let [
                    Ev::Submit {
                        waits: pre_w,
                        signals: pre_s,
                    },
                    Ev::Engine {
                        in_sem: Some(engine_in),
                        out_sems,
                    },
                ] = &ev[..2]
                else {
                    panic!("frame {f}: unexpected call sequence {ev:#?}");
                };
                // 1. pre-copy waits the game semaphores (+ previous slot's preCopy[1])
                let mut want = vec![GAME_SEM];
                want.extend(prev_pre_copy_1);
                assert_eq!(pre_w, &want, "frame {f}: pre-copy waits");
                assert_eq!(pre_s.len(), 2, "frame {f}: pre-copy signals");
                // 2. engine consumes preCopy[0] (exported), hands back render[i]
                assert_eq!(
                    *engine_in, pre_s[0],
                    "frame {f}: engine input is preCopy[0]"
                );
                assert_eq!(out_sems.len(), outs);
                let mut prev_post_copy: Option<u64> = None;
                for (i, gen_ev) in ev[2..2 + 3 * outs].chunks(3).enumerate() {
                    let [
                        Ev::Acquire { signal: acq },
                        Ev::Submit {
                            waits: post_w,
                            signals: post_s,
                        },
                        Ev::Present {
                            waits: gen_w,
                            image: gen_img,
                            app_pnext,
                        },
                    ] = gen_ev
                    else {
                        panic!("frame {f} generated {i}: unexpected call sequence {ev:#?}");
                    };
                    // 3+4. post-copy waits [acquire, render]; signals [postCopy, prevPostCopy]
                    assert_eq!(
                        post_w,
                        &vec![*acq, out_sems[i]],
                        "frame {f} generated {i}: post-copy waits"
                    );
                    assert_eq!(
                        post_s.len(),
                        2,
                        "frame {f} generated {i}: post-copy signals"
                    );
                    // 5. generated frame: waits postCopy (+ the previous
                    // generated frame's prevPostCopy), acquired image, app
                    // pNext on the first only
                    let mut want = vec![post_s[0]];
                    want.extend(prev_post_copy);
                    assert_eq!(gen_w, &want, "frame {f} generated {i}: present waits");
                    assert_eq!(*gen_img, ACQUIRED_IMAGE);
                    assert_eq!(*app_pnext, i == 0, "frame {f} generated {i}: app pNext");
                    prev_post_copy = Some(post_s[1]);
                }
                // 6. real frame: waits the last prevPostCopy, app's own image index
                let Some(Ev::Present {
                    waits: real_w,
                    image: real_img,
                    app_pnext: false,
                }) = ev.last()
                else {
                    panic!("frame {f}: unexpected call sequence {ev:#?}");
                };
                assert_eq!(
                    real_w,
                    &vec![prev_post_copy.unwrap()],
                    "frame {f}: real present waits"
                );
                assert_eq!(*real_img, app_idx);
                prev_pre_copy_1 = Some(pre_s[1]);
            }
            assert_eq!(st.frame_idx(), u64::from(SLOT_COUNT as u32 + 2));
        }

        #[test]
        fn present_follows_reference_protocol_x2() {
            check_reference_protocol(1);
        }

        #[test]
        fn present_follows_reference_protocol_x3() {
            check_reference_protocol(2);
        }

        #[test]
        fn present_follows_reference_protocol_x4() {
            check_reference_protocol(3);
        }

        /// Runs `frames` frames with pacing on and returns the present ids
        /// (generated, real, generated, ...) and the waited ids. Every frame
        /// must succeed unless `fail_present_at` (1-based present call, 0 =
        /// none) makes one fail.
        fn run_paced(
            frames: u32,
            wait_result: vk::Result,
            fail_present_at: usize,
        ) -> (Vec<u64>, Vec<u64>) {
            run_paced_outs(1, frames, wait_result, fail_present_at)
        }

        fn run_paced_outs(
            outs: usize,
            frames: u32,
            wait_result: vk::Result,
            fail_present_at: usize,
        ) -> (Vec<u64>, Vec<u64>) {
            let mut st = stub_state(outs);
            st.paced.dev.next.wait_for_present = Some(wait_for_present);
            st.paced.pacing = Pacing::new(true);
            DECODE_PNEXT.with(|d| *d.borrow_mut() = true);
            WAIT_RESULT.with(|r| *r.borrow_mut() = wait_result);
            FAIL_PRESENT_AT.with(|f| *f.borrow_mut() = fail_present_at);
            for f in 0..frames {
                let res = unsafe {
                    st.present_with(
                        std::ptr::null(),
                        vk::Queue::from_raw(3),
                        &[vk::Semaphore::from_raw(GAME_SEM)],
                        f % SWAP_IMAGES,
                        stub_engine,
                    )
                };
                if fail_present_at == 0 {
                    assert_eq!(res.unwrap(), vk::Result::SUCCESS);
                }
            }
            (
                PRESENT_IDS.with(|v| v.borrow().clone()),
                WAITS.with(|w| w.borrow().clone()),
            )
        }

        /// Pacing: only real frames carry an id, increasing from 1, and each
        /// present waits for the previous real frame.
        #[test]
        fn pacing_ids_real_frames_and_waits_for_previous() {
            let (ids, waits) = run_paced(4, vk::Result::SUCCESS, 0);
            assert_eq!(ids, vec![0, 1, 0, 2, 0, 3, 0, 4]);
            assert_eq!(waits, vec![1, 2, 3]);
        }

        /// With several generated frames per real one, still only the real
        /// frames carry an id.
        #[test]
        fn pacing_ids_real_frames_only_x3() {
            let (ids, waits) = run_paced_outs(2, 3, vk::Result::SUCCESS, 0);
            assert_eq!(ids, vec![0, 0, 1, 0, 0, 2, 0, 0, 3]);
            assert_eq!(waits, vec![1, 2]);
        }

        /// Multiplier 1: `frames` app presents through a paced swapchain
        /// with pacing on, carrying the app's semaphore, image and pNext;
        /// returns the present ids and the waited ids.
        fn run_unframed(frames: u32, fail_present_at: usize) -> (Vec<u64>, Vec<u64>) {
            let mut dev = stub_dev();
            dev.pacing = true;
            dev.next.wait_for_present = Some(wait_for_present);
            let mut paced = PacedSwapchain::new(dev, vk::SwapchainKHR::from_raw(4));
            DECODE_PNEXT.with(|d| *d.borrow_mut() = true);
            FAIL_PRESENT_AT.with(|f| *f.borrow_mut() = fail_present_at);
            // an app pNext node the present id must be chained in front of
            let app_node = vk::PresentRegionsKHR::default();
            let swapchain = [vk::SwapchainKHR::from_raw(4)];
            let game = [vk::Semaphore::from_raw(GAME_SEM)];
            for f in 0..frames {
                EVS.with(|e| e.borrow_mut().clear());
                let image = [f % SWAP_IMAGES];
                let mut info = vk::PresentInfoKHR::default()
                    .wait_semaphores(&game)
                    .swapchains(&swapchain)
                    .image_indices(&image);
                info.p_next = (&raw const app_node).cast();
                let res = unsafe { paced.present(vk::Queue::from_raw(3), &info) };
                if fail_present_at == 0 {
                    assert_eq!(res, vk::Result::SUCCESS);
                    let ev = EVS.with(|e| e.borrow().clone());
                    assert_eq!(
                        ev,
                        vec![Ev::Present {
                            waits: vec![GAME_SEM],
                            image: image[0],
                            app_pnext: true,
                        }]
                    );
                }
                // the app's chain is untouched
                assert!(app_node.p_next.is_null());
                assert_eq!(info.p_next, (&raw const app_node).cast());
            }
            (
                PRESENT_IDS.with(|v| v.borrow().clone()),
                WAITS.with(|w| w.borrow().clone()),
            )
        }

        /// Multiplier 1: every app present carries an id and waits for the
        /// previous one, with no framegen work around it.
        #[test]
        fn unframed_present_paces_every_frame() {
            let (ids, waits) = run_unframed(4, 0);
            assert_eq!(ids, vec![1, 2, 3, 4]);
            assert_eq!(waits, vec![1, 2, 3]);
        }

        /// Multiplier 1: a failed present burns its id and is not waited for.
        #[test]
        fn unframed_failed_present_burns_its_id() {
            let (ids, waits) = run_unframed(4, 2);
            assert_eq!(ids, vec![1, 2, 3, 4]);
            assert_eq!(waits, vec![1, 3]);
        }

        /// Multiplier 1 with pacing off: the app's present info goes through
        /// as it is.
        #[test]
        fn unframed_present_without_pacing_passes_through() {
            let mut paced = PacedSwapchain::new(stub_dev(), vk::SwapchainKHR::from_raw(4));
            DECODE_PNEXT.with(|d| *d.borrow_mut() = true);
            let swapchain = [vk::SwapchainKHR::from_raw(4)];
            let image = [1];
            let info = vk::PresentInfoKHR::default()
                .swapchains(&swapchain)
                .image_indices(&image);
            let res = unsafe { paced.present(vk::Queue::from_raw(3), &info) };
            assert_eq!(res, vk::Result::SUCCESS);
            assert_eq!(PRESENT_IDS.with(|v| v.borrow().clone()), vec![0]);
            assert_eq!(
                EVS.with(|e| e.borrow().clone()),
                vec![Ev::Present {
                    waits: vec![],
                    image: 1,
                    app_pnext: false,
                }]
            );
            assert!(WAITS.with(|w| w.borrow().is_empty()));
        }

        /// A WSI that never reports presents turns pacing off after
        /// PACING_MAX_TIMEOUTS waits; the presents themselves still succeed.
        #[test]
        fn pacing_turns_off_after_consecutive_timeouts() {
            let (ids, waits) = run_paced(5, vk::Result::TIMEOUT, 0);
            assert_eq!(ids, vec![0, 1, 0, 2, 0, 3, 0, 4, 0, 0]);
            assert_eq!(waits, vec![1, 2, 3]);
        }

        /// A failed real present uses its id up: the next frame gets a
        /// higher one, and no wait ever targets the failed id.
        #[test]
        fn pacing_failed_present_burns_its_id() {
            // present calls: 1 gen, 2 real (id 1), 3 gen, 4 real (id 2, fails)
            let (ids, waits) = run_paced(4, vk::Result::SUCCESS, 4);
            assert_eq!(ids, vec![0, 1, 0, 2, 0, 3, 0, 4]);
            assert_eq!(waits, vec![1, 3]);
        }

        /// An export failure after the pre-copy fd exists must close that fd
        /// (no engine import ever happens) and must not advance the frame.
        #[test]
        fn present_error_path_closes_exported_fds() {
            let mut st = stub_state(1);
            FAIL_FD_AT.with(|f| *f.borrow_mut() = 2); // pre-copy export ok, render export fails
            let res = unsafe {
                st.present_with(
                    std::ptr::dangling(),
                    vk::Queue::from_raw(3),
                    &[],
                    0,
                    stub_engine,
                )
            };
            assert!(res.is_err());
            assert_eq!(
                EXPORTED.with(|e| *e.borrow()),
                1,
                "one semaphore fd was exported"
            );
            assert_eq!(
                open_marked(),
                0,
                "exported semaphore fd still open after error"
            );
            assert_eq!(st.frame_idx(), 0);
        }

        fn new_state() -> Result<Arc<Mutex<SwapState>>> {
            let images = (0..u64::from(SWAP_IMAGES))
                .map(|i| vk::Image::from_raw(0x9000 + i))
                .collect();
            unsafe {
                SwapState::new(
                    stub_dev(),
                    vk::SwapchainKHR::from_raw(4),
                    vk::Extent2D {
                        width: 8,
                        height: 8,
                    },
                    images,
                )
            }
        }

        /// A failed feed-image export must close the image fds already
        /// exported for this swapchain.
        #[test]
        fn new_export_failure_closes_earlier_image_fds() {
            FAIL_MEM_FD_AT.with(|f| *f.borrow_mut() = 2); // frame_0 ok, frame_1 fails
            let Err(e) = new_state() else {
                panic!("SwapState::new should have failed")
            };
            assert!(e.msg.starts_with("Failed to obtain sharing fd"), "{e}");
            assert_eq!(
                MEM_EXPORTED.with(|e| *e.borrow()),
                1,
                "one image fd was exported"
            );
            assert_eq!(open_marked(), 0, "exported image fd still open after error");
        }

        /// A failure after every export but before the engine import (here:
        /// no captured vkGetPhysicalDeviceProperties for the device uuid in
        /// unit tests) must close all of them.
        #[test]
        fn new_failure_before_engine_import_closes_all_image_fds() {
            let Err(e) = new_state() else {
                panic!("SwapState::new should have failed")
            };
            assert!(e.msg.contains("vkGetPhysicalDeviceProperties"), "{e}");
            assert_eq!(
                MEM_EXPORTED.with(|e| *e.borrow()),
                // the two feed images and one output per generated frame
                1 + layer::read().multiplier as usize,
                "every image fd was exported"
            );
            assert_eq!(open_marked(), 0, "exported image fd still open after error");
        }
    }

    #[test]
    fn pacing_off_issues_no_ids() {
        let mut p = Pacing::new(false);
        assert_eq!(p.next_id(), None);
    }

    #[test]
    fn pacing_waits_for_previous_real_frame() {
        let mut p = Pacing::new(true);
        assert_eq!(p.next_id(), Some(1));
        assert_eq!(p.presented(1), None, "first frame has nothing to wait for");
        assert_eq!(p.next_id(), Some(2));
        assert_eq!(p.presented(2), Some(1));
    }

    #[test]
    fn pacing_unpresented_id_is_not_reissued_nor_waited_for() {
        let mut p = Pacing::new(true);
        assert_eq!(p.next_id(), Some(1));
        assert_eq!(p.presented(1), None);
        assert_eq!(p.next_id(), Some(2), "its present fails: not presented");
        assert_eq!(p.next_id(), Some(3), "2 is used up");
        assert_eq!(p.presented(3), Some(1), "wait targets the last success");
    }

    #[test]
    fn pacing_timeouts_before_any_success_turn_it_off() {
        let mut p = Pacing::new(true);
        for _ in 0..PACING_MAX_TIMEOUTS - 1 {
            assert_eq!(p.waited(vk::Result::TIMEOUT), None);
        }
        assert!(p.enabled());
        assert!(p.waited(vk::Result::TIMEOUT).is_some());
        assert!(!p.enabled());
    }

    #[test]
    fn pacing_timeouts_after_a_success_never_turn_it_off() {
        let mut p = Pacing::new(true);
        for _ in 0..PACING_MAX_TIMEOUTS - 1 {
            assert_eq!(p.waited(vk::Result::TIMEOUT), None);
        }
        assert_eq!(p.waited(vk::Result::SUBOPTIMAL_KHR), None);
        for _ in 0..PACING_MAX_TIMEOUTS * 4 {
            assert_eq!(p.waited(vk::Result::TIMEOUT), None, "a hitch");
        }
        assert!(p.enabled());
        assert!(p.waited(vk::Result::ERROR_SURFACE_LOST_KHR).is_some());
        assert!(!p.enabled(), "errors still turn it off");
    }

    #[test]
    fn pacing_error_turns_it_off() {
        let mut p = Pacing::new(true);
        assert!(p.waited(vk::Result::ERROR_OUT_OF_DATE_KHR).is_some());
        assert_eq!(p.next_id(), None);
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
        let pass = PassInfo::new_with_outs(3);
        assert_eq!(pass.render_semaphores.len(), 3);
        assert_eq!(pass.acquire_semaphores.len(), 3);
        assert_eq!(pass.post_copy_bufs.len(), 3);
        assert_eq!(pass.post_copy_semaphores.len(), 3);
        assert_eq!(pass.prev_post_copy_semaphores.len(), 3);
        assert!(pass.render_semaphores[0].is_none());
        assert!(pass.pre_copy_buf.is_none());
        assert!(pass.pre_copy_semaphores[0].is_none());
    }

    #[test]
    fn slot_count_matches_reference() {
        assert_eq!(SLOT_COUNT, 8);
    }
}
