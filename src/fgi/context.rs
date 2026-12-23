// Parts ported from lsfg-vk (MIT);
// see THIRD-PARTY-NOTICES.md.

//! Engine context + public boundary, C++-reference mirror of the v3.1p
//! engine-entry state machine and the Context state
//! (8-slot render data, shader-chain creation, present routine).
//!
//! State machine parity: a process-global `Mutex<Option<EngineState>>`
//! replaces the C++ namespace-scope statics (`optional` instance/device,
//! `unordered_map<int32_t, Context>`). Drop order is protocol: the contexts
//! map drops first (frees command buffers allocated from our pool), then the
//! pools, then the device (vkDestroyDevice) and finally the instance
//! (vkDestroyInstance), exactly like the C++ `device.reset()` /
//! `instance.reset()` sequence.

use std::collections::HashMap;
use std::os::fd::{FromRawFd, IntoRawFd, OwnedFd, RawFd};
use std::sync::{Mutex, MutexGuard};

use ash::vk;

use crate::fgi::core::commandbuffer::CommandBuffer;
use crate::fgi::core::commandpool::CommandPool;
use crate::fgi::core::descriptorpool::DescriptorPool;
use crate::fgi::core::fence::Fence;
use crate::fgi::core::image::Image;
use crate::fgi::core::semaphore::Semaphore;
use crate::fgi::device::Device;
use crate::fgi::error::{Result, VulkanError};
use crate::fgi::forward::need;
use crate::fgi::instance::Instance;
#[cfg(feature = "lsfg")]
use crate::fgi::pass::alpha::Alpha;
#[cfg(feature = "lsfg")]
use crate::fgi::pass::beta::Beta;
#[cfg(feature = "lsfg")]
use crate::fgi::pass::delta::Delta;
#[cfg(feature = "lsfg")]
use crate::fgi::pass::gamma::Gamma;
#[cfg(feature = "lsfg")]
use crate::fgi::pass::generate::Generate;
#[cfg(feature = "lsfg")]
use crate::fgi::pass::mipmaps::Mipmaps;
use crate::fgi::pass::tiny::Tiny;
use crate::fgi::pass::{EngineCtx, unknown};
use crate::fgi::pool::resource::ResourcePool;
use crate::fgi::pool::shader::ShaderPool;

pub(crate) const NOT_INITIALIZED: &str = "framegen engine not initialized";

/// Which network generates the frames.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Model {
    /// The reference layer's shaders, translated from `Lossless.dll`; only
    /// in a build with the `lsfg` feature.
    #[cfg(feature = "lsfg")]
    Lsfg,
    /// The project's own network (`fgi::pass::tiny`, trained in `train/`).
    #[default]
    Tiny,
}

/// Port of the C++ `contexts.at(frameIdx % 8)` slot arithmetic (pure).
pub(crate) fn slot_of(frame_idx: u64) -> usize {
    (frame_idx % 8) as usize
}

/// Port of the C++ `std::rand()` context id: a monotonic cycle counter
/// 1..i32::MAX instead of the seeded PRNG (deliberate deviation, see
/// task-7 report). Pure.
pub(crate) fn next_id(cur: i32) -> i32 {
    if cur == i32::MAX { 1 } else { cur + 1 }
}

/// Per-slot render state, mirroring the C++ `RenderData` aggregate. The
/// entropy methods hold the exact C++ field order.
struct RenderData {
    in_semaphore: Option<Semaphore>,
    internal_semaphores: Vec<Semaphore>,
    out_semaphores: Vec<Semaphore>,
    completion_fences: Vec<Fence>,
    cmd_buffer1: Option<CommandBuffer>,
    cmd_buffers2: Vec<CommandBuffer>,
    should_wait: bool,
}

/// The reference layer's shader chain, in the C++ member order.
#[cfg(feature = "lsfg")]
pub struct Lsfg {
    mipmaps: Mipmaps,
    alpha: [Alpha; 7],
    beta: Beta,
    gamma: [Gamma; 7],
    delta: [Delta; 3],
    generate: Generate,
}

/// The passes a context runs: once per real frame (`cmdBuffer1`), then once
/// per generated frame (`cmdBuffers2`).
pub enum Chain {
    #[cfg(feature = "lsfg")]
    Lsfg(Box<Lsfg>),
    Tiny(Box<Tiny>),
}

impl Chain {
    /// The chain `ctx.model` selects, writing into `out_imgs` (one per
    /// generated frame, of the frames' extent, usable as storage images).
    /// For harnesses that drive the passes themselves and read the outputs
    /// back; contexts build theirs from the layer's fds.
    pub fn with_outputs(
        ctx: &EngineCtx<'_>,
        in_img_0: &Image,
        in_img_1: &Image,
        out_imgs: Vec<Image>,
    ) -> Result<Self> {
        Ok(match ctx.model {
            #[cfg(feature = "lsfg")]
            Model::Lsfg => Chain::Lsfg(Box::new(Lsfg::with_outputs(
                ctx, in_img_0, in_img_1, out_imgs,
            )?)),
            Model::Tiny => Chain::Tiny(Box::new(Tiny::with_outputs(
                ctx, in_img_0, in_img_1, out_imgs,
            )?)),
        })
    }

    /// The passes of one real frame (`cmdBuffer1`).
    pub fn dispatch_frame(&self, buf: &CommandBuffer, frame_idx: u64) -> Result<()> {
        match self {
            #[cfg(feature = "lsfg")]
            Chain::Lsfg(lsfg) => {
                lsfg.mipmaps.dispatch(buf, frame_idx)?;
                for i in 0..7 {
                    lsfg.alpha[6 - i].dispatch(buf, frame_idx)?;
                }
                lsfg.beta.dispatch(buf, frame_idx)
            }
            Chain::Tiny(tiny) => tiny.dispatch_frame(buf, frame_idx),
        }
    }

    /// The passes of generated frame `pass` (`cmdBuffers2`).
    pub fn dispatch_pass(&self, buf: &CommandBuffer, frame_idx: u64, pass: u64) -> Result<()> {
        match self {
            #[cfg(feature = "lsfg")]
            Chain::Lsfg(lsfg) => {
                for i in 0..7 {
                    lsfg.gamma[i].dispatch(buf, frame_idx, pass)?;
                    if i >= 4 {
                        lsfg.delta[i - 4].dispatch(buf, frame_idx, pass)?;
                    }
                }
                lsfg.generate.dispatch(buf, frame_idx, pass)
            }
            Chain::Tiny(tiny) => tiny.dispatch_pass(buf, frame_idx, pass),
        }
    }
}

#[allow(dead_code)] // in_img_0/1: ownership mirrors the C++ struct (inImg_0 is "next" when fc % 2 == 0; the imported handles must survive for the pipeline's sampled reads)
pub struct Context {
    in_img_0: Image,
    in_img_1: Image,
    frame_idx: u64,
    data: [RenderData; 8],
    chain: Chain,
}

/// The generated frames' images, one per generation index: imported from
/// `fds`, or plain allocations when there are none (headless engine use).
/// Fds not yet imported close when `fds` drops.
fn output_images(
    ctx: &EngineCtx<'_>,
    extent: vk::Extent2D,
    format: vk::Format,
    fds: Vec<OwnedFd>,
) -> Result<Vec<Image>> {
    let headless = fds.is_empty();
    let mut fds = fds.into_iter();
    (0..ctx.generation_count)
        .map(|i| {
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
            Image::from_fd(
                &ctx.device,
                extent,
                format,
                vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED,
                vk::ImageAspectFlags::COLOR,
                fd,
            )
        })
        .collect()
}

#[cfg(feature = "lsfg")]
impl Lsfg {
    /// The shader chains, in the exact C++ creation order.
    fn with_outputs(
        ctx: &EngineCtx<'_>,
        in_img_0: &Image,
        in_img_1: &Image,
        out_imgs: Vec<Image>,
    ) -> Result<Self> {
        let mipmaps = Mipmaps::new(ctx, in_img_0.clone(), in_img_1.clone())?;
        let mut alpha_vec: Vec<Alpha> = Vec::with_capacity(7);
        for i in 0..7 {
            alpha_vec.push(Alpha::new(ctx, mipmaps.get_out_images()[i].clone())?);
        }
        let beta = Beta::new(ctx, alpha_vec[0].get_out_images().clone())?;
        let mut gamma_vec: Vec<Gamma> = Vec::with_capacity(7);
        let mut delta_vec: Vec<Delta> = Vec::with_capacity(3);
        for i in 0..7usize {
            gamma_vec.push(Gamma::new(
                ctx,
                alpha_vec[6 - i].get_out_images().clone(),
                beta.get_out_images()[std::cmp::min(6 - i, 5)].clone(),
                (i != 0).then(|| gamma_vec[i - 1].get_out_image().clone()),
            )?);
            if i < 4 {
                continue;
            }
            delta_vec.push(Delta::new(
                ctx,
                alpha_vec[6 - i].get_out_images().clone(),
                beta.get_out_images()[6 - i].clone(),
                (i != 4).then(|| gamma_vec[i - 1].get_out_image().clone()),
                (i != 4).then(|| delta_vec[i - 5].get_out_images().0.clone()),
                (i != 4).then(|| delta_vec[i - 5].get_out_images().1.clone()),
            )?);
        }
        let generate = Generate::with_outputs(
            ctx,
            in_img_0.clone(),
            in_img_1.clone(),
            gamma_vec[6].get_out_image().clone(),
            delta_vec[2].get_out_images().0.clone(),
            delta_vec[2].get_out_images().1.clone(),
            out_imgs,
        )?;

        Ok(Self {
            mipmaps,
            alpha: alpha_vec
                .try_into()
                .ok()
                .ok_or_else(|| unknown("alpha array"))?,
            beta,
            gamma: gamma_vec
                .try_into()
                .ok()
                .ok_or_else(|| unknown("gamma array"))?,
            delta: delta_vec
                .try_into()
                .ok()
                .ok_or_else(|| unknown("delta array"))?,
            generate,
        })
    }
}

impl Context {
    /// Port of the v3.1p `Context` ctor verbatim:
    /// import inImg_0/inImg_1 (fd images, STORAGE|SAMPLED, COLOR aspect),
    /// size the 8 render-data slots for `generationCount`, import the
    /// generated frames' images (`output_images`, created before the chain's
    /// passes), then build the shader chain `ctx.model` selects: for `Lsfg`
    /// mipmaps -> alpha -> beta -> gamma/delta -> generate in the exact C++
    /// creation order.
    pub(crate) fn new(
        ctx: &EngineCtx<'_>,
        in0: Option<OwnedFd>,
        in1: Option<OwnedFd>,
        out_n: Vec<OwnedFd>,
        extent: vk::Extent2D,
        format: vk::Format,
    ) -> Result<Self> {
        crate::log_debug!(
            "fgi: context ctor (extent={{w:{}, h:{}}}, format={:?}, outs={})",
            extent.width,
            extent.height,
            format,
            out_n.len()
        );

        // import input images (fd contract: `None` selects a plain
        // allocation exactly like the C++ ctor delegating to Core::Image;
        // any fd not yet imported when an error returns is closed on drop)
        let in_img_0 = Image::from_fd(
            &ctx.device,
            extent,
            format,
            vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED,
            vk::ImageAspectFlags::COLOR,
            in0,
        )?;
        let in_img_1 = Image::from_fd(
            &ctx.device,
            extent,
            format,
            vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED,
            vk::ImageAspectFlags::COLOR,
            in1,
        )?;

        // prepare render data (C++ resize loop over the 8 slots; the C++
        // default-constructs the per-gen objects, we create them eagerly so
        // the slots are always fully shell-primed)
        let mut slots: Vec<RenderData> = Vec::with_capacity(8);
        for _ in 0..8 {
            slots.push(RenderData {
                in_semaphore: None,
                internal_semaphores: (0..ctx.generation_count)
                    .map(|_| Semaphore::new(&ctx.device, None))
                    .collect::<Result<Vec<_>>>()?,
                out_semaphores: (0..ctx.generation_count)
                    .map(|_| Semaphore::new(&ctx.device, None))
                    .collect::<Result<Vec<_>>>()?,
                completion_fences: (0..ctx.generation_count)
                    .map(|_| Fence::new(&ctx.device))
                    .collect::<Result<Vec<_>>>()?,
                cmd_buffer1: None,
                cmd_buffers2: (0..ctx.generation_count)
                    .map(|_| CommandBuffer::new(&ctx.device, &ctx.command_pool))
                    .collect::<Result<Vec<_>>>()?,
                should_wait: false,
            });
        }
        let data: [RenderData; 8] = slots
            .try_into()
            .ok()
            .ok_or_else(|| unknown("render data slots"))?;

        let out_imgs = output_images(ctx, extent, format, out_n)?;
        let chain = Chain::with_outputs(ctx, &in_img_0, &in_img_1, out_imgs)?;

        crate::log_debug!("fgi: context ctor complete (shader chain wired)");

        Ok(Self {
            in_img_0,
            in_img_1,
            frame_idx: 0,
            data,
            chain,
        })
    }

    /// Port of the v3.1p `Context::present` verbatim: (3) wait previous-slot
    /// fences -> (1) cmdBuffer1 (`Lsfg`: mipmaps/alpha/beta, `Tiny`: the new
    /// frame's features and static map; in-semaphore wait, internal-semaphore
    /// signals) -> (2)
    /// per-pass cmdBuffers2 (`Lsfg`: gamma/delta/generate, `Tiny`: blocks and
    /// blend; internal-sem wait, out-sem + completion-fence signals). In-sem
    /// below the `-1` sentinel clears the wait/signal lists exactly like the
    /// C++.
    #[allow(clippy::too_many_lines)]
    pub(crate) fn present(
        &mut self,
        ctx: &EngineCtx<'_>,
        in_gold: &mut FdClaim,
        out_gold: &mut [FdClaim],
    ) -> Result<()> {
        let frame_idx = self.frame_idx;
        let data = &mut self.data[slot_of(frame_idx)];
        let has_in = in_gold.is_some();

        // 3. wait for completion of previous frame in this slot
        if data.should_wait {
            for fence in &data.completion_fences {
                if !fence.wait(&ctx.device, u64::MAX)? {
                    return Err(VulkanError::new(
                        vk::Result::TIMEOUT,
                        "Fence wait timed out",
                    ));
                }
            }
        }
        data.should_wait = true;

        // 1. create mipmaps and process input image
        if has_in {
            data.in_semaphore = Some(Semaphore::from_fd(&ctx.device, in_gold.take_raw())?);
        }
        if data.internal_semaphores.len() != ctx.generation_count as usize {
            return Err(unknown("internal semaphore slot count mismatch"));
        }
        for slot in &mut data.internal_semaphores {
            *slot = Semaphore::new(&ctx.device, None)?;
        }

        let mut cmd1 = CommandBuffer::new(&ctx.device, &ctx.command_pool)?;
        cmd1.begin()?;

        self.chain.dispatch_frame(&cmd1, frame_idx)?;

        cmd1.end()?;
        let waits: Vec<&Semaphore> = if has_in {
            match &data.in_semaphore {
                Some(sem) => vec![sem],
                None => return Err(unknown("input semaphore missing")),
            }
        } else {
            Vec::new()
        };
        let cmd1_signals: Vec<&Semaphore> = data.internal_semaphores.iter().collect();
        cmd1.submit(
            ctx.device.get_compute_queue(),
            None,
            &waits,
            None,
            &cmd1_signals,
            None,
        )?;
        data.cmd_buffer1 = Some(cmd1);

        // 2. generate the intermediary frames (one cmdBuffer2 per pass),
        // gamma then delta (from i = 4) interleaved per the C++ loop body
        if has_in && !out_gold.is_empty() && out_gold.len() < ctx.generation_count as usize {
            crate::log_error!(
                "fgi: present: engine out-semaphore list too short: {} of {}",
                out_gold.len(),
                ctx.generation_count
            );
        }
        for pass in 0..ctx.generation_count as usize {
            if has_in {
                let fd = out_gold.get_mut(pass).map_or(-1, FdClaim::take_raw);
                data.out_semaphores[pass] = Semaphore::from_fd(&ctx.device, fd)?;
            }
            let completion_fence = Fence::new(&ctx.device)?;
            data.completion_fences[pass] = completion_fence.clone();

            let mut buf2 = CommandBuffer::new(&ctx.device, &ctx.command_pool)?;
            buf2.begin()?;

            self.chain.dispatch_pass(&buf2, frame_idx, pass as u64)?;

            buf2.end()?;
            let signals: Vec<&Semaphore> = if has_in {
                vec![&data.out_semaphores[pass]]
            } else {
                Vec::new()
            };
            let pass_waits: Vec<&Semaphore> = vec![&data.internal_semaphores[pass]];
            buf2.submit(
                ctx.device.get_compute_queue(),
                Some(&completion_fence),
                &pass_waits,
                None,
                &signals,
                None,
            )?;
            data.cmd_buffers2[pass] = buf2;
        }

        self.frame_idx = frame_idx + 1;
        Ok(())
    }
}

/// The C++ `Vulkan` aggregate + `contexts` map engine state. Field order is
/// drop-order protocol: contexts first (their command buffers free against
/// our command pool), then pools/shaders/resources, then the device
/// (vkDestroyDevice via its Handle deleter) and the instance last
/// (vkDestroyInstance) — mirroring `device.reset(); instance.reset()`.
struct EngineState {
    contexts: HashMap<i32, Context>,
    command_pool: CommandPool,
    descriptor_pool: DescriptorPool,
    shaders: ShaderPool,
    resources: ResourcePool,
    device: Device,
    #[allow(dead_code)]
    // instance: kept alive for drop-order protocol (vkDestroyDevice must precede vkDestroyInstance) and future identity queries
    instance: Instance,
    generation_count: u64,
    flow_scale: f32,
    is_hdr: bool,
    model: Model,
    next_id: i32,
    // keeps libvulkan mapped for the engine lifetime: every dispatch pointer
    // above was resolved through this loader; dropping it dlcloses the
    // library when no other user holds it (standalone harnesses, benches)
    _entry: ash::Entry,
}

impl EngineState {
    fn ctx(&self) -> EngineCtx<'_> {
        EngineCtx {
            device: self.device.clone(),
            command_pool: self.command_pool.clone(),
            descriptor_pool: self.descriptor_pool.clone(),
            generation_count: self.generation_count,
            flow_scale: self.flow_scale,
            is_hdr: self.is_hdr,
            model: self.model,
            shaders: &self.shaders,
            resources: &self.resources,
        }
    }
}

static ENGINE: Mutex<Option<EngineState>> = Mutex::new(None);

fn engine_lock() -> Result<MutexGuard<'static, Option<EngineState>>> {
    ENGINE.lock().map_err(|e| {
        VulkanError::new(
            vk::Result::ERROR_UNKNOWN,
            format!("engine mutex poisoned: {e}"),
        )
    })
}

/// vkDeviceWaitIdle through the resolved device-level dispatch table (the
/// C++ calls the global directly; we must proxy through Posts).
fn device_wait_idle(device: &Device) -> Result<()> {
    let wait_idle = need(
        device.posts(),
        device.posts().device_wait_idle,
        "vkDeviceWaitIdle",
    )?;
    // invariant: fn pointer validated via need(); `device.handle()` is valid
    // while the Device wrapper is alive.
    crate::log_trace!("fgi: unsafe entry: vkDeviceWaitIdle({:p})", device.handle());
    let res = unsafe { wait_idle(device.handle()) };
    if res != vk::Result::SUCCESS {
        return Err(VulkanError::new(res, "Unable to wait for device idle"));
    }
    Ok(())
}

/// Build the engine state without touching the global; the `Mutex` entry is
/// only assigned on full success, so a failure leaves no state change and no
/// submission (engine-side, like the C++ throwing before assigning).
fn build_state(
    device_uuid: u64,
    hdr: bool,
    flow_scale: f32,
    generation_count: u64,
    model: Model,
) -> Result<EngineState> {
    // Serves the same role as the reference's volkInitialize: dlopen the
    // Vulkan loader and grab the instance proc addr used to create our
    // private engine instance.
    crate::log_debug!("fgi: unsafe entry: ash::Entry::load (dlopen libvulkan chain)");
    let entry = unsafe { ash::Entry::load() }.map_err(|e| {
        VulkanError::new(
            vk::Result::ERROR_INITIALIZATION_FAILED,
            format!("Unable to load Vulkan loader: {e}"),
        )
    })?;
    // the instance and device may load this layer (requested through the
    // environment): keep its hooks out for their whole creation, since the
    // device's function pointers are resolved here
    let _guard = crate::hooks::EngineInstanceGuard::enter();
    let instance = Instance::new(entry.static_fn().get_instance_proc_addr)?;
    let device = Device::new(instance.clone(), device_uuid)?;
    let command_pool = CommandPool::new(&device)?;
    let descriptor_pool = DescriptorPool::new(&device)?;
    let flow_scale = match model {
        #[cfg(feature = "lsfg")]
        Model::Lsfg => flow_scale,
        Model::Tiny => {
            let snapped = crate::fgi::pass::tiny::snap_flow_scale(flow_scale);
            crate::log_info!(
                "fgi: tiny flow scale {} (configured {})",
                1.0 / snapped,
                1.0 / flow_scale
            );
            snapped
        }
    };
    let resources = ResourcePool::new(hdr, flow_scale);
    let shaders = ShaderPool::new();

    Ok(EngineState {
        contexts: HashMap::new(),
        command_pool,
        descriptor_pool,
        shaders,
        resources,
        device,
        instance,
        generation_count,
        flow_scale,
        is_hdr: hdr,
        model,
        next_id: 1,
        _entry: entry,
    })
}

/// Initialize the engine (v3.1p engine `initialize`): idempotent when
/// already initialized, exactly like the C++ `has_value()` mutex/static
/// check. Creates a private Vulkan instance + the device selected by
/// `(vendorID, deviceID)`-derived uuid, one command pool, one descriptor
/// pool, and the shared shader/resource pools. `model` picks the network
/// every context of this engine runs.
///
/// # Safety
/// Safe to call from arbitrary single-threaded layer code, but must not run
/// concurrently on two threads: the global state machine is only guarded by
/// the mutex after this call establishes it (same contract as the C++
/// unsynchronized statics). Requires a loadable Vulkan loader (libvulkan).
pub unsafe fn initialize(
    device_uuid: u64,
    hdr: bool,
    flow_scale: f32,
    generation_count: u64,
    model: Model,
) -> Result<()> {
    crate::log_debug!(
        "fgi: initialize(uuid={device_uuid:#x}, hdr={hdr}, flow_scale={flow_scale}, gen={generation_count}, model={model:?})"
    );
    let mut engine = engine_lock()?;
    if engine.is_some() {
        crate::log_debug!("fgi: initialize: already initialized, no-op");
        return Ok(());
    }

    match build_state(device_uuid, hdr, flow_scale, generation_count, model) {
        Ok(state) => {
            *engine = Some(state);
            crate::log_info!("fgi: initialized");
            Ok(())
        }
        Err(e) => {
            crate::log_error!("fgi: initialize failed, no state change: {e}");
            Err(e)
        }
    }
}

/// Create a fresh context (v3.1p `createContext`): imports the input fds,
/// builds the shader chain, and registers the context under a generated id.
/// Takes ownership of every fd: imported ones pass to the driver, the rest
/// are closed on any error. `None` / no outputs selects plain allocations
/// (headless engine use, the C++ `-1` sentinel).
pub fn create_context(
    in0: Option<OwnedFd>,
    in1: Option<OwnedFd>,
    out: Vec<OwnedFd>,
    extent: vk::Extent2D,
    format: vk::Format,
) -> Result<i32> {
    crate::log_debug!(
        "fgi: create_context(extent={{w:{}, h:{}}}, format={:?}, outs={})",
        extent.width,
        extent.height,
        format,
        out.len()
    );
    let mut engine = engine_lock()?;
    let Some(state) = engine.as_mut() else {
        return Err(VulkanError::new(
            vk::Result::ERROR_INITIALIZATION_FAILED,
            NOT_INITIALIZED,
        ));
    };

    let id = state.next_id;
    state.next_id = next_id(id);

    // borrow-puzzle cut: the ctx aggregate borrows the engine fields inside
    // this scope only; the assembled Context has no engine borrows, so the
    // map insert afterwards is clean.
    let context = {
        let ctxv = state.ctx();
        Context::new(&ctxv, in0, in1, out, extent, format)?
    };
    // The C++ uses unordered_map::emplace (keeps an existing entry on id
    // collision); ids cycle 1..i32::MAX so a collision cannot recur before
    // 2^31 creations — plain insert is equivalent there.
    state.contexts.insert(id, context);
    crate::log_debug!("fgi: create_context -> id {id}");
    Ok(id)
}

/// Exact-once fd ownership for the exported fds handed across the present
/// boundary. A claimed fd is surrendered to the engine import
/// (`Semaphore::from_fd`) at most once — the driver consumes it on a
/// successful import and `from_fd` closes it itself on a failed import —
/// while any fd never reached by an import (pre-import rejections: engine
/// not initialized, context missing, fence timeout, submission setup
/// failures) is closed exactly once by the drop at the end of the present
/// boundary instead of leaking.
pub struct FdClaim(Option<OwnedFd>);

impl FdClaim {
    /// Adopt `fd` for exactly-once closing.
    ///
    /// # Safety
    /// `fd` must be a valid, still-open exported descriptor still owned by
    /// the caller that was never handed to a Vulkan fd import.
    pub(crate) unsafe fn claim(fd: RawFd) -> Self {
        if fd == -1 {
            Self(None)
        } else {
            // invariant: exactly one OwnedFd claims the fd; surrender to the
            // import happens at most once via `take_raw`, so no double close.
            Self(Some(unsafe { OwnedFd::from_raw_fd(fd) }))
        }
    }

    /// No fd: the `-1` sentinel (present without input/output semaphores).
    pub const fn none() -> Self {
        Self(None)
    }

    pub(crate) const fn is_some(&self) -> bool {
        self.0.is_some()
    }

    /// Surrender the fd to the engine import path (`from_fd` owns its
    /// disposal on both import outcomes); -1 when nothing was claimed.
    pub(crate) fn take_raw(&mut self) -> RawFd {
        match self.0.take() {
            Some(owned) => owned.into_raw_fd(),
            None => -1,
        }
    }
}

/// Present a context (v3.1p `presentContext`): run the frame-generation
/// submissions for one frame. `in_sem`/`out_sem` are the opaque fd
/// semaphores crossing into/out of the layer; the C++ int `-1` sentinel
/// semantics are preserved (`-1` = absent).
pub fn present_context(id: i32, in_sem: &mut FdClaim, out_sem: &mut [FdClaim]) -> Result<()> {
    crate::log_trace!("fgi: present_context(id={id}, outs={})", out_sem.len());
    // Claims arrive from the swapctx call site (fd hygiene lives in
    // `FdClaim`'s exactly-once contract); no re-claiming at this boundary.
    let mut engine = engine_lock()?;
    let Some(state) = engine.as_mut() else {
        return Err(VulkanError::new(
            vk::Result::ERROR_INITIALIZATION_FAILED,
            NOT_INITIALIZED,
        ));
    };

    // Borrow-split: bind the shared aggregate fields (immutable) and the
    // contexts map (mutable) on disjoint paths, then present.
    let ctxv = {
        let EngineState {
            device,
            command_pool,
            descriptor_pool,
            generation_count,
            flow_scale,
            is_hdr,
            model,
            shaders,
            resources,
            ..
        } = state;
        EngineCtx {
            device: device.clone(),
            command_pool: command_pool.clone(),
            descriptor_pool: descriptor_pool.clone(),
            generation_count: *generation_count,
            flow_scale: *flow_scale,
            is_hdr: *is_hdr,
            model: *model,
            shaders,
            resources,
        }
    };
    let Some(context) = state.contexts.get_mut(&id) else {
        return Err(VulkanError::new(
            vk::Result::ERROR_UNKNOWN,
            "Context not found",
        ));
    };
    context.present(&ctxv, in_sem, out_sem)
}

/// Delete a context (v3.1p `deleteContext`): device wait idle (drain all
/// context submissions) then erase; a missing id is `ERROR_DEVICE_LOST`
/// exactly like the C++.
pub fn delete_context(id: i32) -> Result<()> {
    crate::log_debug!("fgi: delete_context(id={id})");
    let mut engine = engine_lock()?;
    let Some(state) = engine.as_mut() else {
        return Err(VulkanError::new(
            vk::Result::ERROR_INITIALIZATION_FAILED,
            NOT_INITIALIZED,
        ));
    };

    if !state.contexts.contains_key(&id) {
        return Err(VulkanError::new(
            vk::Result::ERROR_DEVICE_LOST,
            "No such context",
        ));
    }
    device_wait_idle(&state.device)?;
    state.contexts.remove(&id);
    Ok(())
}

/// Block until the engine device is idle (benchmark/teardown helper).
pub fn wait_idle() -> Result<()> {
    let engine = engine_lock()?;
    let Some(state) = engine.as_ref() else {
        return Err(VulkanError::new(
            vk::Result::ERROR_INITIALIZATION_FAILED,
            NOT_INITIALIZED,
        ));
    };
    device_wait_idle(&state.device)
}

/// Deinitialize the engine (v3.1p `finalize`): device wait idle, then drop
/// contexts/device/instance together (no-op when never initialized).
pub fn finalize() {
    let mut engine = match engine_lock() {
        Ok(guard) => guard,
        Err(e) => {
            crate::log_error!("fgi: finalize: {e}");
            return;
        }
    };
    if engine.is_none() {
        return;
    }
    if let Err(e) = device_wait_idle(&engine.as_ref().expect("checked above").device) {
        crate::log_error!("fgi: finalize: {e}; dropping engine state anyway");
    }
    *engine = None;
    crate::log_info!("fgi: finalized");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slot_scales_mod_8() {
        assert_eq!(slot_of(0), 0);
        assert_eq!(slot_of(7), 7);
        assert_eq!(slot_of(8), 0);
        for f in 0..64u64 {
            assert_eq!((slot_of(f) as u64) % 8, f % 8);
        }
    }

    #[test]
    fn slot_cycles_like_cxx_at() {
        // C++ data.at(frameIdx % 8) with a monotonically increasing
        // frameIdx: slots walk 0,1,...,7,0,1,...
        let mut expected = 0usize;
        for f in 0..24u64 {
            assert_eq!(slot_of(f), expected);
            expected = (expected + 1) % 8;
        }
    }

    #[test]
    fn next_id_cycles_to_one() {
        assert_eq!(next_id(1), 2);
        assert_eq!(next_id(i32::MAX - 1), i32::MAX);
        assert_eq!(next_id(i32::MAX), 1);
    }
}
