use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

use ash::vk;
use ash::vk::Handle as _;

use crate::fgi::core::commandpool::CommandPool;
use crate::fgi::core::fence::Fence;
use crate::fgi::core::semaphore::Semaphore;
use crate::fgi::core::{CommandBufferState, Handle, handle};
use crate::fgi::device::Device;
use crate::fgi::error::{Result, VulkanError};
use crate::fgi::forward::need;

/// Command buffer wrapper, C++-reference mirror, with the
/// Empty → Recording → Full → Submitted state machine shared mutably across
/// clones (Arc<AtomicU8>, mirroring the C++ shared_ptr<CommandBufferState>).
#[derive(Clone)]
pub struct CommandBuffer {
    posts: Arc<crate::fgi::forward::Posts>,
    state: Arc<AtomicU8>,
    command_buffer: Handle<vk::CommandBuffer>,
}

impl CommandBuffer {
    pub fn new(device: &Device, pool: &CommandPool) -> Result<Self> {
        let posts = device.posts();
        let allocate_command_buffers = need(
            posts,
            posts.allocate_command_buffers,
            "vkAllocateCommandBuffers",
        )?;
        let free_command_buffers = need(posts, posts.free_command_buffers, "vkFreeCommandBuffers")?;
        let dev = device.handle();
        let pool_handle = pool.handle();

        let alloc_info = vk::CommandBufferAllocateInfo {
            command_pool: pool_handle,
            level: vk::CommandBufferLevel::PRIMARY,
            command_buffer_count: 1,
            ..Default::default()
        };
        let mut command_buffer = vk::CommandBuffer::null();
        // invariant: fn pointer validated via need(); handle/pointer parameters are freshly created locals valid for the duration of this call.
        let res = unsafe { allocate_command_buffers(dev, &alloc_info, &mut command_buffer) };
        if res != vk::Result::SUCCESS || command_buffer.is_null() {
            return Err(VulkanError::new(res, "Unable to allocate command buffer"));
        }

        Ok(Self {
            posts: device.posts().clone(),
            state: Arc::new(AtomicU8::new(CommandBufferState::Empty.to_u8())),
            command_buffer: handle(command_buffer, move |cb: vk::CommandBuffer| {
                // invariant: `pool_handle` is the pool the buffer was
                // allocated from. Reality check: only the raw VkCommandPool
                // handle is captured here — NOT the pool's HandleBox (the
                // C++ `[pool = pool]` keep-alive capture was not ported) — so
                // the pool wrapper must outlive this free for
                // vkFreeCommandBuffers to see a valid pool.
                let mut local = cb;
                // invariant: fn pointer validated via need(); handle/pointer parameters are freshly created locals valid for the duration of this call.
                unsafe {
                    free_command_buffers(dev, pool_handle, 1, &mut local as *mut vk::CommandBuffer)
                };
            }),
        })
    }

    pub fn handle(&self) -> vk::CommandBuffer {
        // invariant: valid while any clone of this CommandBuffer is alive.
        unsafe { self.command_buffer.handle() }
    }

    pub fn posts(&self) -> &Arc<crate::fgi::forward::Posts> {
        &self.posts
    }

    pub fn state(&self) -> CommandBufferState {
        CommandBufferState::from_u8(self.state.load(Ordering::SeqCst))
    }

    fn set_state(&self, state: CommandBufferState) {
        self.state.store(state.to_u8(), Ordering::SeqCst);
    }

    pub fn begin(&mut self) -> Result<()> {
        if self.state() != CommandBufferState::Empty {
            return Err(VulkanError::new(
                vk::Result::ERROR_UNKNOWN,
                format!(
                    "Command buffer is not in Empty state (is {:?})",
                    self.state()
                ),
            ));
        }
        let begin_command_buffer = need(
            &self.posts,
            self.posts.begin_command_buffer,
            "vkBeginCommandBuffer",
        )?;
        // invariant: begin_info borrows no destroyed data; usage is
        // one-time-submit exactly as in the C++.
        let begin_info = vk::CommandBufferBeginInfo {
            flags: vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT,
            ..Default::default()
        };
        // invariant: fn pointer validated via need(); handle/pointer parameters are freshly created locals valid for the duration of this call.
        let res = unsafe { begin_command_buffer(self.handle(), &begin_info) };
        if res != vk::Result::SUCCESS {
            return Err(VulkanError::new(res, "Unable to begin command buffer"));
        }
        self.set_state(CommandBufferState::Recording);
        Ok(())
    }

    pub fn dispatch(&self, x: u32, y: u32, z: u32) -> Result<()> {
        if self.state() != CommandBufferState::Recording {
            return Err(VulkanError::new(
                vk::Result::ERROR_UNKNOWN,
                format!(
                    "Command buffer is not in Recording state (is {:?})",
                    self.state()
                ),
            ));
        }
        let cmd_dispatch = need(&self.posts, self.posts.cmd_dispatch, "vkCmdDispatch")?;
        // invariant: fn pointer validated via need(); handle/pointer parameters are freshly created locals valid for the duration of this call.
        unsafe { cmd_dispatch(self.handle(), x, y, z) };
        Ok(())
    }

    pub fn end(&mut self) -> Result<()> {
        if self.state() != CommandBufferState::Recording {
            return Err(VulkanError::new(
                vk::Result::ERROR_UNKNOWN,
                format!(
                    "Command buffer is not in Recording state (is {:?})",
                    self.state()
                ),
            ));
        }
        let end_command_buffer = need(
            &self.posts,
            self.posts.end_command_buffer,
            "vkEndCommandBuffer",
        )?;
        // invariant: fn pointer validated via need(); handle/pointer parameters are freshly created locals valid for the duration of this call.
        let res = unsafe { end_command_buffer(self.handle()) };
        if res != vk::Result::SUCCESS {
            return Err(VulkanError::new(res, "Unable to end command buffer"));
        }
        self.set_state(CommandBufferState::Full);
        Ok(())
    }

    /// Submit to `queue`, mirroring the C++ `submit` exactly: TOP_OF_PIPE for
    /// all wait stages, a `VkTimelineSemaphoreSubmitInfo` pNext when either
    /// values vector is present, and the queue submit fence (or null).
    pub fn submit(
        &mut self,
        queue: vk::Queue,
        fence: Option<&Fence>,
        wait_semaphores: &[&Semaphore],
        wait_semaphore_values: Option<&[u64]>,
        signal_semaphores: &[&Semaphore],
        signal_semaphore_values: Option<&[u64]>,
    ) -> Result<()> {
        if self.state() != CommandBufferState::Full {
            return Err(VulkanError::new(
                vk::Result::ERROR_UNKNOWN,
                format!(
                    "Command buffer is not in Full state (is {:?})",
                    self.state()
                ),
            ));
        }
        let queue_submit = need(&self.posts, self.posts.queue_submit, "vkQueueSubmit")?;
        let wait_handles: Vec<vk::Semaphore> = wait_semaphores.iter().map(|s| s.handle()).collect();
        let signal_handles: Vec<vk::Semaphore> =
            signal_semaphores.iter().map(|s| s.handle()).collect();
        let wait_stages = vec![vk::PipelineStageFlags::TOP_OF_PIPE; wait_handles.len()];

        let mut timeline_info = vk::TimelineSemaphoreSubmitInfo::default();
        if let Some(values) = wait_semaphore_values {
            timeline_info.wait_semaphore_value_count = values.len() as u32;
            timeline_info.p_wait_semaphore_values = values.as_ptr();
        }
        if let Some(values) = signal_semaphore_values {
            timeline_info.signal_semaphore_value_count = values.len() as u32;
            timeline_info.p_signal_semaphore_values = values.as_ptr();
        }

        let command_buffer = self.handle();
        // invariant: spans of handles/values/stages and the optionally chained
        // `timeline_info` are all borrows of locals that outlive the submit
        // call below.
        let mut submit_info = vk::SubmitInfo {
            wait_semaphore_count: wait_handles.len() as u32,
            p_wait_semaphores: wait_handles.as_ptr(),
            p_wait_dst_stage_mask: wait_stages.as_ptr(),
            command_buffer_count: 1,
            p_command_buffers: &command_buffer,
            signal_semaphore_count: signal_handles.len() as u32,
            p_signal_semaphores: signal_handles.as_ptr(),
            ..Default::default()
        };
        if wait_semaphore_values.is_some() || signal_semaphore_values.is_some() {
            submit_info.p_next = std::ptr::from_ref(&timeline_info).cast();
        }

        let fence_handle = fence.map_or(vk::Fence::null(), |f| f.handle());
        // invariant: fn pointer validated via need(); handle/pointer parameters are freshly created locals valid for the duration of this call.
        let res = unsafe { queue_submit(queue, 1, &submit_info, fence_handle) };
        if res != vk::Result::SUCCESS {
            return Err(VulkanError::new(res, "Unable to submit command buffer"));
        }
        self.set_state(CommandBufferState::Submitted);
        Ok(())
    }
}
