pub mod buffer;
pub mod commandbuffer;
pub mod commandpool;
pub mod descriptorpool;
pub mod descriptorset;
pub mod fence;
pub mod image;
pub mod pipeline;
pub mod sampler;
pub mod semaphore;
pub mod shadermodule;

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;

use ash::vk;

/// Handle ownership cell mirroring the C++ shared_ptr-with-deleter pattern:
/// the handle is destroyed exactly once when the last clone of the owning
/// wrapper is dropped, by the captured deleter closure.
pub struct HandleBox<T, F: FnMut(T)>(Option<T>, F);

impl<T, F: FnMut(T)> Drop for HandleBox<T, F> {
    fn drop(&mut self) {
        if let Some(h) = self.0.take() {
            (self.1)(h);
        }
    }
}

impl<T, F: FnMut(T)> HandleBox<T, F> {
    /// # Safety
    /// Read the owned handle. The slot only becomes empty during drop, which
    /// by construction (`Arc`) cannot race with any reader.
    pub unsafe fn handle(&self) -> T
    where
        T: Copy + Default,
    {
        // invariant: the returned handle is only meaningful while at least one
        // clone of the owning wrapper is alive; a taken slot means
        // use-after-drop of the wrapper, reported as a null handle instead
        // of relying on freed memory.
        self.0.unwrap_or_default()
    }
}

// Vulkan handles are plain copyable integers/pointers on all non-Windows
// platforms we target; binary handles are destroyed via the deleter closures
// above, so no manual lifetime bookkeeping is needed here. Deleters are
// `Send + Sync` so they can also carry keep-alive captures (e.g. an
// `Arc<HandleBox>` pool handle) across wrapper clones.
pub type Deleter<T> = Box<dyn FnMut(T) + Send + Sync>;

pub type Handle<T> = Arc<HandleBox<T, Deleter<T>>>;

pub fn handle<T: Copy + Default, F: FnMut(T) + Send + Sync + 'static>(
    value: T,
    deleter: F,
) -> Handle<T> {
    Arc::new(HandleBox(
        Some(value),
        Box::new(deleter) as Deleter<T>,
    ))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CommandBufferState {
    Invalid,
    Empty,
    Recording,
    Full,
    Submitted,
}

impl CommandBufferState {
    pub fn to_u8(self) -> u8 {
        match self {
            CommandBufferState::Invalid => 0,
            CommandBufferState::Empty => 1,
            CommandBufferState::Recording => 2,
            CommandBufferState::Full => 3,
            CommandBufferState::Submitted => 4,
        }
    }

    pub fn from_u8(raw: u8) -> Self {
        match raw {
            0 => CommandBufferState::Invalid,
            1 => CommandBufferState::Empty,
            2 => CommandBufferState::Recording,
            3 => CommandBufferState::Full,
            _ => CommandBufferState::Submitted,
        }
    }
}

/// Shared mutable command buffer state, mirroring the C++
/// shared_ptr<CommandBufferState>.
pub type SharedCommandBufferState = Arc<AtomicU8>;

pub use std::sync::atomic::AtomicU8;

/// Shared mutable image layout, mirroring the C++ shared_ptr<VkImageLayout>.
/// The dense engine relies on multiple clones observing layout changes.
pub fn image_layout_cell(initial: vk::ImageLayout) -> Arc<AtomicU32> {
    Arc::new(AtomicU32::new(initial.as_raw() as u32))
}

pub fn get_image_layout(cell: &Arc<AtomicU32>) -> vk::ImageLayout {
    vk::ImageLayout::from_raw(cell.load(Ordering::SeqCst) as i32)
}

pub fn set_image_layout(cell: &Arc<AtomicU32>, layout: vk::ImageLayout) {
    cell.store(layout.as_raw() as u32, Ordering::SeqCst);
}
