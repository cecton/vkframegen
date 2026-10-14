use std::ffi::c_void;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};

use ash::vk;
use ash::vk::Handle as _;

use crate::fgi::core::{handle, Deleter, Handle};
use crate::fgi::device::Device;
use crate::fgi::error::{Result, VulkanError};
use crate::fgi::forward::need;

/// Vulkan semaphore wrapper mirroring `LSFG::Core::Semaphore`: plain or
/// timeline (through `VkSemaphoreTypeCreateInfo`) creation plus an opaque-fd
/// import constructor.
#[derive(Clone)]
pub struct Semaphore {
    semaphore: Handle<vk::Semaphore>,
    is_timeline: bool,
}

impl Semaphore {
    /// Create a semaphore; a `Some(initial)` value creates a timeline
    /// semaphore, exactly mirroring the C++
    /// `Semaphore(device, std::optional<uint32_t> initial)` overloads folded
    /// into `new_t`/`new` for clarity.
    pub fn new(device: &Device, initial: Option<u32>) -> Result<Self> {
        let posts = device.posts();
        let create_semaphore = need(posts, posts.create_semaphore, "vkCreateSemaphore")?;
        let destroy_semaphore = need(posts, posts.destroy_semaphore, "vkDestroySemaphore")?;
        let dev = device.handle();

        let mut type_info = vk::SemaphoreTypeCreateInfo {
            semaphore_type: vk::SemaphoreType::TIMELINE,
            initial_value: u64::from(initial.unwrap_or(0)),
            ..Default::default()
        };
        let create_info = vk::SemaphoreCreateInfo {
            p_next: if initial.is_some() {
                (&mut type_info as *mut vk::SemaphoreTypeCreateInfo).cast()
            } else {
                std::ptr::null()
            },
            ..Default::default()
        };

        let mut semaphore = vk::Semaphore::null();
        // invariant: fn pointer validated via need(); handle/pointer parameters are freshly created locals valid for the duration of this call.
        let res = unsafe { create_semaphore(dev, &create_info, std::ptr::null(), &mut semaphore) };
        if res != vk::Result::SUCCESS || semaphore.is_null() {
            return Err(VulkanError::new(res, "Unable to create semaphore"));
        }

        Ok(Self {
            semaphore: handle(semaphore, move |s: vk::Semaphore| {
                // invariant: `dev` is the device the semaphore was created on;
                // the deleter only runs on the last owning clone drop.
                unsafe { destroy_semaphore(dev, s, std::ptr::null()) };
            }),
            is_timeline: initial.is_some(),
        })
    }

    /// Timeline semaphore with an initial value (C++ timeline overload).
    pub fn new_t(device: &Device, initial: u32) -> Result<Self> {
        Self::new(device, Some(initial))
    }

    /// Import a semaphore from an opaque fd, mirroring the second C++
    /// constructor: an exported semaphore is created, then the fd is imported
    /// via `vkImportSemaphoreFdKHR`.
    ///
    /// fd contract: the import consumes/closes the fd on success; on failure
    /// the driver does not close it, so we close it ourselves.
    pub fn from_fd(device: &Device, fd: RawFd) -> Result<Self> {
        let posts = device.posts();
        let create_semaphore = need(posts, posts.create_semaphore, "vkCreateSemaphore")?;
        let destroy_semaphore = need(posts, posts.destroy_semaphore, "vkDestroySemaphore")?;
        let import_semaphore_fd = need(
            posts,
            posts.import_semaphore_fd_khr,
            "vkImportSemaphoreFdKHR",
        )?;
        let dev = device.handle();

        let export_info = vk::ExportSemaphoreCreateInfo {
            handle_types: vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_FD,
            ..Default::default()
        };
        let create_info = vk::SemaphoreCreateInfo {
            p_next: (&export_info as *const vk::ExportSemaphoreCreateInfo).cast(),
            ..Default::default()
        };

        let mut semaphore = vk::Semaphore::null();
        // invariant: fn pointer validated via need(); handle/pointer parameters are freshly created locals valid for the duration of this call.
        let res = unsafe { create_semaphore(dev, &create_info, std::ptr::null(), &mut semaphore) };
        if res != vk::Result::SUCCESS || semaphore.is_null() {
            return Err(VulkanError::new(res, "Unable to create semaphore"));
        }

        // invariant: exactly-one-close — the fd wraps in an OwnedFd so that a
        // failed import closes it exactly once from Rust; success forgets the
        // claim (the driver closed it during import).
        let owned: Option<OwnedFd> = if fd != -1 {
            // invariant: fn pointer validated via need(); handle/pointer parameters are freshly created locals valid for the duration of this call.
            unsafe { Some(OwnedFd::from_raw_fd(fd)) }
        } else {
            None
        };
        let import_info = vk::ImportSemaphoreFdInfoKHR {
            semaphore,
            handle_type: vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_FD,
            fd: owned.as_ref().map_or(-1, OwnedFd::as_raw_fd),
            ..Default::default()
        };
        // invariant: fn pointer validated via need(); handle/pointer parameters are freshly created locals valid for the duration of this call.
        let res = unsafe { import_semaphore_fd(dev, &import_info) };
        if res != vk::Result::SUCCESS {
            drop(owned);
            // invariant: fn pointer validated via need(); handle/pointer parameters are freshly created locals valid for the duration of this call.
            unsafe { destroy_semaphore(dev, semaphore, std::ptr::null()) };
            return Err(VulkanError::new(res, "Unable to import semaphore from fd"));
        }
        std::mem::forget(owned);

        Ok(Self {
            semaphore: handle(semaphore, move |s: vk::Semaphore| {
                // invariant: fn pointer validated via need(); handle/pointer parameters are freshly created locals valid for the duration of this call.
                unsafe { destroy_semaphore(dev, s, std::ptr::null()) };
            }),
            is_timeline: false,
        })
    }

    pub fn handle(&self) -> vk::Semaphore {
        // invariant: valid while any clone of this Semaphore is alive.
        unsafe { self.semaphore.handle() }
    }

    pub const fn is_timeline(&self) -> bool {
        self.is_timeline
    }

    /// Signal the timeline semaphore to a value (C++ `signal`).
    ///
    /// # Errors
    /// Returns the C++ `std::logic_error` case (non-timeline semaphore) as a
    /// `VulkanError` with `ERROR_UNKNOWN` plus a clear message, and Vulkan
    /// failures verbatim.
    pub fn signal(&self, device: &Device, value: u64) -> Result<()> {
        if !self.is_timeline {
            return Err(VulkanError::new(
                vk::Result::ERROR_UNKNOWN,
                "Invalid timeline semaphore: not a timeline semaphore",
            ));
        }
        let signal_semaphore = need(
            device.posts(),
            device.posts().signal_semaphore,
            "vkSignalSemaphore",
        )?;
        let signal_info = vk::SemaphoreSignalInfo {
            semaphore: self.handle(),
            value,
            ..Default::default()
        };
        // invariant: fn pointer validated via need(); handle/pointer parameters are freshly created locals valid for the duration of this call.
        let res = unsafe { signal_semaphore(device.handle(), &signal_info) };
        if res != vk::Result::SUCCESS {
            return Err(VulkanError::new(res, "Unable to signal semaphore"));
        }
        Ok(())
    }

    /// Wait for the timeline semaphore to reach a value (C++ `wait`).
    /// Returns `Ok(false)` on `VK_TIMEOUT`.
    ///
    /// # Errors
    /// Non-timeline semaphores produce the logic-error equivalent; other
    /// failures propagate verbatim.
    pub fn wait(&self, device: &Device, value: u64, timeout: u64) -> Result<bool> {
        if !self.is_timeline {
            return Err(VulkanError::new(
                vk::Result::ERROR_UNKNOWN,
                "Invalid timeline semaphore: not a timeline semaphore",
            ));
        }
        let wait_semaphores = need(
            device.posts(),
            device.posts().wait_semaphores,
            "vkWaitSemaphores",
        )?;
        let mut semaphore = self.handle();
        let wait_info = vk::SemaphoreWaitInfo {
            semaphore_count: 1,
            p_semaphores: (&mut semaphore) as *mut vk::Semaphore,
            p_values: &value as *const u64,
            ..Default::default()
        };
        // invariant: fn pointer validated via need(); handle/pointer parameters are freshly created locals valid for the duration of this call.
        let res = unsafe { wait_semaphores(device.handle(), &wait_info, timeout) };
        if res != vk::Result::SUCCESS && res != vk::Result::TIMEOUT {
            return Err(VulkanError::new(res, "Unable to wait for semaphore"));
        }
        Ok(res == vk::Result::SUCCESS)
    }
}

/// Kept for API parity with the reference: the deleter alias used above.
#[allow(unused)]
type SemaphoreDeleter = Deleter<vk::Semaphore>;

#[allow(unused)]
fn _unused(_: *const c_void) {}
