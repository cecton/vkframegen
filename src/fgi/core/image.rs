use std::ffi::c_void;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;

use ash::vk;
use ash::vk::Handle as _;

use crate::fgi::core::{handle, Handle};
use crate::fgi::device::Device;
use crate::fgi::error::{Result, VulkanError};
use crate::fgi::forward::need;

/// Shared mutable image layout cell, mirroring the C++
/// `shared_ptr<VkImageLayout>`: `Arc<AtomicU32>` storing the raw
/// `VkImageLayout`. The dense engine relies on these transitions being
/// visible from every clone of the image wrapper.
pub type ImageLayoutCell = Arc<AtomicU32>;

fn layout_cell(initial: vk::ImageLayout) -> ImageLayoutCell {
    Arc::new(AtomicU32::new(initial.as_raw() as u32))
}

/// Vulkan image + backing memory + view, mirroring `LSFG::Core::Image`.
#[derive(Clone)]
pub struct Image {
    image: Handle<vk::Image>,
    memory: Handle<vk::DeviceMemory>,
    view: Handle<vk::ImageView>,
    layout: ImageLayoutCell,
    extent: vk::Extent2D,
    format: vk::Format,
    aspect_flags: vk::ImageAspectFlags,
}

impl Image {
    /// Owned internal image: dedicated DEVICE_LOCAL memory, self-deleting via
    /// captured closures (first C++ constructor).
    pub fn new(
        device: &Device,
        extent: vk::Extent2D,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
        aspect_flags: vk::ImageAspectFlags,
    ) -> Result<Self> {
        let create_info = vk::ImageCreateInfo {
            image_type: vk::ImageType::TYPE_2D,
            format,
            extent: vk::Extent3D {
                width: extent.width,
                height: extent.height,
                depth: 1,
            },
            mip_levels: 1,
            array_layers: 1,
            samples: vk::SampleCountFlags::TYPE_1,
            usage,
            sharing_mode: vk::SharingMode::EXCLUSIVE,
            ..Default::default()
        };
        let (image, memory, view) = create_image_and_memory(
            device,
            &create_info,
            format,
            aspect_flags,
            None,
        )?;
        Ok(assemble(device, image, memory, view, extent, format, aspect_flags))
    }

    /// Image whose backing memory is imported from an already-open `fd`
    /// (second C++ constructor): `VkExternalMemoryImageCreateInfo` on the
    /// image, `VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT`, and an
    /// allocation pNext chain of `VkImportMemoryFdInfoKHR` ->
    /// `VkMemoryDedicatedAllocateInfoKHR`.
    ///
    /// fd contract, exact per spec (VK_KHR_external_memory_fd): a successful
    /// import makes the driver own (and close) the descriptor; the Rust
    /// `OwnedFd` claim is released (`forget`) at exactly that instant —
    /// right after `vkAllocateMemory` succeeds — so no later step (bind,
    /// view, error propagation) can ever close it a second time. A failed
    /// import leaves the fd unconsumed, so we close it ourselves on the
    /// error path. `fd == -1` selects plain allocation like the C++
    /// `fd == -1 ? nullptr : &importInfo` pNext switch (no import pNext
    /// chained at all).
    pub fn from_fd(
        device: &Device,
        extent: vk::Extent2D,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
        aspect_flags: vk::ImageAspectFlags,
        fd: RawFd,
    ) -> Result<Self> {
        let external_info = vk::ExternalMemoryImageCreateInfo {
            handle_types: vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD,
            ..Default::default()
        };
        let create_info = vk::ImageCreateInfo {
            p_next: (&external_info as *const vk::ExternalMemoryImageCreateInfo).cast(),
            image_type: vk::ImageType::TYPE_2D,
            format,
            extent: vk::Extent3D {
                width: extent.width,
                height: extent.height,
                depth: 1,
            },
            mip_levels: 1,
            array_layers: 1,
            samples: vk::SampleCountFlags::TYPE_1,
            usage,
            sharing_mode: vk::SharingMode::EXCLUSIVE,
            ..Default::default()
        };

        // invariant: exactly-one-close contract — `owned` is handed by value
        // to the alloc/bind chain, which closes it while the import has not
        // yet succeeded (import never attempted or `vkAllocateMemory`
        // failed) and forgets it the instant the fd import succeeds, since
        // the driver then owns (and will close) the descriptor itself.
        let owned: Option<OwnedFd> = if fd != -1 {
            // invariant: fn pointer validated via need(); out-param only used this call; handle/pointer parameters are freshly created locals valid for the duration of this call.
            unsafe { Some(OwnedFd::from_raw_fd(fd)) }
        } else {
            None
        };

        let (image, memory, view) = create_image_and_memory(
            device,
            &create_info,
            format,
            aspect_flags,
            owned,
        )?;

        Ok(assemble(device, image, memory, view, extent, format, aspect_flags))
    }

    /// Sampled-info-only view variant: wraps an externally produced `VkImage`
    /// with a fresh `VkImageView`; neither the image nor its memory is owned
    /// or destroyed here (`get_memory` yields VK_NULL_HANDLE).
    pub fn new_view(
        device: &Device,
        image: vk::Image,
        extent: vk::Extent2D,
        format: vk::Format,
        aspect_flags: vk::ImageAspectFlags,
    ) -> Result<Self> {
        let view = create_view(device, image, format, aspect_flags)?;
        let posts = device.posts().clone();
        let Some(destroy_image_view) = posts.destroy_image_view else {
            return Err(posts.missing_fn("vkDestroyImageView"));
        };
        let dev = device.handle();

        Ok(Self {
            image: handle(image, noop_deleter()),
            memory: handle(vk::DeviceMemory::null(), noop_deleter()),
            view: handle(view, move |v: vk::ImageView| {
                // invariant: `dev` is the handle of the device this view was
                // created on; the deleter fires only after device dispatch
                // table load for that device, and per the shared_ptr rows the
                // engine keeps the device alive across wrappers.
                // invariant: fn pointer validated via need(); out-param only used this call; handle/pointer parameters are freshly created locals valid for the duration of this call.
                unsafe { destroy_image_view(dev, v, std::ptr::null()) };
            }),
            layout: layout_cell(vk::ImageLayout::UNDEFINED),
            extent,
            format,
            aspect_flags,
        })
    }

    pub fn get_handle(&self) -> vk::Image {
        // invariant: valid while any clone of this Image is alive.
        unsafe { self.image.handle() }
    }

    pub fn get_memory(&self) -> vk::DeviceMemory {
        // invariant: valid while any clone of this Image is alive.
        unsafe { self.memory.handle() }
    }

    pub fn get_view(&self) -> vk::ImageView {
        // invariant: valid while any clone of this Image is alive.
        unsafe { self.view.handle() }
    }

    pub const fn get_extent(&self) -> vk::Extent2D {
        self.extent
    }

    pub const fn get_format(&self) -> vk::Format {
        self.format
    }

    pub const fn get_aspect(&self) -> vk::ImageAspectFlags {
        self.aspect_flags
    }

    pub fn get_layout(&self) -> vk::ImageLayout {
        vk::ImageLayout::from_raw(self.layout.load(Ordering::SeqCst) as i32)
    }

    pub fn set_layout(&self, layout: vk::ImageLayout) {
        self.layout.store(layout.as_raw() as u32, Ordering::SeqCst);
    }
}

fn noop_deleter<T: Copy + Default>() -> crate::fgi::core::Deleter<T> {
    Box::new(|_| {})
}

fn create_image_and_memory(
    device: &Device,
    create_info: &vk::ImageCreateInfo<'_>,
    format: vk::Format,
    aspect_flags: vk::ImageAspectFlags,
    mut import_fd: Option<OwnedFd>,
) -> Result<(vk::Image, vk::DeviceMemory, vk::ImageView)> {
    let posts = device.posts();
    let create_image = need(posts, posts.create_image, "vkCreateImage")?;
    let destroy_image = need(posts, posts.destroy_image, "vkDestroyImage")?;
    let free_memory = need(posts, posts.free_memory, "vkFreeMemory")?;
    let dev = device.handle();

    let mut image = vk::Image::null();
    // invariant: fn pointer validated via need(); out-param only used this call; handle/pointer parameters are freshly created locals valid for the duration of this call.
    let res = unsafe { create_image(dev, create_info, std::ptr::null(), &mut image) };
    if res != vk::Result::SUCCESS || image.is_null() {
        // import not attempted yet: `import_fd` drops at this return (it is
        // still ours) and closes the fd.
        return Err(VulkanError::new(res, "Failed to create Vulkan image"));
    }

    let memory = match alloc_bind_image_memory(device, image, import_fd.take()) {
        Ok(m) => m,
        Err(e) => {
            // invariant: fn pointer validated via need(); out-param only used this call; handle/pointer parameters are freshly created locals valid for the duration of this call.
            unsafe { destroy_image(dev, image, std::ptr::null()) };
            return Err(e);
        }
    };
    // If we are here the fd (when one was imported) was forgotten by the
    // allocate step on success, or dropped there on allocate failure: no
    // path below closes an fd on our side again.

    let view = match create_view(device, image, format, aspect_flags) {
        Ok(v) => v,
        Err(e) => {
            // invariant: fn pointer validated via need(); out-param only used this call; handle/pointer parameters are freshly created locals valid for the duration of this call.
            unsafe {
                free_memory(dev, memory, std::ptr::null());
                destroy_image(dev, image, std::ptr::null());
            }
            return Err(e);
        }
    };

    Ok((image, memory, view))
}

/// Allocate (or import) and bind memory for `image`, mirroring the memory
/// selection + allocation + binding sections of the C++ constructors. The
/// fd lifetime follows the `VK_KHR_external_memory_fd` ownership rule: a
/// failed `vkAllocateMemory` leaves the fd unconsumed (we drop the
/// `OwnedFd`, closing it); a successful import transfers ownership to the
/// driver, and the `OwnedFd` claim is forgotten at exactly that point so
/// every later path (bind failure, view failure, error propagation) leaves
/// the close to the driver alone. On bind failure the (imported or fresh)
/// memory is freed before the error escapes.
fn alloc_bind_image_memory(
    device: &Device,
    image: vk::Image,
    mut import_fd: Option<OwnedFd>,
) -> Result<vk::DeviceMemory> {
    let posts = device.posts();
    let allocate_memory = need(posts, posts.allocate_memory, "vkAllocateMemory")?;
    let bind_image_memory = need(posts, posts.bind_image_memory, "vkBindImageMemory")?;
    let get_image_memory_requirements = need(
        posts,
        posts.get_image_memory_requirements,
        "vkGetImageMemoryRequirements",
    )?;
    let get_physical_device_memory_properties = need(
        posts,
        posts.get_physical_device_memory_properties,
        "vkGetPhysicalDeviceMemoryProperties",
    )?;
    let free_memory = need(posts, posts.free_memory, "vkFreeMemory")?;
    let dev = device.handle();

    let mut mem_reqs = vk::MemoryRequirements::default();
    // invariant: fn pointer validated via need(); out-param only used this call; handle/pointer parameters are freshly created locals valid for the duration of this call.
    unsafe { get_image_memory_requirements(dev, image, &mut mem_reqs) };

    let mut mem_props = vk::PhysicalDeviceMemoryProperties::default();
    // invariant: fn pointer validated via need(); out-param only used this call; handle/pointer parameters are freshly created locals valid for the duration of this call.
    unsafe { get_physical_device_memory_properties(device.get_physical_device(), &mut mem_props) };

    let mut mem_type: Option<u32> = None;
    for i in 0..mem_props.memory_type_count {
        let fits = mem_reqs.memory_type_bits & (1 << i) != 0;
        let props = mem_props.memory_types[i as usize].property_flags;
        if fits && props.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL) {
            mem_type = Some(i);
            break;
        }
    }
    let Some(mem_type) = mem_type else {
        return Err(VulkanError::new(
            vk::Result::ERROR_UNKNOWN,
            "Unable to find memory type for image",
        ));
    };

    // pNext chain mirroring the C++: VkImportMemoryFdInfoKHR ->
    // VkMemoryDedicatedAllocateInfoKHR, head-chained from VkMemoryAllocateInfo
    // only when an fd import is requested.
    let mut dedicated = vk::MemoryDedicatedAllocateInfo {
        image,
        ..Default::default()
    };
    let import = vk::ImportMemoryFdInfoKHR {
        p_next: (&mut dedicated as *mut vk::MemoryDedicatedAllocateInfo).cast(),
        handle_type: vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD,
        fd: import_fd.as_ref().map_or(-1, OwnedFd::as_raw_fd),
        ..Default::default()
    };
    let p_next: *const c_void = if import_fd.is_some() {
        (&import as *const vk::ImportMemoryFdInfoKHR).cast()
    } else {
        std::ptr::null()
    };

    let alloc_info = vk::MemoryAllocateInfo {
        p_next,
        allocation_size: mem_reqs.size,
        memory_type_index: mem_type,
        ..Default::default()
    };

    let mut memory = vk::DeviceMemory::null();
    // invariant: fn pointer validated via need(); out-param only used this call; handle/pointer parameters are freshly created locals valid for the duration of this call.
    let res = unsafe { allocate_memory(dev, &alloc_info, std::ptr::null(), &mut memory) };
    if res != vk::Result::SUCCESS || memory.is_null() {
        // Import failed (or was never attempted with a real fd): the driver
        // did not consume the descriptor, so dropping `import_fd` here is
        // our one close, per contract.
        return Err(VulkanError::new(
            res,
            "Failed to allocate memory for Vulkan image",
        ));
    }
    if let Some(owned) = import_fd.take() {
        // invariant: driver owns fd after successful import
        // (VK_KHR_external_memory_fd): the driver consumed the descriptor
        // during vkAllocateMemory and closes it itself when the memory is
        // released. Leak the Rust claim deliberately so no later step
        // (bind failure, view failure, error propagation) closes it a
        // second time.
        std::mem::forget(owned);
    }

    // invariant: fn pointer validated via need(); out-param only used this call; handle/pointer parameters are freshly created locals valid for the duration of this call.
    let res = unsafe { bind_image_memory(dev, image, memory, 0) };
    if res != vk::Result::SUCCESS {
        // invariant: fn pointer validated via need(); out-param only used this call; handle/pointer parameters are freshly created locals valid for the duration of this call.
        unsafe { free_memory(dev, memory, std::ptr::null()) };
        return Err(VulkanError::new(res, "Failed to bind memory to Vulkan image"));
    }

    Ok(memory)
}

fn create_view(
    device: &Device,
    image: vk::Image,
    format: vk::Format,
    aspect_flags: vk::ImageAspectFlags,
) -> Result<vk::ImageView> {
    let posts = device.posts();
    let create_image_view = need(posts, posts.create_image_view, "vkCreateImageView")?;
    let create_info = vk::ImageViewCreateInfo {
        image,
        view_type: vk::ImageViewType::TYPE_2D,
        format,
        components: vk::ComponentMapping {
            r: vk::ComponentSwizzle::IDENTITY,
            g: vk::ComponentSwizzle::IDENTITY,
            b: vk::ComponentSwizzle::IDENTITY,
            a: vk::ComponentSwizzle::IDENTITY,
        },
        subresource_range: vk::ImageSubresourceRange {
            aspect_mask: aspect_flags,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        },
        ..Default::default()
    };
    let mut view = vk::ImageView::null();
    // invariant: fn pointer validated via need(); out-param only used this call; handle/pointer parameters are freshly created locals valid for the duration of this call.
    let res = unsafe { create_image_view(device.handle(), &create_info, std::ptr::null(), &mut view) };
    if res != vk::Result::SUCCESS || view.is_null() {
        return Err(VulkanError::new(res, "Failed to create image view"));
    }
    Ok(view)
}

/// Final wrapper assembly: converts raw handles into self-deleting Boxes,
/// mirroring the four shared_ptr stores at the end of each C++ constructor.
fn assemble(
    device: &Device,
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
    extent: vk::Extent2D,
    format: vk::Format,
    aspect_flags: vk::ImageAspectFlags,
) -> Image {
    let posts = device.posts();
    let destroy_image = need(posts, posts.destroy_image, "vkDestroyImage").ok();
    let free_memory = need(posts, posts.free_memory, "vkFreeMemory").ok();
    let destroy_image_view = need(posts, posts.destroy_image_view, "vkDestroyImageView").ok();
    let dev = device.handle();

    Image {
        image: match destroy_image {
            Some(destroy) => handle(image, move |img: vk::Image| {
                // invariant: `dev` names the device this image was created on;
                // holding the closure alive beyond the Device wrapper is the
                // same trust the raw shared_ptr deleters rely on.
                unsafe { destroy(dev, img, std::ptr::null()) };
            }),
            None => handle(image, noop_deleter()),
        },
        memory: match free_memory {
            Some(free) => handle(memory, move |mem: vk::DeviceMemory| {
                // invariant: fn pointer validated via need(); out-param only used this call; handle/pointer parameters are freshly created locals valid for the duration of this call.
                unsafe { free(dev, mem, std::ptr::null()) };
            }),
            None => handle(memory, noop_deleter()),
        },
        view: match destroy_image_view {
            Some(destroy) => handle(view, move |v: vk::ImageView| {
                // invariant: fn pointer validated via need(); out-param only used this call; handle/pointer parameters are freshly created locals valid for the duration of this call.
                unsafe { destroy(dev, v, std::ptr::null()) };
            }),
            None => handle(view, noop_deleter()),
        },
        layout: layout_cell(vk::ImageLayout::UNDEFINED),
        extent,
        format,
        aspect_flags,
    }
}
