//! End-to-end present benchmark through the real Vulkan loader with the
//! freshly built layer (`<target dir>/release/libvkframegen_x2.so`) injected as
//! an extra explicit instance layer (requested through `VK_INSTANCE_LAYERS`),
//! on a `VK_EXT_headless_surface` swapchain (no window). Measures what the
//! application sees: the CPU time of its `vkQueuePresentKHR` call and the wall
//! time of an acquire+present frame.
//!
//! The layer reads its config once per process, so the mode comes from the
//! environment and is part of the benchmark id:
//!   `cargo bench --bench present`                          (active)
//!   `VKFRAMEGEN_DISABLE=1 cargo bench --bench present`     (disabled)
//! Each mode runs twice: `present/<mode>` with the layer's present pacing as
//! it ships, and `present/<mode>-unpaced` on a device that enables
//! `VK_KHR_present_id` itself, which keeps the layer from pacing.
//! Skips itself when the loader, the layer library or headless surfaces are
//! unavailable.

use std::path::PathBuf;
use std::time::{Duration, Instant};

use ash::vk;
use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};

const BENCH_LAYER: &str = "VK_LAYER_vkframegen_x2_bench";
/// idle gap before each paced frame; longer than one active 1440p frame
const PACE: Duration = Duration::from_millis(2);
const RESOLUTIONS: [(&str, u32, u32); 2] = [("1080p", 1920, 1080), ("1440p", 2560, 1440)];

/// Write a manifest for the freshly built cdylib under a distinct layer name
/// and point the loader at it and request it; the installed copy (if any) is
/// filtered out so only the build under test is measured.
fn inject_layer() -> Option<()> {
    // `cargo bench` links the rlib but does not refresh the cdylib the
    // loader dlopens: rebuild it so the measured layer is the code under test
    let built = std::process::Command::new(env!("CARGO"))
        .args(["build", "--release", "--lib"])
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .status();
    if !built.is_ok_and(|s| s.success()) {
        eprintln!("present bench skipped: cdylib rebuild failed");
        return None;
    }
    // the release dir of the target dir: the bench executable itself may
    // live elsewhere (build-dir layouts put it under build/<pkg>/<hash>/out)
    let target_dir = std::env::var_os("CARGO_TARGET_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target"));
    // absolute: the loader resolves a relative library_path against the
    // manifest's directory, not the working directory
    let profile_dir = std::path::absolute(target_dir.join("release")).ok()?;
    let lib = profile_dir.join("libvkframegen_x2.so");
    if !lib.exists() {
        eprintln!("present bench skipped: {} not built", lib.display());
        return None;
    }
    let dir: PathBuf = profile_dir.join("bench-layer");
    std::fs::create_dir_all(&dir).ok()?;
    let manifest = format!(
        r#"{{
  "file_format_version": "1.0.0",
  "layer": {{
    "name": "{BENCH_LAYER}",
    "type": "GLOBAL",
    "api_version": "1.4.313",
    "library_path": "{}",
    "implementation_version": "1",
    "description": "vkframegen bench copy",
    "functions": {{
      "vkGetInstanceProcAddr": "layer_vkGetInstanceProcAddr",
      "vkGetDeviceProcAddr": "layer_vkGetDeviceProcAddr"
    }}
  }}
}}"#,
        lib.display()
    );
    std::fs::write(dir.join("VkLayer_vkframegen_x2_bench.json"), manifest).ok()?;
    // single-threaded at this point: no concurrent getenv
    unsafe {
        std::env::set_var("VK_ADD_LAYER_PATH", &dir);
        std::env::set_var("VK_INSTANCE_LAYERS", BENCH_LAYER);
        std::env::set_var("VK_LOADER_LAYERS_DISABLE", "VK_LAYER_vkframegen_x2");
        if std::env::var_os("VKFRAMEGEN_LOG_LEVEL").is_none() {
            std::env::set_var("VKFRAMEGEN_LOG_LEVEL", "warn");
        }
    }
    Some(())
}

struct Harness {
    _entry: ash::Entry,
    instance: ash::Instance,
    surface_fn: ash::khr::surface::Instance,
    surface: vk::SurfaceKHR,
    device: ash::Device,
    swapchain_fn: ash::khr::swapchain::Device,
    swapchain: vk::SwapchainKHR,
    queue: vk::Queue,
    semaphores: Vec<vk::Semaphore>,
    frame: usize,
}

impl Harness {
    /// `unpaced`: the device also enables `VK_KHR_present_id`, so the layer
    /// leaves present pacing off for it (an app using present ids itself).
    fn new(width: u32, height: u32, unpaced: bool) -> Result<Self, String> {
        let entry = unsafe { ash::Entry::load() }.map_err(|e| e.to_string())?;
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
        let exts = [
            ash::khr::surface::NAME.as_ptr(),
            ash::ext::headless_surface::NAME.as_ptr(),
        ];
        let instance = unsafe {
            entry.create_instance(
                &vk::InstanceCreateInfo::default()
                    .application_info(&app)
                    .enabled_extension_names(&exts),
                None,
            )
        }
        .map_err(|e| format!("instance: {e}"))?;
        let headless = ash::ext::headless_surface::Instance::new(&entry, &instance);
        let surface = unsafe {
            headless.create_headless_surface(&vk::HeadlessSurfaceCreateInfoEXT::default(), None)
        }
        .map_err(|e| format!("headless surface: {e}"))?;
        let surface_fn = ash::khr::surface::Instance::new(&entry, &instance);

        let pd = *unsafe { instance.enumerate_physical_devices() }
            .map_err(|e| e.to_string())?
            .first()
            .ok_or("no physical device")?;
        let family = unsafe { instance.get_physical_device_queue_family_properties(pd) }
            .iter()
            .position(|f| f.queue_flags.contains(vk::QueueFlags::GRAPHICS))
            .ok_or("no graphics queue")? as u32;
        let prio = [1.0];
        let queues = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(family)
            .queue_priorities(&prio)];
        let mut dev_exts = vec![ash::khr::swapchain::NAME.as_ptr()];
        if unpaced {
            let has_present_id = unsafe { instance.enumerate_device_extension_properties(pd) }
                .map_err(|e| e.to_string())?
                .iter()
                .any(|p| p.extension_name_as_c_str() == Ok(ash::khr::present_id::NAME));
            if !has_present_id {
                return Err("device lacks VK_KHR_present_id".into());
            }
            dev_exts.push(ash::khr::present_id::NAME.as_ptr());
        }
        let device = unsafe {
            instance.create_device(
                pd,
                &vk::DeviceCreateInfo::default()
                    .queue_create_infos(&queues)
                    .enabled_extension_names(&dev_exts),
                None,
            )
        }
        .map_err(|e| format!("device: {e}"))?;
        let queue = unsafe { device.get_device_queue(family, 0) };

        let caps = unsafe { surface_fn.get_physical_device_surface_capabilities(pd, surface) }
            .map_err(|e| e.to_string())?;
        let format = unsafe { surface_fn.get_physical_device_surface_formats(pd, surface) }
            .map_err(|e| e.to_string())?
            .into_iter()
            .find(|f| f.format == vk::Format::B8G8R8A8_UNORM)
            .ok_or("no B8G8R8A8_UNORM surface format")?;
        let swapchain_fn = ash::khr::swapchain::Device::new(&instance, &device);
        let swapchain = unsafe {
            swapchain_fn.create_swapchain(
                &vk::SwapchainCreateInfoKHR::default()
                    .surface(surface)
                    .min_image_count(caps.min_image_count.max(2))
                    .image_format(format.format)
                    .image_color_space(format.color_space)
                    .image_extent(vk::Extent2D { width, height })
                    .image_array_layers(1)
                    .image_usage(vk::ImageUsageFlags::COLOR_ATTACHMENT)
                    .pre_transform(caps.current_transform)
                    .composite_alpha(vk::CompositeAlphaFlagsKHR::OPAQUE)
                    .present_mode(vk::PresentModeKHR::FIFO)
                    .clipped(true),
                None,
            )
        }
        .map_err(|e| format!("swapchain: {e}"))?;
        let image_count = unsafe { swapchain_fn.get_swapchain_images(swapchain) }
            .map_err(|e| e.to_string())?
            .len();
        let semaphores = (0..image_count + 2)
            .map(|_| unsafe { device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None) })
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| e.to_string())?;
        Ok(Self {
            _entry: entry,
            instance,
            surface_fn,
            surface,
            device,
            swapchain_fn,
            swapchain,
            queue,
            semaphores,
            frame: 0,
        })
    }

    /// One application frame: acquire, then present waiting on the acquire.
    /// Returns the time spent inside `vkQueuePresentKHR`.
    fn frame(&mut self) -> Duration {
        let sem = self.semaphores[self.frame % self.semaphores.len()];
        self.frame += 1;
        let (index, _) = unsafe {
            self.swapchain_fn
                .acquire_next_image(self.swapchain, u64::MAX, sem, vk::Fence::null())
        }
        .expect("acquire");
        let waits = [sem];
        let swapchains = [self.swapchain];
        let indices = [index];
        let info = vk::PresentInfoKHR::default()
            .wait_semaphores(&waits)
            .swapchains(&swapchains)
            .image_indices(&indices);
        let t = Instant::now();
        unsafe { self.swapchain_fn.queue_present(self.queue, &info) }.expect("present");
        t.elapsed()
    }
}

impl Drop for Harness {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            for &s in &self.semaphores {
                self.device.destroy_semaphore(s, None);
            }
            self.swapchain_fn.destroy_swapchain(self.swapchain, None);
            self.device.destroy_device(None);
            self.surface_fn.destroy_surface(self.surface, None);
            self.instance.destroy_instance(None);
        }
    }
}

fn present(c: &mut Criterion) {
    let mode = if std::env::var("VKFRAMEGEN_DISABLE").as_deref() == Ok("1") {
        "disabled"
    } else {
        "active"
    };
    if inject_layer().is_none() {
        return;
    }

    for (suffix, unpaced) in [("", false), ("-unpaced", true)] {
        for (name, w, h) in RESOLUTIONS {
            let mut harness = match Harness::new(w, h, unpaced) {
                Ok(h) => h,
                Err(e) => {
                    eprintln!("present{suffix} bench skipped: {e}");
                    break;
                }
            };
            bench_harness(c, &format!("present/{mode}{suffix}"), name, &mut harness);
        }
    }
}

fn bench_harness(c: &mut Criterion, group_name: &str, name: &str, harness: &mut Harness) {
    for _ in 0..30 {
        harness.frame();
    }

    let mut group = c.benchmark_group(group_name);
    group
        .sample_size(20)
        .measurement_time(Duration::from_secs(3));
    group.bench_function(BenchmarkId::new("queue_present_call", name), |b| {
        b.iter_custom(|iters| (0..iters).map(|_| harness.frame()).sum());
    });
    // paced: GPU idle before each frame, so this is the CPU cost the
    // game's present thread pays when the GPU keeps up (the realistic
    // case); the sleep is excluded from the measurement
    group.bench_function(BenchmarkId::new("queue_present_call_paced", name), |b| {
        b.iter_custom(|iters| {
            (0..iters)
                .map(|_| {
                    std::thread::sleep(PACE);
                    harness.frame()
                })
                .sum()
        });
    });
    group.bench_function(BenchmarkId::new("frame", name), |b| {
        b.iter_custom(|iters| {
            let t = Instant::now();
            for _ in 0..iters {
                harness.frame();
            }
            t.elapsed()
        });
    });
    group.finish();
}

criterion_group!(benches, present);
criterion_main!(benches);
