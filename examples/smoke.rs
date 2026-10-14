use ash::{
    prelude::VkResult,
    vk::{self, Handle},
};
use std::ffi::{CStr, CString};

fn main() {
    unsafe {
        let entry = ash::Entry::load().expect("entry");
        let props = entry
            .enumerate_instance_layer_properties()
            .expect("layer props");
        eprintln!("layers:");
        for l in &props {
            eprintln!(
                "  {}",
                CStr::from_ptr(l.layer_name.as_ptr()).to_string_lossy()
            );
        }
        let want =
            CString::new(std::env::var("SMOKE_LAYER").unwrap_or("VK_LAYER_vkframegen_x2".into()))
                .unwrap();
        let names = [want.as_ptr()];
        let ci = vk::InstanceCreateInfo::default().enabled_layer_names(&names);
        let instance = match entry.create_instance(&ci, None) {
            Ok(i) => i,
            Err(e) => {
                eprintln!("create_instance FAILED: {e:?}");
                std::process::exit(2);
            }
        };
        let vkinst: vk::Instance = instance.handle();
        eprintln!("instance handle {:?}", vkinst);
        let sf = entry.static_fn();
        let gipa = sf.get_instance_proc_addr;

        let f_enum: usize = std::mem::transmute(gipa(
            vkinst,
            CString::new("vkEnumeratePhysicalDevices").unwrap().as_ptr(),
        ));
        assert_ne!(f_enum, 0, "no vkEnumeratePhysicalDevices");
        let enum_pd: unsafe extern "system" fn(
            vk::Instance,
            *mut u32,
            *mut vk::PhysicalDevice,
        ) -> vk::Result = std::mem::transmute(f_enum);
        let mut count = 0u32;
        let r = (enum_pd)(vkinst, &mut count, std::ptr::null_mut());
        eprintln!("enum count: {r:?} count={count}");
        if count > 0 {
            let mut pds = vec![vk::PhysicalDevice::null(); count as usize];
            let r = (enum_pd)(vkinst, &mut count, pds.as_mut_ptr());
            eprintln!("enum fill: {r:?}");
            let f_props: usize = std::mem::transmute(gipa(
                vkinst,
                CString::new("vkGetPhysicalDeviceProperties")
                    .unwrap()
                    .as_ptr(),
            ));
            let props_fn: unsafe extern "system" fn(
                vk::PhysicalDevice,
                *mut vk::PhysicalDeviceProperties,
            ) = std::mem::transmute(f_props);
            for pd in &pds {
                let mut p = vk::PhysicalDeviceProperties::default();
                (props_fn)(*pd, &mut p);
                eprintln!(
                    "  pd {pd:?} {}",
                    CStr::from_ptr(p.device_name.as_ptr()).to_string_lossy()
                );
            }

            let f_cd: usize = std::mem::transmute(gipa(
                vkinst,
                CString::new("vkCreateDevice").unwrap().as_ptr(),
            ));
            assert_ne!(f_cd, 0, "no vkCreateDevice");
            let create_device: unsafe extern "system" fn(
                vk::PhysicalDevice,
                *const vk::DeviceCreateInfo<'_>,
                *const vk::AllocationCallbacks<'_>,
                *mut vk::Device,
            ) -> vk::Result = std::mem::transmute(f_cd);
            let p0 = pds[0];
            let prio = [0.0f32];
            let qci = vk::DeviceQueueCreateInfo::default()
                .queue_family_index(0)
                .queue_priorities(&prio);
            let dci =
                vk::DeviceCreateInfo::default().queue_create_infos(std::slice::from_ref(&qci));
            let mut device = vk::Device::null();
            let r = (create_device)(p0, &dci, std::ptr::null(), &mut device);
            eprintln!("create_device: {r:?}");
            if r == vk::Result::SUCCESS {
                let f_gpa: usize = std::mem::transmute(gipa(
                    vkinst,
                    CString::new("vkGetDeviceProcAddr").unwrap().as_ptr(),
                ));
                let gpa: unsafe extern "system" fn(
                    vk::Device,
                    *const std::os::raw::c_char,
                ) -> usize = std::mem::transmute(f_gpa);
                let ddev = vk::Device::from_raw(device.as_raw());
                for name in [
                    "vkQueueSubmit",
                    "vkQueuePresentKHR",
                    "vkCreateSwapchainKHR",
                    "vkAcquireNextImageKHR",
                    "vkGetDeviceQueue",
                ] {
                    let cn = CString::new(name).unwrap();
                    let q = (gpa)(ddev, cn.as_ptr());
                    eprintln!("  gpa({name}) = {q:#x}");
                }
                let f_gq: usize = {
                    let cn = CString::new("vkGetDeviceQueue").unwrap();
                    (gpa)(ddev, cn.as_ptr())
                };
                let get_q: unsafe extern "system" fn(vk::Device, u32, u32, *mut vk::Queue) =
                    std::mem::transmute(f_gq);
                let mut q = vk::Queue::null();
                (get_q)(ddev, 0, 0, &mut q);
                eprintln!("queue ok {q:?}");
            }
        }
        eprintln!("SMOKE-OK");
    }
}
