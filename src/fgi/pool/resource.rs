use std::collections::HashMap;
use std::sync::{Mutex, MutexGuard};

use ash::vk;

use crate::fgi::core::buffer::Buffer;
use crate::fgi::core::sampler::Sampler;
use crate::fgi::device::Device;
use crate::fgi::error::{Result, VulkanError};

fn lock<T>(lock: &Mutex<T>) -> Result<MutexGuard<'_, T>> {
    lock.lock().map_err(|e| {
        VulkanError::new(vk::Result::ERROR_UNKNOWN, format!("Resource pool mutex poisoned: {e}"))
    })
}

/// Constant buffer payload mirroring the reference `ConstantBuffer` POD:
/// 12 words = 48 bytes, laid out per `repr(C)` field order.
#[repr(C)]
struct ConstantBuffer {
    input_offset: [u32; 2],
    first_iter: u32,
    first_iter_s: u32,
    advanced_color_kind: u32,
    hdr_support: u32,
    resolution_inv_scale: f32,
    timestamp: f32,
    ui_threshold: f32,
    pad: [u32; 3],
}

const _: () = assert!(std::mem::size_of::<ConstantBuffer>() == 48);
const _: () = assert!(std::mem::offset_of!(ConstantBuffer, timestamp) == 28);
const _: () = assert!(std::mem::offset_of!(ConstantBuffer, pad) == 36);

/// Pool of constant buffers and samplers, mirroring `LSFG::Pool::ResourcePool`:
/// caches by a parameter-combination hash key.
#[derive(Default)]
pub struct ResourcePool {
    buffers: Mutex<HashMap<u64, Buffer>>,
    samplers: Mutex<HashMap<u64, Sampler>>,
    is_hdr: bool,
    flow_scale: f32,
}

impl ResourcePool {
    /// Create the resource pool; `is_hdr` and `flow_scale` are stored and
    /// baked into every subsequently created constant buffer.
    pub fn new(is_hdr: bool, flow_scale: f32) -> Self {
        Self {
            buffers: Mutex::new(HashMap::new()),
            samplers: Mutex::new(HashMap::new()),
            is_hdr,
            flow_scale,
        }
    }

    /// Retrieve a buffer with given parameters or create it.
    pub fn get_buffer(
        &self,
        device: &Device,
        timestamp: f32,
        first_iter: bool,
        first_iter_s: bool,
    ) -> Result<Buffer> {
        let hash = timestamp.to_bits() as u64
            | (first_iter as u64) << 32
            | (first_iter_s as u64) << 33;

        {
            let buffers = lock(&self.buffers)?;
            if let Some(buffer) = buffers.get(&hash) {
                return Ok(buffer.clone());
            }
        }

        let data = ConstantBuffer {
            input_offset: [0, 0],
            first_iter: first_iter as u32,
            first_iter_s: first_iter_s as u32,
            advanced_color_kind: if self.is_hdr { 2 } else { 0 },
            hdr_support: self.is_hdr as u32,
            resolution_inv_scale: self.flow_scale,
            timestamp,
            ui_threshold: 0.5,
            pad: [0; 3],
        };
        // invariant: ConstantBuffer is repr(C) plain data with no padding bytes
        // written Portable-Embeddable-Arbitrary; byte view is valid for reads
        // only, within the 48-byte size asserted above.
        let data_ref: &[u8] = unsafe {
            std::slice::from_raw_parts(
                std::ptr::addr_of!(data).cast::<u8>(),
                std::mem::size_of::<ConstantBuffer>(),
            )
        };

        let buffer = Buffer::new(device, data_ref, vk::BufferUsageFlags::UNIFORM_BUFFER)?;
        lock(&self.buffers)?.insert(hash, buffer.clone());
        Ok(buffer)
    }

    /// Retrieve a sampler by type or create it.
    pub fn get_sampler(
        &self,
        device: &Device,
        mode: vk::SamplerAddressMode,
        compare: vk::CompareOp,
        is_white: bool,
    ) -> Result<Sampler> {
        let hash = (mode.as_raw() as u64)
            | (compare.as_raw() as u64) << 8
            | (is_white as u64) << 16;

        {
            let samplers = lock(&self.samplers)?;
            if let Some(sampler) = samplers.get(&hash) {
                return Ok(sampler.clone());
            }
        }

        let sampler = Sampler::new(device, mode, compare, is_white)?;
        lock(&self.samplers)?.insert(hash, sampler.clone());
        Ok(sampler)
    }
}
