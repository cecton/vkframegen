use std::collections::HashMap;
use std::sync::Mutex;

use ash::vk;

use crate::fgi::core::buffer::Buffer;
use crate::fgi::core::sampler::Sampler;
use crate::fgi::device::Device;
use crate::fgi::error::Result;
use crate::fgi::pool::lock;

/// Constant buffer payload mirroring the reference `ConstantBuffer` POD:
/// 12 words = 48 bytes, laid out per `repr(C)` field order.
///
/// C++-aggregate parity: `first_iter`/`first_iter_s` are deliberately NOT in
/// the upstream designated-init list, so the aggregate zero-initialises them;
/// the bools only participate in the cache hash key. The payload fields stay
/// 0 unconditionally.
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

/// Build the 48-byte constant buffer payload (pure, device-free, testable).
///
/// `first_iter`/`first_iter_s` are accepted because callers derive them; they
/// participate in the cache hash key only and MUST NOT reach the payload
/// (upstream aggregate leaves those words zero-initialised).
fn build_constant_buffer_payload(
    timestamp: f32,
    _first_iter: bool,
    _first_iter_s: bool,
    is_hdr: bool,
    flow_scale: f32,
) -> ConstantBuffer {
    ConstantBuffer {
        input_offset: [0, 0],
        first_iter: 0,
        first_iter_s: 0,
        advanced_color_kind: if is_hdr { 2 } else { 0 },
        hdr_support: is_hdr as u32,
        resolution_inv_scale: flow_scale,
        timestamp,
        ui_threshold: 0.5,
        pad: [0; 3],
    }
}

/// Pool of constant buffers and samplers: caches by a parameter-combination
/// hash key.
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

        let buffers = lock(&self.buffers)?;
        if let Some(buffer) = buffers.get(&hash) {
            return Ok(buffer.clone());
        }
        drop(buffers);

        let data = build_constant_buffer_payload(
            timestamp,
            first_iter,
            first_iter_s,
            self.is_hdr,
            self.flow_scale,
        );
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

        let samplers = lock(&self.samplers)?;
        if let Some(sampler) = samplers.get(&hash) {
            return Ok(sampler.clone());
        }
        drop(samplers);

        let sampler = Sampler::new(device, mode, compare, is_white)?;
        lock(&self.samplers)?.insert(hash, sampler.clone());
        Ok(sampler)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Payload parity: firstIter/firstIterS are not in the upstream aggregate
    /// init list, so they must be zero in the shipped bytes regardless of the
    /// bools used for the hash key.
    #[test]
    fn payload_first_iter_fields_always_zero() {
        for first_iter in [false, true] {
            for first_iter_s in [false, true] {
                let data =
                    build_constant_buffer_payload(1.5, first_iter, first_iter_s, false, 1.0);
                let bytes = unsafe {
                    std::slice::from_raw_parts(
                        std::ptr::addr_of!(data).cast::<u8>(),
                        std::mem::size_of::<ConstantBuffer>(),
                    )
                };
                let fi_off = std::mem::offset_of!(ConstantBuffer, first_iter);
                let fis_off = std::mem::offset_of!(ConstantBuffer, first_iter_s);
                assert_eq!(&bytes[fi_off..fi_off + 4], &[0, 0, 0, 0]);
                assert_eq!(&bytes[fis_off..fis_off + 4], &[0, 0, 0, 0]);
            }
        }
    }
}
