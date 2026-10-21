//! Differential tests: every reference blob against the rust-gpu build of the
//! same shader, on the same inputs, compared on the GPU.
//!
//! Own test binary: it creates its own Vulkan device, which would race the
//! process-global engine state the unit tests use, and it needs a GPU.
//!
//! The reference blobs are extracted locally from `Lossless.dll` into
//! `tests/fixtures/shaders` (gitignored) by `cargo xtask extract`, which must
//! run before the parity tests; a missing blob is skipped like a missing
//! shipped module. They are the baseline that says the port still computes
//! what the original DXBC translation computed. The candidate is what the
//! engine ships, `src/shaders`, embedded and committed.
//!
//! Skipped, with a message, when no Vulkan device is available, when the
//! shipped modules are missing because `cargo xtask shaders` has not run, or
//! when a reference blob is missing because `cargo xtask extract` has not
//! run; a failure instead under `VKFRAMEGEN_REQUIRE_GPU=1`.
//!
//! Run: `cargo test --test shader_parity -- --nocapture`
//!
//! ## What "the same output" means
//!
//! The rust-gpu build differs from the blob in exactly one way: the blob is
//! decorated `NoContraction` on essentially every float multiply and add, the
//! rust-gpu build is not, so the driver may fuse multiply-adds there. Fusing
//! rounds once instead of twice, so the difference is a few millionths in
//! absolute value, not a behavioural one.
//!
//! The comparison is therefore a per-channel `|a - b| <= absolute + relative *
//! |a|` bound (with `+0`/`-0` equal and NaN/±inf matching by category; 8-bit
//! UNORM channels are judged on the stored integers instead, at most
//! `UNORM_STEPS` apart), plus a bound on the mean `|error|`. The per-channel
//! bound catches a wrong operation; the mean bound catches a systematic
//! offset (a half-texel shift, a swapped swizzle) that stays under the
//! per-channel bound everywhere but moves the average far more than rounding
//! noise does. A case marked `filter_step` (see `Case::filter_step`) also
//! allows one sub-texel filtering step on its float outputs, where contraction
//! moves a computed sample coordinate across a filtering-weight boundary.
//! Failures report the worst channel, where it is, and the error
//! histogram, so a tolerance that turns out too tight can be told apart from
//! a real bug.

use std::collections::{BTreeMap, HashSet};
use std::ffi::CString;
use std::sync::Arc;

use ash::vk;
use vkframegen_x2::fgi::core::buffer::Buffer;
use vkframegen_x2::fgi::core::commandbuffer::CommandBuffer;
use vkframegen_x2::fgi::core::commandpool::CommandPool;
use vkframegen_x2::fgi::core::descriptorpool::DescriptorPool;
use vkframegen_x2::fgi::core::descriptorset::DescriptorSet;
use vkframegen_x2::fgi::core::fence::Fence;
use vkframegen_x2::fgi::core::image::Image;
use vkframegen_x2::fgi::core::pipeline::Pipeline;
use vkframegen_x2::fgi::core::sampler::Sampler;
use vkframegen_x2::fgi::core::shadermodule::ShaderModule;
use vkframegen_x2::fgi::device::Device;
use vkframegen_x2::fgi::forward::{Posts, proc_of};
use vkframegen_x2::fgi::instance::Instance;

#[path = "common/shader_cases.rs"]
mod cases;

#[path = "common/require_gpu.rs"]
mod require_gpu;

use cases::{Kind, bindings};

/// Entry point of every reference blob; a rust-gpu build names it after the
/// shader instead.
const BLOB_ENTRY: &str = "main";
/// The reference blobs, extracted from `Lossless.dll` and kept unchanged as
/// the comparison baseline: the port is only trustworthy while it is measured
/// against what shipped before it.
const FIXTURES: &str = "tests/fixtures/shaders";
/// The modules the engine embeds, written by `cargo xtask shaders`.
const SHIPPED: &str = "src/shaders";
/// `fgi::pass::internal_image`: the internal working images.
const INTERNAL: vk::Format = vk::Format::R8G8B8A8_UNORM;
/// The delta/gamma outputs and the generate target.
const HALF: vk::Format = vk::Format::R16G16B16A16_SFLOAT;

const fn extent(width: u32, height: u32) -> vk::Extent2D {
    vk::Extent2D { width, height }
}

/// One shader, at the sizes and formats the engine gives it.
struct Case {
    name: &'static str,
    /// extent of every sampled image, in binding order
    texture: vk::Extent2D,
    /// extent and format of every storage image, in binding order
    storage: &'static [(vk::Extent2D, vk::Format)],
    /// extent of the dispatch, when it differs from the output size
    dispatch: vk::Extent2D,
    /// storage outputs (by index into `storage`) that legitimately hold a
    /// single value over every input and constant-buffer variant; any other
    /// output that does not vary fails `sanity`, since comparing two
    /// constants says nothing about the shader
    flat_outputs: &'static [usize],
    /// The shader samples at coordinates it computes, so a fused multiply-add
    /// may move a coordinate across one of the device's sub-texel filtering
    /// steps and the filtered value jumps by up to that step. Such a case's
    /// float outputs get one step (`2^-subTexelPrecisionBits`, read from the
    /// device) added to their per-channel absolute bound; the mean bound is
    /// unchanged, so a systematic error still fails. Set only where a
    /// mismatch has been traced to this, to keep the other bounds tight.
    filter_step: bool,
}

/// The 26 shaders, one case each.
///
/// The sizes are deliberately not multiples of the 8x8 workgroup: the
/// out-of-bounds guard and the edge clamping are where a transcription bug
/// hides, and a multiple of 8 would never exercise the last partial group.
/// The half-size chain images follow what `fgi::pass` allocates (`>> 1`
/// rounding down), so e.g. 45 wide gives 22, not 23.
const CASES: &[Case] = &[
    Case {
        name: "alpha0",
        texture: extent(160, 90),
        storage: &[(extent(80, 45), INTERNAL)],
        dispatch: extent(80, 45),
        flat_outputs: &[],
        filter_step: false,
    },
    Case {
        name: "alpha1",
        texture: extent(160, 90),
        storage: &[(extent(80, 45), INTERNAL)],
        dispatch: extent(80, 45),
        flat_outputs: &[],
        filter_step: false,
    },
    Case {
        name: "alpha2",
        texture: extent(160, 90),
        storage: &[(extent(80, 45), INTERNAL), (extent(80, 45), INTERNAL)],
        dispatch: extent(80, 45),
        flat_outputs: &[],
        filter_step: false,
    },
    Case {
        name: "alpha3",
        texture: extent(40, 22),
        storage: &[(extent(40, 22), INTERNAL), (extent(40, 22), INTERNAL)],
        dispatch: extent(40, 22),
        flat_outputs: &[],
        filter_step: false,
    },
    Case {
        name: "beta0",
        texture: extent(160, 90),
        storage: &[(extent(160, 90), INTERNAL), (extent(160, 90), INTERNAL)],
        dispatch: extent(160, 90),
        flat_outputs: &[],
        filter_step: false,
    },
    Case {
        name: "beta1",
        texture: extent(160, 90),
        storage: &[(extent(160, 90), INTERNAL), (extent(160, 90), INTERNAL)],
        dispatch: extent(160, 90),
        flat_outputs: &[],
        filter_step: false,
    },
    Case {
        name: "beta2",
        texture: extent(160, 90),
        storage: &[(extent(160, 90), INTERNAL), (extent(160, 90), INTERNAL)],
        dispatch: extent(160, 90),
        flat_outputs: &[],
        filter_step: false,
    },
    Case {
        name: "beta3",
        texture: extent(160, 90),
        storage: &[(extent(160, 90), INTERNAL), (extent(160, 90), INTERNAL)],
        dispatch: extent(160, 90),
        flat_outputs: &[],
        filter_step: false,
    },
    Case {
        name: "beta4",
        texture: extent(160, 90),
        storage: &[
            (extent(160, 90), vk::Format::R8_UNORM),
            (extent(160, 90), vk::Format::R8_UNORM),
            (extent(80, 45), vk::Format::R8_UNORM),
            (extent(40, 22), vk::Format::R8_UNORM),
            (extent(20, 11), vk::Format::R8_UNORM),
            (extent(10, 5), vk::Format::R8_UNORM),
        ],
        dispatch: extent(160, 90),
        flat_outputs: &[],
        filter_step: false,
    },
    Case {
        name: "delta0",
        texture: extent(160, 90),
        storage: &[
            (extent(160, 90), INTERNAL),
            (extent(160, 90), INTERNAL),
            (extent(160, 90), INTERNAL),
        ],
        dispatch: extent(160, 90),
        flat_outputs: &[],
        filter_step: false,
    },
    Case {
        name: "delta1",
        texture: extent(160, 90),
        storage: &[(extent(160, 90), INTERNAL), (extent(160, 90), INTERNAL)],
        dispatch: extent(160, 90),
        flat_outputs: &[],
        filter_step: false,
    },
    Case {
        name: "delta2",
        texture: extent(160, 90),
        storage: &[(extent(160, 90), INTERNAL), (extent(160, 90), INTERNAL)],
        dispatch: extent(160, 90),
        flat_outputs: &[],
        filter_step: false,
    },
    Case {
        name: "delta3",
        texture: extent(160, 90),
        storage: &[(extent(160, 90), INTERNAL), (extent(160, 90), INTERNAL)],
        dispatch: extent(160, 90),
        flat_outputs: &[],
        filter_step: false,
    },
    Case {
        name: "delta4",
        texture: extent(160, 90),
        storage: &[(extent(160, 90), INTERNAL)],
        dispatch: extent(160, 90),
        flat_outputs: &[],
        filter_step: false,
    },
    Case {
        name: "delta5",
        texture: extent(160, 90),
        storage: &[(extent(160, 90), INTERNAL)],
        dispatch: extent(160, 90),
        flat_outputs: &[],
        filter_step: false,
    },
    Case {
        name: "delta6",
        texture: extent(160, 90),
        storage: &[(extent(160, 90), INTERNAL)],
        dispatch: extent(160, 90),
        flat_outputs: &[],
        filter_step: false,
    },
    Case {
        name: "delta7",
        texture: extent(160, 90),
        storage: &[(extent(160, 90), INTERNAL)],
        dispatch: extent(160, 90),
        flat_outputs: &[],
        filter_step: false,
    },
    Case {
        name: "delta8",
        texture: extent(160, 90),
        storage: &[(extent(160, 90), INTERNAL)],
        dispatch: extent(160, 90),
        flat_outputs: &[],
        filter_step: false,
    },
    Case {
        name: "delta9",
        texture: extent(160, 90),
        storage: &[(extent(160, 90), INTERNAL)],
        dispatch: extent(160, 90),
        flat_outputs: &[],
        filter_step: false,
    },
    Case {
        name: "gamma0",
        texture: extent(160, 90),
        storage: &[
            (extent(160, 90), INTERNAL),
            (extent(160, 90), INTERNAL),
            (extent(160, 90), INTERNAL),
        ],
        dispatch: extent(160, 90),
        flat_outputs: &[],
        filter_step: false,
    },
    Case {
        name: "gamma1",
        texture: extent(160, 90),
        storage: &[(extent(160, 90), INTERNAL), (extent(160, 90), INTERNAL)],
        dispatch: extent(160, 90),
        flat_outputs: &[],
        filter_step: false,
    },
    Case {
        name: "gamma2",
        texture: extent(160, 90),
        storage: &[(extent(160, 90), INTERNAL), (extent(160, 90), INTERNAL)],
        dispatch: extent(160, 90),
        flat_outputs: &[],
        filter_step: false,
    },
    Case {
        name: "gamma3",
        texture: extent(160, 90),
        storage: &[(extent(160, 90), INTERNAL), (extent(160, 90), INTERNAL)],
        dispatch: extent(160, 90),
        flat_outputs: &[],
        filter_step: false,
    },
    Case {
        name: "gamma4",
        texture: extent(160, 90),
        storage: &[(extent(160, 90), HALF)],
        dispatch: extent(160, 90),
        flat_outputs: &[],
        // it samples t3 at coordinates computed from the flow, and under
        // `first_iter` one fp16 channel lands ~1/256 off; the reference blob
        // with only its `NoContraction` stripped differs identically, so it
        // is contraction crossing a filtering-weight step, not the port.
        // delta4 samples the same way but writes UNORM, where the integer
        // rule absorbs it.
        filter_step: true,
    },
    Case {
        name: "generate",
        texture: extent(160, 90),
        storage: &[(extent(160, 90), HALF)],
        dispatch: extent(160, 90),
        flat_outputs: &[],
        filter_step: false,
    },
    Case {
        name: "mipmaps",
        texture: extent(160, 90),
        storage: &[
            (extent(160, 90), vk::Format::R8_UNORM),
            (extent(80, 45), vk::Format::R8_UNORM),
            (extent(40, 22), vk::Format::R8_UNORM),
            (extent(20, 11), vk::Format::R8_UNORM),
            (extent(10, 5), vk::Format::R8_UNORM),
            (extent(5, 2), vk::Format::R8_UNORM),
            (extent(2, 1), vk::Format::R8_UNORM),
        ],
        // each 32x32 workgroup covers 64x64 texels: the engine dispatches
        // `(w + 63) >> 6` by `(h + 63) >> 6` groups (`fgi::pass::mipmaps`),
        // which the harness's division by the workgroup size reproduces for
        // a 80x45 extent (3x2 groups), not for the 160x90 output
        dispatch: extent(80, 45),
        flat_outputs: &[],
        filter_step: false,
    },
];

/// Absolute + relative per-channel bound, and the mean-|error| bound.
///
/// The numbers come from measuring the reference blob against itself with its
/// `NoContraction` decorations stripped: UNORM8 rounding moves by one step at
/// most, fp16/fp32 by a few millionths. The mean bound is roughly an order of
/// magnitude above the rounding noise and far below any systematic offset.
#[derive(Clone, Copy)]
struct Tolerance {
    absolute: f32,
    relative: f32,
    mean: f32,
}

/// Steps an 8-bit UNORM channel may move. Judged on the stored integers:
/// one step computed in f32 as `a / 255 - b / 255` lands a hair above
/// `1.0 / 255.0` for some neighbouring values, which would fail a correct
/// shader.
const UNORM_STEPS: u8 = 1;

fn tolerance(format: vk::Format) -> Tolerance {
    match format {
        // One step of the 8-bit format is the whole rounding budget: two
        // steps would already mean a different value was computed. `compare`
        // judges these formats on the stored integers against `UNORM_STEPS`
        // and does not read `absolute`/`relative` for them; `absolute` states
        // that same step in value units.
        vk::Format::R8_UNORM | vk::Format::R8G8B8A8_UNORM => Tolerance {
            absolute: 1.0 / 255.0,
            relative: 0.0,
            mean: 1.0 / 255.0 / 64.0,
        },
        // fp16 itself resolves ~1e-3 near 1.0 (one rounding step of the
        // mantissa), so a fused multiply-add that rounds once instead of
        // twice can move a stored value by that much. The bound has to admit
        // the storage format's own precision, or it rejects correct shaders;
        // it still rejects anything a wrong operation would produce, which
        // is orders of magnitude larger.
        vk::Format::R16G16B16A16_SFLOAT => Tolerance {
            absolute: 1e-3,
            relative: 2e-3,
            mean: 1e-5,
        },
        other => panic!("no tolerance for {other:?}"),
    }
}

/// The texel patterns a shader is driven with.
///
/// Noise first: neighbouring texels are unrelated, so a wrong coordinate, a
/// swapped swizzle or a moved offset changes the result at once. A second
/// noise with another seed, so two noise inputs never coincide. The ramp is
/// the smooth one, and the two extreme ones (all zero, all one) exercise the
/// `log2`/`exp2`/normalisation paths in the mipmap chain, where a zero would
/// otherwise produce NaN in both builds and pass unnoticed.
///
/// A shader with more sampled images than that (beta0 and delta5 take six)
/// gets further noise patterns, so no two of its bindings share content.
fn patterns(seed: u32, sampled: usize) -> Vec<Vec<u8>> {
    let mut patterns = vec![
        noise(seed),
        ramp(),
        noise(seed ^ 0x5bf0_3635),
        vec![0u8; 4096],
        vec![0xffu8; 4096],
    ];
    for i in patterns.len()..sampled {
        patterns.push(noise(
            seed.wrapping_add((i as u32).wrapping_mul(0x9e37_79b9)),
        ));
    }
    patterns
}

/// The inputs of round `round`, one per sampled image in binding order:
/// image `i` gets pattern `(round + i) % patterns.len()`. Every binding holds
/// different content within a round, since two sampled images sharing content
/// would hide a swapped binding, and over `patterns.len()` rounds every
/// binding sees every pattern, so a single-texture shader is driven with all
/// of them too.
fn inputs(patterns: &[Vec<u8>], sampled: usize, round: usize) -> Vec<Vec<u8>> {
    (0..sampled)
        .map(|i| patterns[(round + i) % patterns.len()].clone())
        .collect()
}

fn noise(seed: u32) -> Vec<u8> {
    // xorshift32: tiny, deterministic, and good enough for texel values
    let mut x = seed | 1;
    (0..4096)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            (x >> 24) as u8
        })
        .collect()
}

fn ramp() -> Vec<u8> {
    (0..4096).map(|i| ((i * 7) % 251) as u8).collect()
}

/// The engine's 48-byte `ConstantBuffer` (`fgi::pool::resource`), as 12
/// words: `input_offset` [0, 1], `first_iter` 2, `first_iter_s` 3,
/// `advanced_color_kind` 4, `hdr_support` 5, `resolution_inv_scale` 6,
/// `timestamp` 7, `ui_threshold` 8, padding 9..12.
type Payload = [u32; 12];

/// The values the engine actually writes for an SDR swapchain at full flow
/// scale: `resolution_inv_scale` 1.0, `timestamp` mid-range, `ui_threshold`
/// 0.5, everything else zero. Garbage here sends the shaders down whichever
/// branch the bit pattern happens to hit, which makes the output flat and
/// the comparison meaningless.
const fn engine_payload() -> Payload {
    let mut words = [0u32; 12];
    words[6] = 1.0f32.to_bits();
    words[7] = 0.5f32.to_bits();
    words[8] = 0.5f32.to_bits();
    words
}

/// The constant-buffer configurations every case with a uniform buffer is
/// compared under, named for the failure messages. The engine default alone
/// leaves the HDR and advanced-colour paths of the mipmap chain untested, and
/// a scale of exactly 1.0 hides a mistake in every product with it. The
/// `first_iter` words are always zero in the engine today; covering them
/// costs one variant and keeps those branches honest if that changes.
fn variants(has_uniform: bool) -> Vec<(&'static str, Payload)> {
    let default = engine_payload();
    if !has_uniform {
        return vec![("default", default)];
    }
    let with = |changes: &[(usize, u32)]| {
        let mut words = default;
        for &(word, value) in changes {
            words[word] = value;
        }
        words
    };
    vec![
        ("default", default),
        ("hdr_support", with(&[(5, 1)])),
        ("advanced_color_kind", with(&[(4, 1)])),
        ("resolution_inv_scale 2.0", with(&[(6, 2.0f32.to_bits())])),
        ("first_iter", with(&[(2, 1), (3, 1)])),
    ]
}

/// A device plus the pools every case records against.
/// Field order is drop order, and it has to satisfy both dependencies:
/// the pools must be destroyed before the device they were created on, and
/// the `Entry` must outlive every call into libvulkan (dropping it unloads
/// the library). Hence pools, then device, then entry.
struct Gpu {
    command_pool: CommandPool,
    descriptor_pool: DescriptorPool,
    device: Device,
    _entry: ash::Entry,
}

impl Gpu {
    fn open() -> Option<Self> {
        let entry = unsafe { ash::Entry::load() }.ok()?;
        let instance = Instance::new(entry.static_fn().get_instance_proc_addr).ok()?;
        // the bench sentinel: "first usable device", no UUID match
        let device = Device::new(instance, 0x1463_ABAC).ok()?;
        let command_pool = CommandPool::new(&device).ok()?;
        let descriptor_pool = DescriptorPool::new(&device).ok()?;
        Some(Self {
            command_pool,
            descriptor_pool,
            device,
            _entry: entry,
        })
    }

    fn posts(&self) -> &Arc<Posts> {
        self.device.posts()
    }

    /// One sub-texel filtering step of the device, `2^-subTexelPrecisionBits`:
    /// the granularity of the weights a linear filter blends texels with.
    fn filter_step(&self) -> f32 {
        let get = self
            .device
            .instance()
            .posts()
            .get_physical_device_properties
            .expect("vkGetPhysicalDeviceProperties");
        let mut properties = vk::PhysicalDeviceProperties::default();
        // invariant: instance-level fn pointer, the device's own physical
        // device, and a local out-param valid for the call
        unsafe { get(self.device.get_physical_device(), &mut properties) };
        (-(properties.limits.sub_texel_precision_bits as f32)).exp2()
    }

    fn proc<T: Copy>(&self, name: &std::ffi::CStr) -> T {
        let gipa = self
            .device
            .instance()
            .get_device_proc_addr_pfn()
            .expect("vkGetDeviceProcAddr");
        // invariant: `name` names a command whose prototype is exactly `T`,
        // the contract `fgi::forward::proc_of` documents.
        proc_of(unsafe { gipa(self.device.handle(), name.as_ptr()) })
            .unwrap_or_else(|| panic!("{} missing", name.to_string_lossy()))
    }
}

fn bytes_per_pixel(format: vk::Format) -> usize {
    match format {
        vk::Format::R8_UNORM => 1,
        vk::Format::R8G8B8A8_UNORM => 4,
        vk::Format::R16G16B16A16_SFLOAT => 8,
        other => panic!("no texel size for {other:?}"),
    }
}

fn subresource(image: &Image) -> vk::ImageSubresourceLayers {
    vk::ImageSubresourceLayers {
        aspect_mask: image.get_aspect(),
        mip_level: 0,
        base_array_layer: 0,
        layer_count: 1,
    }
}

fn range(image: &Image) -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange {
        aspect_mask: image.get_aspect(),
        base_mip_level: 0,
        level_count: 1,
        base_array_layer: 0,
        layer_count: 1,
    }
}

/// All the images of one side of a comparison, and how to drive them.
struct Rig {
    textures: Vec<Image>,
    storage: Vec<Image>,
    set: DescriptorSet,
    pipeline: Pipeline,
    _sampler: Sampler,
    _buffer: Option<Buffer>,
}

impl Rig {
    fn new(
        gpu: &Gpu,
        case: &Case,
        module: &str,
        entry: &str,
        bindings: &BTreeMap<u32, Kind>,
        payload: &Payload,
    ) -> Self {
        let usage = vk::ImageUsageFlags::STORAGE
            | vk::ImageUsageFlags::SAMPLED
            | vk::ImageUsageFlags::TRANSFER_SRC
            | vk::ImageUsageFlags::TRANSFER_DST;
        let aspect = vk::ImageAspectFlags::COLOR;
        let mut textures = Vec::new();
        let mut storage = Vec::new();
        for (binding, kind) in bindings {
            match kind {
                Kind::SampledImage => textures.push(
                    Image::new(&gpu.device, case.texture, INTERNAL, usage, aspect)
                        .unwrap_or_else(|e| panic!("{}: sampled {binding}: {e}", case.name)),
                ),
                Kind::StorageImage => {
                    let (extent, format) = case.storage[storage.len()];
                    storage.push(
                        Image::new(&gpu.device, extent, format, usage, aspect)
                            .unwrap_or_else(|e| panic!("{}: storage {binding}: {e}", case.name)),
                    );
                }
                Kind::Sampler | Kind::UniformBuffer => {}
            }
        }
        let per_case = |kind: Kind| bindings.values().filter(|k| **k == kind).count();
        assert_eq!(
            per_case(Kind::StorageImage),
            case.storage.len(),
            "{}: the case lists a different number of storage images than the blob declares",
            case.name
        );
        // Several shaders declare two samplers (delta0, delta4, delta5, …).
        // The harness binds one sampler to all of them: the comparison only
        // needs both sides driven identically, which they are.
        let buffer = bindings
            .values()
            .any(|k| *k == Kind::UniformBuffer)
            .then(|| {
                let bytes: Vec<u8> = payload.iter().flat_map(|w| w.to_le_bytes()).collect();
                Buffer::new(&gpu.device, &bytes, vk::BufferUsageFlags::UNIFORM_BUFFER)
                    .expect("uniform buffer")
            });
        let sampler = Sampler::new(
            &gpu.device,
            vk::SamplerAddressMode::CLAMP_TO_BORDER,
            vk::CompareOp::NEVER,
            false,
        )
        .expect("sampler");

        let code = std::fs::read(module).unwrap_or_else(|e| panic!("read {module}: {e}"));
        let table: Vec<(usize, vk::DescriptorType)> = bindings
            .values()
            .map(|kind| {
                let ty = match kind {
                    Kind::Sampler => vk::DescriptorType::SAMPLER,
                    Kind::SampledImage => vk::DescriptorType::SAMPLED_IMAGE,
                    Kind::StorageImage => vk::DescriptorType::STORAGE_IMAGE,
                    Kind::UniformBuffer => vk::DescriptorType::UNIFORM_BUFFER,
                };
                (1usize, ty)
            })
            .collect();
        let shader = ShaderModule::new(&gpu.device, &code, &table)
            .unwrap_or_else(|e| panic!("{}: module from {module}: {e}", case.name));
        let entry = CString::new(entry).expect("entry point");
        let pipeline = Pipeline::new(&gpu.device, &shader, &entry)
            .unwrap_or_else(|e| panic!("{}: pipeline from {module}: {e}", case.name));

        let set = DescriptorSet::new(&gpu.device, &gpu.descriptor_pool, &shader)
            .unwrap_or_else(|e| panic!("{}: descriptor set: {e}", case.name));
        let mut update = set.update(&gpu.device);
        let (mut t, mut s) = (0, 0);
        for kind in bindings.values() {
            update = match kind {
                Kind::Sampler => update.add_sampler(vk::DescriptorType::SAMPLER, &sampler),
                Kind::SampledImage => {
                    t += 1;
                    update.add_image(vk::DescriptorType::SAMPLED_IMAGE, &textures[t - 1])
                }
                Kind::StorageImage => {
                    s += 1;
                    update.add_image(vk::DescriptorType::STORAGE_IMAGE, &storage[s - 1])
                }
                Kind::UniformBuffer => update.add_buffer(
                    vk::DescriptorType::UNIFORM_BUFFER,
                    buffer.as_ref().expect("uniform buffer"),
                ),
            };
        }
        update
            .build()
            .unwrap_or_else(|e| panic!("{}: descriptor writes: {e}", case.name));

        Rig {
            textures,
            storage,
            set,
            pipeline,
            _sampler: sampler,
            _buffer: buffer,
        }
    }

    /// Dispatch once with `inputs` (one per sampled image, in binding
    /// order), and return every storage image read back.
    fn run(
        &self,
        gpu: &Gpu,
        case: &Case,
        inputs: &[Vec<u8>],
        workgroup: (u32, u32, u32),
    ) -> Vec<Vec<u8>> {
        let mut cmd = CommandBuffer::new(&gpu.device, &gpu.command_pool).expect("command buffer");
        cmd.begin().expect("begin");

        // clear the outputs, so a texel the shader leaves untouched reads as
        // a known value instead of whatever the allocation held
        let mut arena: Arena = Vec::new();
        for image in &self.storage {
            clear(gpu, &mut cmd, &mut arena, image);
        }
        // no cycling: two sampled images sharing content would hide a
        // swapped binding
        assert_eq!(
            inputs.len(),
            self.textures.len(),
            "{}: one input per sampled image",
            case.name
        );
        for (image, input) in self.textures.iter().zip(inputs) {
            upload(gpu, &mut cmd, &mut arena, image, input);
        }
        // compute reads the textures and writes the storage images: one
        // barrier covering both, in slightly different access masks
        let all: Vec<&Image> = self.textures.iter().chain(self.storage.iter()).collect();
        enter_compute(gpu, &cmd, &all);

        self.pipeline.bind(&cmd).expect("bind pipeline");
        self.set
            .bind(cmd.posts(), &cmd, &self.pipeline)
            .expect("bind descriptor set");
        let (x, y, z) = workgroup;
        cmd.dispatch(
            case.dispatch.width.div_ceil(x),
            case.dispatch.height.div_ceil(y),
            z,
        )
        .expect("dispatch");

        let mut reads = Vec::new();
        for image in &self.storage {
            reads.push(download(gpu, &mut cmd, &mut arena, image));
        }
        cmd.end().expect("end");

        let fence = Fence::new(&gpu.device).expect("fence");
        cmd.submit(
            gpu.device.get_compute_queue(),
            Some(&fence),
            &[],
            None,
            &[],
            None,
        )
        .expect("submit");
        assert!(
            fence.wait(&gpu.device, u64::MAX).expect("wait for fence"),
            "GPU did not finish"
        );
        // only now may the staging buffers be mapped: before the fence the
        // copy is still in flight
        reads
            .into_iter()
            .map(|(index, size)| read_back(gpu, &arena[index], size))
            .collect()
    }
}

/// Record a layout transition, reusing the engine's `BarrierBuilder` where it
/// fits (GENERAL, compute-to-compute) and falling back to the raw call when
/// the transfer stage is involved.
fn transfer_barrier(gpu: &Gpu, cmd: &CommandBuffer, barrier: vk::ImageMemoryBarrier2<'_>) {
    let info = vk::DependencyInfo {
        image_memory_barrier_count: 1,
        p_image_memory_barriers: &barrier,
        ..Default::default()
    };
    // invariant: fn pointer from the device table; `barrier` and `info` are
    // locals that outlive the call, and the buffer is recording
    unsafe {
        (gpu.posts()
            .cmd_pipeline_barrier2
            .expect("vkCmdPipelineBarrier2"))(cmd.handle(), &info)
    };
}

/// Move `images` to GENERAL, visible to COMPUTE reads and writes.
fn enter_compute(gpu: &Gpu, cmd: &CommandBuffer, images: &[&Image]) {
    let barriers: Vec<vk::ImageMemoryBarrier2<'_>> = images
        .iter()
        .map(|image| vk::ImageMemoryBarrier2 {
            src_stage_mask: vk::PipelineStageFlags2::ALL_COMMANDS,
            src_access_mask: vk::AccessFlags2::MEMORY_WRITE,
            dst_stage_mask: vk::PipelineStageFlags2::COMPUTE_SHADER,
            dst_access_mask: vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE,
            old_layout: image.get_layout(),
            new_layout: vk::ImageLayout::GENERAL,
            image: image.get_handle(),
            subresource_range: range(image),
            ..Default::default()
        })
        .collect();
    for image in images {
        image.set_layout(vk::ImageLayout::GENERAL);
    }
    let info = vk::DependencyInfo {
        image_memory_barrier_count: barriers.len() as u32,
        p_image_memory_barriers: barriers.as_ptr(),
        ..Default::default()
    };
    // invariant: fn pointer from the device table; `barriers` and `info` are
    // locals that outlive the call, and the buffer is recording
    unsafe {
        (gpu.posts()
            .cmd_pipeline_barrier2
            .expect("vkCmdPipelineBarrier2"))(cmd.handle(), &info)
    };
}

fn bytes(width: u32, height: u32, format: vk::Format) -> usize {
    width as usize * height as usize * bytes_per_pixel(format)
}

/// Staging buffers recorded into a command buffer must outlive the submit:
/// Vulkan only reads them when the GPU reaches the copy. Every helper below
/// parks its buffer in the arena.
type Arena = Vec<Buffer>;

fn clear(gpu: &Gpu, cmd: &mut CommandBuffer, arena: &mut Arena, image: &Image) {
    let extent = image.get_extent();
    let staging = Buffer::new(
        &gpu.device,
        &vec![0u8; bytes(extent.width, extent.height, image.get_format())],
        vk::BufferUsageFlags::TRANSFER_SRC,
    )
    .expect("clear buffer");
    transfer_barrier(
        gpu,
        cmd,
        vk::ImageMemoryBarrier2 {
            src_stage_mask: vk::PipelineStageFlags2::ALL_COMMANDS,
            dst_stage_mask: vk::PipelineStageFlags2::COPY,
            dst_access_mask: vk::AccessFlags2::TRANSFER_WRITE,
            old_layout: image.get_layout(),
            new_layout: vk::ImageLayout::GENERAL,
            image: image.get_handle(),
            subresource_range: range(image),
            ..Default::default()
        },
    );
    copy_buffer_to_image(gpu, cmd, &staging, image);
    arena.push(staging);
    image.set_layout(vk::ImageLayout::GENERAL);
}

fn upload(gpu: &Gpu, cmd: &mut CommandBuffer, arena: &mut Arena, image: &Image, pattern: &[u8]) {
    let extent = image.get_extent();
    let size = bytes(extent.width, extent.height, image.get_format());
    let data: Vec<u8> = (0..size).map(|i| pattern[i % pattern.len()]).collect();
    let staging = Buffer::new(&gpu.device, &data, vk::BufferUsageFlags::TRANSFER_SRC)
        .expect("staging buffer");
    transfer_barrier(
        gpu,
        cmd,
        vk::ImageMemoryBarrier2 {
            src_stage_mask: vk::PipelineStageFlags2::ALL_COMMANDS,
            dst_stage_mask: vk::PipelineStageFlags2::COPY,
            dst_access_mask: vk::AccessFlags2::TRANSFER_WRITE,
            old_layout: image.get_layout(),
            new_layout: vk::ImageLayout::GENERAL,
            image: image.get_handle(),
            subresource_range: range(image),
            ..Default::default()
        },
    );
    copy_buffer_to_image(gpu, cmd, &staging, image);
    arena.push(staging);
    image.set_layout(vk::ImageLayout::GENERAL);
}

fn copy_buffer_to_image(gpu: &Gpu, cmd: &CommandBuffer, staging: &Buffer, image: &Image) {
    let extent = image.get_extent();
    let region = vk::BufferImageCopy {
        image_subresource: subresource(image),
        image_extent: vk::Extent3D {
            width: extent.width,
            height: extent.height,
            depth: 1,
        },
        ..Default::default()
    };
    // invariant: fn pointer from the device table; `region` and `staging`
    // outlive the call, the buffer holds exactly this extent, and the image
    // is in GENERAL
    let copy: vk::PFN_vkCmdCopyBufferToImage = gpu.proc(c"vkCmdCopyBufferToImage");
    unsafe {
        copy(
            cmd.handle(),
            staging.handle(),
            image.get_handle(),
            vk::ImageLayout::GENERAL,
            1,
            &region,
        )
    };
}

/// Record a copy of `image` into a host-visible staging buffer, to be mapped
/// once the submit has completed.
fn download(
    gpu: &Gpu,
    cmd: &mut CommandBuffer,
    arena: &mut Arena,
    image: &Image,
) -> (usize, usize) {
    let extent = image.get_extent();
    let size = bytes(extent.width, extent.height, image.get_format());
    let staging = Buffer::new(
        &gpu.device,
        &vec![0u8; size],
        vk::BufferUsageFlags::TRANSFER_DST,
    )
    .expect("readback buffer");
    transfer_barrier(
        gpu,
        cmd,
        vk::ImageMemoryBarrier2 {
            src_stage_mask: vk::PipelineStageFlags2::COMPUTE_SHADER,
            src_access_mask: vk::AccessFlags2::SHADER_WRITE,
            dst_stage_mask: vk::PipelineStageFlags2::COPY,
            dst_access_mask: vk::AccessFlags2::TRANSFER_READ,
            old_layout: vk::ImageLayout::GENERAL,
            new_layout: vk::ImageLayout::GENERAL,
            image: image.get_handle(),
            subresource_range: range(image),
            ..Default::default()
        },
    );
    let region = vk::BufferImageCopy {
        image_subresource: subresource(image),
        image_extent: vk::Extent3D {
            width: extent.width,
            height: extent.height,
            depth: 1,
        },
        ..Default::default()
    };
    // invariant: fn pointer from the device table; `region` and `staging`
    // outlive the call, and the staging buffer is large enough
    let copy: vk::PFN_vkCmdCopyImageToBuffer = gpu.proc(c"vkCmdCopyImageToBuffer");
    unsafe {
        copy(
            cmd.handle(),
            image.get_handle(),
            vk::ImageLayout::GENERAL,
            staging.handle(),
            1,
            &region,
        )
    };
    let index = arena.len();
    arena.push(staging);
    (index, size)
}

/// Map `buffer` and copy it out (after the submit that wrote it completed).
fn read_back(gpu: &Gpu, buffer: &Buffer, size: usize) -> Vec<u8> {
    let posts = gpu.posts();
    let mut dst: *mut u8 = std::ptr::null_mut();
    // invariant: fn pointer from the device table; the buffer is
    // HOST_VISIBLE|HOST_COHERENT and mapped here until the copy below
    let map = posts.map_memory.expect("vkMapMemory");
    let unmap = posts.unmap_memory.expect("vkUnmapMemory");
    unsafe {
        let res = map(
            gpu.device.handle(),
            buffer.get_memory(),
            0,
            size as u64,
            vk::MemoryMapFlags::empty(),
            (&mut dst as *mut *mut u8).cast(),
        );
        assert_eq!(res, vk::Result::SUCCESS, "map readback buffer");
        assert!(!dst.is_null(), "null mapping");
        let data = std::slice::from_raw_parts(dst, size).to_vec();
        unmap(gpu.device.handle(), buffer.get_memory());
        data
    }
}

/// One comparison result, with enough detail to tell rounding from a bug.
struct Report {
    /// Largest |error| seen, for the failure message.
    worst: f32,
    /// Largest amount by which a channel exceeds its own bound
    /// `absolute + relative * |value|` (for UNORM, the steps beyond
    /// `UNORM_STEPS`, in value units); positive means a violation.
    excess: f32,
    worst_at: usize,
    mean: f64,
    differing: usize,
    channels: usize,
    /// |error| bucketed by power of two, smallest first
    histogram: Vec<usize>,
}

/// Compare two readbacks of the same storage image, at the format's
/// tolerance.
fn compare(want: &[u8], got: &[u8], format: vk::Format, extent: vk::Extent2D) -> Report {
    compare_with(want, got, format, extent, tolerance(format))
}

/// `compare` at an explicit tolerance (a case may widen its format's).
fn compare_with(
    want: &[u8],
    got: &[u8],
    format: vk::Format,
    extent: vk::Extent2D,
    tol: Tolerance,
) -> Report {
    let texels = (extent.width * extent.height) as usize;
    let mut report = Report {
        worst: 0.0,
        excess: f32::NEG_INFINITY,
        worst_at: 0,
        mean: 0.0,
        differing: 0,
        channels: 0,
        histogram: vec![0; 24],
    };
    let mut sum = 0.0f64;
    // `steps` is the integer distance for UNORM formats, `None` for floats
    let mut check = |i: usize, a: f32, b: f32, steps: Option<u8>| {
        report.channels += 1;
        if a.is_nan() || b.is_nan() {
            // NaN must appear in both: a NaN that only one side produces is
            // the failure, whatever the tolerance
            if a.is_nan() != b.is_nan() {
                report.worst = f32::INFINITY;
                report.excess = f32::INFINITY;
                report.worst_at = i;
            }
            return;
        }
        if a == b || (a == 0.0 && b == 0.0) {
            // also equal for +0 and -0, which differ only in their sign bit
            return;
        }
        let err = (a - b).abs();
        let excess = match steps {
            Some(steps) => f32::from(steps.saturating_sub(UNORM_STEPS)) / 255.0,
            // Every channel is judged against its own bound, so a large value
            // is allowed a larger absolute error than a value near zero, as
            // the module comment describes.
            None => err - (tol.absolute + tol.relative * a.abs()),
        };
        if excess > report.excess {
            report.excess = excess;
            report.worst_at = i;
        }
        sum += err as f64;
        report.differing += 1;
        let bucket = if err == 0.0 {
            0
        } else {
            (err.log2().ceil() as i32 + 40).clamp(0, 23) as usize
        };
        report.histogram[bucket] += 1;
        report.worst = report.worst.max(err);
    };
    let mut i = 0;
    match format {
        vk::Format::R8_UNORM => {
            for texel in 0..texels {
                let (a, b) = (want[texel], got[texel]);
                check(
                    i,
                    f32::from(a) / 255.0,
                    f32::from(b) / 255.0,
                    Some(a.abs_diff(b)),
                );
                i += 1;
            }
        }
        vk::Format::R8G8B8A8_UNORM => {
            for texel in 0..texels {
                for c in 0..4 {
                    let at = texel * 4 + c;
                    let (a, b) = (want[at], got[at]);
                    check(
                        i,
                        f32::from(a) / 255.0,
                        f32::from(b) / 255.0,
                        Some(a.abs_diff(b)),
                    );
                    i += 1;
                }
            }
        }
        vk::Format::R16G16B16A16_SFLOAT => {
            for texel in 0..texels {
                for c in 0..4 {
                    let at = texel * 8 + c * 2;
                    let read = |d: &[u8]| f16_to_f32(u16::from_le_bytes([d[at], d[at + 1]]));
                    check(i, read(want), read(got), None);
                    i += 1;
                }
            }
        }
        other => panic!("no comparison for {other:?}"),
    }
    report.mean = if report.channels == 0 {
        0.0
    } else {
        sum / report.channels as f64
    };
    report
}

/// IEEE 754 binary16 -> binary32, by widening the fields. Spelled out because
/// `f16` is still unstable on the pinned nightly.
fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = (bits >> 10) & 0x1f;
    let mantissa = (bits & 0x3ff) as u32;
    let out = match (exp, mantissa) {
        (0, 0) => sign,
        // subnormal: renormalise into a normal float
        (0, m) => {
            let mut e = 127 - 15 + 1;
            let mut m = m;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | ((e as u32) << 23) | ((m & 0x3ff) << 13)
        }
        (0x1f, 0) => sign | 0x7f80_0000,
        (0x1f, _) => sign | 0x7fc0_0000,
        (e, m) => sign | (((e as u32) + 127 - 15) << 23) | (m << 13),
    };
    f32::from_bits(out)
}

/// Workgroup size of each shader, read from its `OpExecutionMode LocalSize`.
/// The harness cannot take it from `fgi::pass` because that table only lists
/// descriptor types.
fn workgroup(blob: &[u8]) -> (u32, u32, u32) {
    let words: Vec<u32> = blob
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    let mut i = 5;
    while i < words.len() {
        let (len, op) = ((words[i] >> 16) as usize, (words[i] & 0xffff) as u16);
        // OpExecutionMode, LocalSize
        if op == 16 && words[i + 2] == 17 {
            return (words[i + 3], words[i + 4], words[i + 5]);
        }
        i += len;
    }
    panic!("no LocalSize in the module");
}

/// The reference blob, or `None` when it has not been extracted yet (the
/// fixtures are gitignored: `cargo xtask extract` produces them).
fn reference(name: &str) -> Option<Vec<u8>> {
    match std::fs::read(format!("{FIXTURES}/{name}.spv")) {
        Ok(blob) => Some(blob),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        // a read error that is not a missing file is a real failure, not a
        // reason to skip the comparison
        Err(e) => panic!("read {FIXTURES}/{name}.spv: {e}"),
    }
}

/// The module the engine loads, as committed by `cargo xtask shaders`.
fn candidate(name: &str) -> Option<Vec<u8>> {
    std::fs::read(format!("{SHIPPED}/{name}.spv")).ok()
}

/// The GPU, or `None` (with the reason reported) when the test cannot run.
fn gpu() -> Option<Gpu> {
    let gpu = Gpu::open();
    if gpu.is_none() {
        require_gpu::skip("shader parity skipped: no usable Vulkan device");
    }
    gpu
}

/// Every blob against its rust-gpu build, one test per shader so a failure
/// names the shader and the others still run: every round of inputs, under
/// every constant-buffer variant.
fn check(name: &str) {
    let case = CASES
        .iter()
        .find(|c| c.name == name)
        .unwrap_or_else(|| panic!("{name} is not in CASES"));
    let Some(rust) = candidate(name) else {
        require_gpu::skip(&format!(
            "{name}: skipped, {SHIPPED}/{name}.spv missing (run `cargo xtask shaders`)"
        ));
        return;
    };
    let Some(blob) = reference(name) else {
        require_gpu::skip(&format!(
            "{name}: skipped, {FIXTURES}/{name}.spv missing (run `cargo xtask extract`)"
        ));
        return;
    };
    let Some(gpu) = gpu() else { return };

    let layout = bindings(&blob);
    let local = workgroup(&blob);
    // the rust-gpu module must declare the same resources: a binding that
    // moved would compare two different computations
    assert_eq!(
        layout,
        bindings(&rust),
        "{name}: descriptor layout differs between the blob and the rust-gpu build"
    );

    let sampled = layout
        .values()
        .filter(|k| **k == Kind::SampledImage)
        .count();
    let has_uniform = layout.values().any(|k| *k == Kind::UniformBuffer);
    let patterns = patterns(0x9e37_79b9, sampled);
    // distinct texel values each reference output reached, over every round
    // and variant, for `sanity`
    let mut seen: Vec<HashSet<Vec<u8>>> = vec![HashSet::new(); case.storage.len()];
    // see `Case::filter_step`; UNORM outputs keep their integer rule
    let filter_step = case.filter_step.then(|| gpu.filter_step());

    for (variant, payload) in variants(has_uniform) {
        let reference_rig = Rig::new(
            &gpu,
            case,
            &format!("{FIXTURES}/{name}.spv"),
            BLOB_ENTRY,
            &layout,
            &payload,
        );
        let rust_rig = Rig::new(
            &gpu,
            case,
            &format!("{SHIPPED}/{name}.spv"),
            name,
            &layout,
            &payload,
        );
        deterministic(
            name,
            variant,
            &gpu,
            case,
            &reference_rig,
            &inputs(&patterns, sampled, 0),
            local,
        );

        for round in 0..patterns.len() {
            let input = inputs(&patterns, sampled, round);
            let want = reference_rig.run(&gpu, case, &input, local);
            let got = rust_rig.run(&gpu, case, &input, local);
            assert_eq!(want.len(), got.len(), "{name}: output count");
            for (i, (a, b)) in want.iter().zip(&got).enumerate() {
                let (extent, format) = case.storage[i];
                seen[i].extend(
                    a.chunks(bytes_per_pixel(format))
                        .map(|t| texel_key(t, format)),
                );
                let mut tol = tolerance(format);
                if let Some(step) = filter_step
                    && !matches!(format, vk::Format::R8_UNORM | vk::Format::R8G8B8A8_UNORM)
                {
                    tol.absolute += step;
                }
                let report = compare_with(a, b, format, extent, tol);
                assert_report(
                    name,
                    variant,
                    round,
                    i,
                    extent,
                    &report,
                    f64::from(tol.mean),
                );
            }
        }
    }

    sanity(name, case, &seen);
}

fn assert_report(
    name: &str,
    variant: &str,
    round: usize,
    output: usize,
    extent: vk::Extent2D,
    report: &Report,
    mean_bound: f64,
) {
    // channels per texel, to turn the flat channel index into coordinates
    let per_texel = report.channels / (extent.width * extent.height) as usize;
    let texel = report.worst_at / per_texel.max(1);
    let x = texel as u32 % extent.width;
    let y = texel as u32 / extent.width;
    assert!(
        report.excess <= 0.0,
        "{name} ({variant}, round {round}, output {output}): a channel is {:.3e} over its bound \
         at texel ({x}, {y}) channel {}; worst |error| {:.3e}, {}/{} channels differ, mean \
         {:.3e}\nhistogram: {:?}",
        report.excess,
        report.worst_at % per_texel.max(1),
        report.worst,
        report.differing,
        report.channels,
        report.mean,
        report.histogram,
    );
    assert!(
        report.mean <= mean_bound,
        "{name} ({variant}, round {round}, output {output}): mean |error| {:.3e} over the bound \
         {:.3e}, which suggests a systematic offset rather than rounding\n\
         worst {:.3e}, histogram: {:?}",
        report.mean,
        mean_bound,
        report.worst,
        report.histogram,
    );
}

/// The same module and input twice must be bit-identical, or a difference
/// between the two builds could be noise of the harness itself.
fn deterministic(
    name: &str,
    variant: &str,
    gpu: &Gpu,
    case: &Case,
    rig: &Rig,
    input: &[Vec<u8>],
    local: (u32, u32, u32),
) {
    let want = rig.run(gpu, case, input, local);
    let again = rig.run(gpu, case, input, local);
    // the bytes, not `compare`: that does not count a NaN on one side only as
    // a differing channel, nor a zero whose sign flipped
    for (i, (a, b)) in want.iter().zip(&again).enumerate() {
        assert!(
            a == b,
            "{name} ({variant}): the same module and input twice must be bit-identical \
             (output {i})"
        );
    }
}

/// A texel as `sanity` counts it: for fp16, `-0` folded into `+0` and every
/// NaN into one, since `compare` treats those as equal, so an output that only
/// differs in them is still flat.
fn texel_key(texel: &[u8], format: vk::Format) -> Vec<u8> {
    if format != HALF {
        return texel.to_vec();
    }
    texel
        .chunks(2)
        .flat_map(|c| {
            let bits = match u16::from_le_bytes([c[0], c[1]]) {
                0x8000 => 0,
                b if b & 0x7c00 == 0x7c00 && b & 0x3ff != 0 => 0x7e00,
                b => b,
            };
            bits.to_le_bytes()
        })
        .collect()
}

/// Prove the comparison looked at real values before trusting it: every
/// reference output must have taken at least two distinct texel values over
/// all rounds and variants, unless the case lists it in `flat_outputs`. A
/// listed output that does vary fails too, so the list cannot go stale.
fn sanity(name: &str, case: &Case, seen: &[HashSet<Vec<u8>>]) {
    for &i in case.flat_outputs {
        assert!(
            i < case.storage.len(),
            "{name}: flat_outputs lists output {i}, the case has {}",
            case.storage.len()
        );
    }
    for (i, texels) in seen.iter().enumerate() {
        let flat = case.flat_outputs.contains(&i);
        assert!(
            flat || texels.len() >= 2,
            "{name}: output {i} holds a single value over every input and variant; the case \
             is not exercising it (list it in `flat_outputs` only if that is what the shader \
             computes)"
        );
        assert!(
            !flat || texels.len() < 2,
            "{name}: output {i} is listed in `flat_outputs` but takes {} distinct values; \
             remove it from the list",
            texels.len()
        );
    }
}

macro_rules! parity_tests {
    ($($name:ident => $shader:literal),* $(,)?) => {
        $(
            #[test]
            fn $name() {
                check($shader);
            }
        )*
    };
}

parity_tests! {
    parity_alpha0 => "alpha0",
    parity_alpha1 => "alpha1",
    parity_alpha2 => "alpha2",
    parity_alpha3 => "alpha3",
    parity_beta0 => "beta0",
    parity_beta1 => "beta1",
    parity_beta2 => "beta2",
    parity_beta3 => "beta3",
    parity_beta4 => "beta4",
    parity_delta0 => "delta0",
    parity_delta1 => "delta1",
    parity_delta2 => "delta2",
    parity_delta3 => "delta3",
    parity_delta4 => "delta4",
    parity_delta5 => "delta5",
    parity_delta6 => "delta6",
    parity_delta7 => "delta7",
    parity_delta8 => "delta8",
    parity_delta9 => "delta9",
    parity_gamma0 => "gamma0",
    parity_gamma1 => "gamma1",
    parity_gamma2 => "gamma2",
    parity_gamma3 => "gamma3",
    parity_gamma4 => "gamma4",
    parity_generate => "generate",
    parity_mipmaps => "mipmaps",
}

/// The case table must cover every shipped module, in both directions. When
/// the fixtures are not extracted yet, only the shipped side can be checked.
#[test]
fn cases_match_the_shipped_modules() {
    let mut module_names: Vec<String> = std::fs::read_dir(SHIPPED)
        .expect("read the shipped directory")
        .filter_map(|e| e.ok())
        .filter_map(|e| {
            let path = e.path();
            (path.extension()? == "spv").then(|| path.file_stem()?.to_str().map(str::to_owned))?
        })
        .collect();
    module_names.sort();
    let mut listed: Vec<String> = CASES.iter().map(|c| c.name.to_owned()).collect();
    listed.sort();
    assert_eq!(
        module_names, listed,
        "CASES and the shipped modules disagree"
    );

    let mut blobs: Vec<String> = match std::fs::read_dir(FIXTURES) {
        Ok(entries) => entries
            .filter_map(|e| e.ok())
            .filter_map(|e| {
                let path = e.path();
                (path.extension()? == "spv")
                    .then(|| path.file_stem()?.to_str().map(str::to_owned))?
            })
            .collect(),
        // the fixtures are gitignored: an absent directory means
        // `cargo xtask extract` has not run, not that the case table drifted.
        // Any other error is a real failure, not a reason to skip the check.
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Vec::new(),
        Err(e) => panic!("read {FIXTURES}: {e}"),
    };
    if blobs.is_empty() {
        eprintln!(
            "fixtures not extracted; fixture coverage not checked (run `cargo xtask extract`)"
        );
        return;
    }
    blobs.sort();
    assert_eq!(blobs, listed, "CASES and the extracted fixtures disagree");
}

/// The comparison itself, without a GPU: rounding within tolerance is
/// accepted, a real difference is not, and neither is a systematic offset
/// that stays under the per-channel bound everywhere.
mod comparison {
    use super::*;

    pub(super) fn fp16_values(values: &[f32]) -> Vec<u8> {
        let mut out = Vec::new();
        for v in values {
            out.extend_from_slice(&f32_to_f16(*v).to_le_bytes());
        }
        out
    }

    fn fp16(values: &[f32]) -> Vec<u8> {
        fp16_values(values)
    }

    pub(super) fn f32_to_f16(v: f32) -> u16 {
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xff) as i32;
        let mantissa = bits & 0x7f_ffff;
        if exp == 0 {
            return sign;
        }
        if exp == 0xff {
            return sign | 0x7c00 | (u16::from(mantissa != 0) * 0x200);
        }
        let e = exp - 127 + 15;
        if e >= 0x1f {
            return sign | 0x7c00;
        }
        if e <= 0 {
            return sign;
        }
        sign | ((e as u16) << 10) | ((mantissa >> 13) as u16)
    }

    const ONE: vk::Extent2D = vk::Extent2D {
        width: 1,
        height: 1,
    };

    #[test]
    fn identical_reads_clean() {
        let a = fp16(&[1.0, 0.5, -2.25, 3.0]);
        let report = compare(&a, &a, vk::Format::R16G16B16A16_SFLOAT, ONE);
        assert_eq!(report.differing, 0);
        assert_eq!(report.worst, 0.0);
    }

    #[test]
    fn one_last_bit_is_accepted() {
        let a = fp16(&[1.0, 0.5, -2.25, 3.0]);
        // 1.0 + 1 ULP at fp16 precision, i.e. the rounding difference a fused
        // multiply-add produces
        let b = fp16(&[1.000_976_6, 0.5, -2.25, 3.0]);
        let report = compare(&a, &b, vk::Format::R16G16B16A16_SFLOAT, ONE);
        assert!(report.differing > 0, "the ULP difference must be visible");
        let tol = tolerance(vk::Format::R16G16B16A16_SFLOAT);
        assert!(
            report.worst <= tol.absolute + tol.relative,
            "{report:?}",
            report = format_args!("{:?}", report.worst)
        );
    }

    #[test]
    fn a_real_difference_is_rejected() {
        let a = fp16(&[1.0, 0.5, -2.25, 3.0]);
        let b = fp16(&[1.5, 0.5, -2.25, 3.0]);
        let report = compare(&a, &b, vk::Format::R16G16B16A16_SFLOAT, ONE);
        let tol = tolerance(vk::Format::R16G16B16A16_SFLOAT);
        assert!(report.worst > tol.absolute + tol.relative);
        assert_eq!(report.worst_at, 0, "the worst channel is reported");
    }

    #[test]
    fn unorm_one_step_is_accepted_and_two_are_not() {
        let a = vec![128u8, 64, 200, 10];
        let one = vec![129u8, 64, 200, 10];
        let two = vec![130u8, 64, 200, 10];
        let r = compare(&a, &one, vk::Format::R8G8B8A8_UNORM, ONE);
        assert!(r.excess <= 0.0, "one step: excess {}", r.excess);
        let r = compare(&a, &two, vk::Format::R8G8B8A8_UNORM, ONE);
        assert!(r.excess > 0.0, "two steps: excess {}", r.excess);
    }

    /// Every neighbouring pair of 8-bit values is one step apart, including
    /// the ones whose f32 difference `a / 255 - b / 255` lands a hair above
    /// `1.0 / 255.0`: a correct shader must not fail on where the rounding
    /// happened to land.
    #[test]
    fn every_unorm_one_step_pair_is_accepted() {
        for low in 0..=254u8 {
            for (a, b) in [(low, low + 1), (low + 1, low)] {
                let r = compare(&[a], &[b], vk::Format::R8_UNORM, ONE);
                assert!(r.excess <= 0.0, "R8 {a} vs {b}: excess {}", r.excess);
                let r = compare(
                    &[a, 0, 0, 0],
                    &[b, 0, 0, 0],
                    vk::Format::R8G8B8A8_UNORM,
                    ONE,
                );
                assert!(r.excess <= 0.0, "RGBA8 {a} vs {b}: excess {}", r.excess);
            }
        }
    }

    #[test]
    fn a_systematic_offset_is_caught_by_the_mean() {
        // In fp32 every channel is off by a hair, all in the same direction:
        // each stays under the per-channel bound, but rounding never looks
        // like this, and the mean is what says so.
        // 4.0 has fp16 ULP 0.00390625, so a 0.004 shift is one step: under
        // the per-channel bound (1e-5 + 1e-3 * 4 = 4.1e-3), far over the mean
        let a = fp16(&[4.0, 4.0, 4.0, 4.0]);
        let b = fp16(&[4.004, 4.004, 4.004, 4.004]);
        let tol = tolerance(vk::Format::R16G16B16A16_SFLOAT);
        let report = compare(&a, &b, vk::Format::R16G16B16A16_SFLOAT, ONE);
        assert!(
            report.worst <= tol.absolute + tol.relative * 4.0,
            "under the per-channel bound: {}",
            report.worst
        );
        assert!(
            report.mean > f64::from(tol.mean),
            "mean {} is not caught by the mean bound {}",
            report.mean,
            tol.mean
        );
    }

    #[test]
    fn zero_signs_and_nan_are_handled() {
        let plus = fp16(&[0.0, 0.0, 0.0, 0.0]);
        let minus = fp16(&[-0.0, 0.0, 0.0, 0.0]);
        assert_eq!(
            compare(&plus, &minus, vk::Format::R16G16B16A16_SFLOAT, ONE).differing,
            0
        );

        let nan = fp16(&[f32::NAN, 0.0, 0.0, 0.0]);
        let num = fp16(&[1.0, 0.0, 0.0, 0.0]);
        assert_eq!(
            compare(&nan, &nan, vk::Format::R16G16B16A16_SFLOAT, ONE).differing,
            0
        );
        let report = compare(&nan, &num, vk::Format::R16G16B16A16_SFLOAT, ONE);
        assert_eq!(
            report.worst,
            f32::INFINITY,
            "a NaN on one side only is a failure"
        );
    }

    /// `sanity` must not count an output as varying because of zero signs or
    /// NaN payloads, which `compare` does not tell apart.
    #[test]
    fn sanity_folds_zero_signs_and_nans() {
        let key = |v: &[u16]| {
            let bytes: Vec<u8> = v.iter().flat_map(|b| b.to_le_bytes()).collect();
            texel_key(&bytes, HALF)
        };
        assert_eq!(key(&[0x0000, 0x7e00, 0, 0]), key(&[0x8000, 0xfc01, 0, 0]));
        assert_ne!(
            key(&[0x7c00, 0, 0, 0]),
            key(&[0xfc00, 0, 0, 0]),
            "±inf differ"
        );
        assert_ne!(key(&[0x3c00, 0, 0, 0]), key(&[0x0000, 0, 0, 0]));
    }

    #[test]
    fn f16_widening_round_trips() {
        // 1e-5 is subnormal in fp16 and rounds to zero; the values here are
        // all exactly representable
        for v in [0.0f32, 0.5, 1.0, -2.25, 3.0, 65504.0, 0.000_976_562_5] {
            let bits = f32_to_f16(v);
            assert_eq!(f16_to_f32(bits), v, "round trip of {v}");
        }
        assert!(f16_to_f32(f32_to_f16(f32::NAN)).is_nan());
        assert_eq!(f16_to_f32(f32_to_f16(f32::INFINITY)), f32::INFINITY);
    }
    /// The fp16 bound has to admit the format's own rounding, and still
    /// reject what a wrong operation, coordinate or swizzle produces.
    #[test]
    fn fp16_bound_admits_rounding_but_not_mistakes() {
        let a = fp16(&[0.7, 0.7, 0.7, 0.7]);
        // one fp16 step at 0.7: what a fused multiply-add can legitimately cost
        let rounding = fp16(&[0.700_7, 0.7, 0.7, 0.7]);
        let r = compare(&a, &rounding, vk::Format::R16G16B16A16_SFLOAT, ONE);
        assert!(
            r.excess <= 0.0,
            "rounding must be accepted, excess {}",
            r.excess
        );

        // a wrong operand: about a percent off, far above any rounding
        let mistake = fp16(&[0.707, 0.7, 0.7, 0.7]);
        let r = compare(&a, &mistake, vk::Format::R16G16B16A16_SFLOAT, ONE);
        assert!(r.excess > 0.0, "a 1% error must be rejected");

        // a swapped channel, the other classic transcription bug
        let swapped = fp16(&[0.7, 0.7, 1.4, 0.7]);
        let r = compare(&a, &swapped, vk::Format::R16G16B16A16_SFLOAT, ONE);
        assert!(r.excess > 0.0, "a swapped channel must be rejected");
    }
}
