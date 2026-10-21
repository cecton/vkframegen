//! rust-gpu compute shaders of the fgi engine, one entry point per module,
//! named after the shader (`alpha0` … `mipmaps`). The shader modules are
//! generated (and gitignored): `cargo xtask transpile` writes them from the
//! reference SPIR-V blobs that `cargo xtask extract` takes out of the DLL;
//! `ops` holds the hand-written primitives they share.

#![no_std]
#![cfg_attr(target_arch = "spirv", feature(asm_experimental_arch))]

pub mod ops;

pub mod alpha0;
pub mod alpha1;
pub mod alpha2;
pub mod alpha3;
pub mod beta0;
pub mod beta1;
pub mod beta2;
pub mod beta3;
pub mod beta4;
pub mod delta0;
pub mod delta1;
pub mod delta2;
pub mod delta3;
pub mod delta4;
pub mod delta5;
pub mod delta6;
pub mod delta7;
pub mod delta8;
pub mod delta9;
pub mod gamma0;
pub mod gamma1;
pub mod gamma2;
pub mod gamma3;
pub mod gamma4;
pub mod generate;
pub mod mipmaps;
