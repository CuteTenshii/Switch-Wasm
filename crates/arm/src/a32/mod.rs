//! AArch32 encodings: the barrel shifter, load/store addressing, the VFP and NEON immediates,
//! and a disassembler.

pub mod disasm;
pub mod loadstore;
pub mod neon;
pub mod shift;
pub mod vfp;
