//! switch-arm: the ARM encoding helpers the interpreter and the JIT share,
//! with no emulator state: bit manipulation, access and system-op classes,
//! the register-slot layout and the A32 immediates.

pub mod a32;
pub mod bits;
pub mod fp;
pub mod loadstore;
pub mod regs;
pub mod system;
