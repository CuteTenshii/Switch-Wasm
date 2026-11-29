//! switch-arm: the ARM encoding helpers the interpreter and the JIT share,
//! with no emulator state: bit manipulation, access and system-op classes,
//! the register-slot layout, the A32 immediates, and the A64 and A32
//! disassemblers that traces print with.

pub mod a32;
pub mod bits;
pub mod disasm;
pub mod fp;
pub mod loadstore;
pub mod regs;
pub mod system;
