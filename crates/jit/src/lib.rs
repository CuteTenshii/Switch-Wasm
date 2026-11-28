//! switch-jit: the block translator and its wasm emitter.
//!
//! [`decode`] translates A64 guest code into [`ir::Block`]s and [`a32`] does
//! the same for AArch32; [`emit`] writes hot regions out as wasm modules that
//! reach guest state through a [`Layout`], and [`host`] is where the embedder
//! compiles and releases them. Running blocks, caching them and dropping them
//! when guest code changes is the core's job: nothing here holds emulator state.

pub mod a32;
pub mod chain;
pub mod decode;
pub mod emit;
pub mod host;
pub mod ir;
pub mod page;
mod wasm;

pub use a32::a32_translates;
pub use chain::{Chain, CHAIN_SLOTS};
pub use decode::translates;
pub use emit::{
    a32_emits, defers, emits, simd_probe, tail_call_probe, writes_exit, Layout, Refused, LEFT,
};
pub use host::{has_jit_host, set_jit_host, Entry, JitHost};

/// Where the translators read guest code from.
pub trait CodeSource {
    /// The instruction word at `pc`, or `None` when it cannot be fetched.
    fn word(&self, pc: u32) -> Option<u32>;
}
