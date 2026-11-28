//! The A64 and A32 block caches, and running their blocks on the core.
//!
//! `switch_jit` translates guest code into blocks and writes hot ones out as
//! wasm. [`exec`] runs blocks without re-decoding, entering the emitted form
//! once a host has compiled it; anything without an op falls back to the
//! interpreter. [`cache`] drops blocks whose pages a store touched.

mod a32;
mod cache;
mod difftest;
mod exec;
mod layout;

use switch_jit::{emit, host, ir};

pub use cache::JitStats;
pub use exec::HOT;
pub use switch_jit::{
    a32_emits, a32_translates, defers, emits, has_jit_host, set_jit_host, simd_probe,
    tail_call_probe, translates, writes_exit, Entry, JitHost, Layout, Refused, LEFT,
};

pub(in crate::cpu) use cache::Jit;
