//! switch-formats: the Nintendo Switch container formats, read through [`source::ByteSource`]
//! so an image larger than memory is parsed on demand. Failures are `Err(String)` messages.

pub mod bktr;
pub mod bucket;
pub mod compressed;
pub mod crypto;
pub mod error;
pub mod keys;
pub mod lz4;
pub mod nca;
pub mod nsp;
pub mod romfs;
pub mod source;
pub mod sparse;
pub mod ticket;
pub mod vfs;
pub mod xci;
