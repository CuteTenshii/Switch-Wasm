//! The guest page table's geometry, which emitted code walks inline. The core's
//! `Memory` is built to the same numbers and asserts that it is.

pub const PAGE_SIZE: usize = 4096;
pub const PAGE_BITS: u32 = 12;
/// The guest address space a 64-bit application gets.
pub const ADDRESS_BITS: u32 = 39;
/// Pages per table block (2 MiB), the unit the top-level table points at.
pub const BLOCK_BITS: u32 = 9;
pub const BLOCK_PAGES: usize = 1 << BLOCK_BITS;
/// Entries in the top-level table.
pub const BLOCK_COUNT: usize = 1 << (ADDRESS_BITS - PAGE_BITS - BLOCK_BITS);
