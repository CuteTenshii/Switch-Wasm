//! The messages this crate's `Err(String)`s carry, worded alike wherever they come from.

/// A buffer ended before a declared structure was complete.
pub fn truncated(what: String, expected: usize, got: usize) -> String {
    format!("{what}: expected at least {expected} bytes, got {got}")
}

/// A magic value did not match the expected format magic.
pub fn bad_magic(what: String, found: u32) -> String {
    format!("{what}: bad magic 0x{found:08x}")
}

/// A PFS0 string-table entry pointed outside the table.
pub fn bad_string_table(index: usize, offset: usize) -> String {
    format!("PFS0 string table: entry {index} name offset {offset} out of range")
}

/// A PFS0 file entry claimed an extent beyond the image.
pub fn file_out_of_bounds(
    index: usize,
    name: String,
    offset: u64,
    size: u64,
    image_size: u64,
) -> String {
    format!(
        "PFS0 file {index} ('{name}'): range [{offset:#x}, {:#x}) exceeds image size {image_size}",
        offset + size
    )
}

/// Like [`truncated`], but with `u64` offsets for containers past 4 GiB.
pub fn out_of_range(what: String, start: u64, end: u64, available: u64) -> String {
    format!("{what}: range [{start:#x}, {end:#x}) exceeds the {available} bytes available")
}

/// An allocation larger than this target allows (`isize::MAX` on wasm32).
pub fn too_large(what: String, len: u64, max: u64) -> String {
    format!(
        "{what} is {len} bytes, larger than the {max} bytes this build can hold in memory at once"
    )
}

/// The host's copy of a container file could not be read.
pub fn io(msg: String) -> String {
    format!("read failed: {msg}")
}

/// Arithmetic overflow while computing an address or extent.
pub fn overflow() -> String {
    "arithmetic overflow".to_string()
}

/// An NCA body couldn't be decrypted or extracted.
pub fn nca(msg: String) -> String {
    format!("NCA: {msg}")
}

/// A RomFS image couldn't be walked.
pub fn rom_fs(msg: String) -> String {
    format!("RomFS: {msg}")
}

/// An ES ticket couldn't be parsed or its title key decrypted.
pub fn ticket(msg: String) -> String {
    format!("ticket: {msg}")
}

/// A cartridge image's partitions could not be walked.
pub fn xci(msg: String) -> String {
    format!("XCI: {msg}")
}
