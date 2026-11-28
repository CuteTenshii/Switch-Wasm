//! Advanced SIMD immediates.

/// The `VMOV`/`VMVN` modified immediate, expanded by `cmode`.
pub fn modified_immediate(cmode: u32, op: u32, imm8: u32) -> Option<u64> {
    let byte = u64::from(imm8);
    let replicate32 = |v: u64| v | (v << 32);
    let replicate16 = |v: u64| {
        let v = v | (v << 16);
        v | (v << 32)
    };
    Some(match (cmode >> 1, cmode & 1, op) {
        (0b000, _, _) => replicate32(byte),
        (0b001, _, _) => replicate32(byte << 8),
        (0b010, _, _) => replicate32(byte << 16),
        (0b011, _, _) => replicate32(byte << 24),
        (0b100, _, _) => replicate16(byte),
        (0b101, _, _) => replicate16(byte << 8),
        (0b110, 0, _) => replicate32((byte << 8) | 0xFF),
        (0b110, 1, _) => replicate32((byte << 16) | 0xFFFF),
        (0b111, 0, 0) => replicate16(byte | byte << 8),
        (0b111, 0, 1) => {
            // Each bit of the byte becomes a whole byte of the result.
            let mut out = 0u64;
            for i in 0..8 {
                if byte & (1 << i) != 0 {
                    out |= 0xFFu64 << (8 * i);
                }
            }
            out
        }
        (0b111, 1, 0) => {
            // A single-precision float built the VFP way, replicated.
            let bits = ((byte & 0x80) << 24)
                | ((!(byte >> 6) & 1) << 30)
                | (if byte & 0x40 != 0 { 0x1F } else { 0 } << 25)
                | ((byte & 0x3F) << 19);
            replicate32(u64::from(bits as u32))
        }
        _ => return None,
    })
}
