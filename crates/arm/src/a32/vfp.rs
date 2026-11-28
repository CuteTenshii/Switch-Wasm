//! VFP immediates.

/// `VFPExpandImm` for a double.
pub fn expand_imm_f64(imm8: u32) -> u64 {
    let sign = u64::from((imm8 >> 7) & 1) << 63;
    let top = u64::from(!(imm8 >> 6) & 1) << 62;
    let fill = if (imm8 >> 6) & 1 != 0 { 0xFFu64 } else { 0 } << 54;
    let mantissa = u64::from(imm8 & 0x3F) << 48;
    sign | top | fill | mantissa
}

/// `VFPExpandImm` for a single.
pub fn expand_imm_f32(imm8: u32) -> u32 {
    let sign = ((imm8 >> 7) & 1) << 31;
    let top = (!(imm8 >> 6) & 1) << 30;
    let fill = if (imm8 >> 6) & 1 != 0 { 0x1Fu32 } else { 0 } << 25;
    let mantissa = (imm8 & 0x3F) << 19;
    sign | top | fill | mantissa
}
