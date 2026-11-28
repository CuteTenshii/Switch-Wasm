//! The scalar floating-point encoding classes.

/// Which scalar floating-point form an encoding is, from [`fp_form`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FpForm {
    MovImm,
    /// The 1-source group: `FCVT`, `FMOV` register-to-register, `FABS`, ...
    OneSource,
    /// `FMOV` between a general-purpose register and a vector lane.
    MovReg,
    IntConv,
    FixedConv,
    /// The scalar integer compare-to-zero forms.
    CmpZero,
    /// The 3-source fused multiply-adds.
    ThreeSource,
    /// The 2-source arithmetic, the compares and the conditional forms.
    DataProc,
    None,
}

/// Classify a scalar FP encoding with no side effects. The test order matters:
/// fixed-point conversions before the `sf`-inclusive guard, 3-source before `00011110`.
pub fn fp_form(insn: u32) -> FpForm {
    // FMOV (immediate): imm8 = bits[20:13], type in bits[23:22].
    if ((insn >> 24) & 0xFF) == 0b00011110
        && ((insn >> 21) & 1) == 1
        && ((insn >> 10) & 0b111) == 0b100
        && ((insn >> 5) & 0x1F) == 0
    {
        return FpForm::MovImm;
    }
    // 1-source: opcode in bits[20:15], so bits[15:10] is not one field.
    if ((insn >> 24) & 0xFF) == 0b00011110
        && ((insn >> 21) & 1) == 1
        && ((insn >> 10) & 0x1F) == 0b10000
    {
        return FpForm::OneSource;
    }
    // FMOV (register) between GPR and vector lane; bits[21:16] select direction/size.
    if ((insn >> 24) & 0x7F) == 0b0011110
        && ((insn >> 10) & 0x3F) == 0
        && (matches!((insn >> 16) & 0x3F, 0b100110 | 0b100111)
            || (insn >> 22) & 0x3FF == 0b10_0111_1010 && (insn >> 17) & 0x1F == 0b10111)
    {
        return FpForm::MovReg;
    }
    // FP <-> integer: rmode bits[20:19] and opcode bits[18:16] are separate fields
    // (folding in the fixed bit21 misdecodes e.g. `ucvtf d0, x1`).
    if ((insn >> 24) & 0x7F) == 0b0011110 && ((insn >> 21) & 1) == 1 && ((insn >> 10) & 0x3F) == 0 {
        return FpForm::IntConv;
    }
    // FP <-> fixed-point (bit21 = 0); must precede the bit31-inclusive guard below.
    if ((insn >> 24) & 0x7F) == 0b0011110 && ((insn >> 21) & 1) == 0 {
        return FpForm::FixedConv;
    }
    // CMGE/CMGT/CMLE/CMLT <Dd>, <Dn>, #0, producing an all-ones/all-zeros mask.
    if ((insn >> 31) & 1) == 0
        && ((insn >> 30) & 0b11) == 0b01
        && ((insn >> 25) & 0b1111) == 0b1111
        && ((insn >> 21) & 0xF) == 0b0111
        && ((insn >> 16) & 0x1F) == 0
    {
        return FpForm::CmpZero;
    }
    // 3-source fused ops have their own top byte `00011111`.
    if ((insn >> 24) & 0xFF) == 0b00011111 {
        return FpForm::ThreeSource;
    }
    // 2-source data processing; bit23 = 1 (half precision) is out of scope.
    if ((insn >> 24) & 0xFF) == 0b00011110 && ((insn >> 23) & 1) == 0 {
        return FpForm::DataProc;
    }
    FpForm::None
}
