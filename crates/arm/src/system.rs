//! The A64 system instruction classes: MRS/MSR, barriers, hints and `DC ZVA`.

use crate::regs::zr_write_slot;

/// The generic timer's rate, which `nn::os::GetSystemTickFrequency` hardcodes.
pub const TICK_HZ: u32 = 19_200_000;

/// The system register an `MRS`/`MSR` names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SysReg {
    Nzcv,
    Tpidr,
    /// `TPIDRRO_EL0`, the TLS base. An EL0 `MSR` to it is ignored.
    TpidrRo,
    Fpcr,
    Fpsr,
    /// `CNTPCT_EL0` and `CNTVCT_EL0`: the clock `nn::os::GetSystemTick` reads.
    SystemTick,
    /// A constant register; writes are dropped. Values fit in 32 bits.
    Fixed(u32),
}

impl SysReg {
    // Literals are grouped as op0_op1_CRn_CRm_op2.
    fn of(insn: u32) -> SysReg {
        let op0 = (insn >> 19) & 0b11;
        let op1 = (insn >> 16) & 0b111;
        let crn = (insn >> 12) & 0xF;
        let crm = (insn >> 8) & 0xF;
        let op2 = (insn >> 5) & 0b111;
        match (op0 << 14) | (op1 << 11) | (crn << 7) | (crm << 3) | op2 {
            0b11_011_0100_0010_000 => SysReg::Nzcv,
            // TPIDR_EL0 (3:3:13:0:2): freely writable by guest code.
            0b11_011_1101_0000_010 => SysReg::Tpidr,
            0b11_011_1101_0000_011 => SysReg::TpidrRo,
            // FPCR (3:3:4:4:0) and FPSR (3:3:4:4:1).
            0b11_011_0100_0100_000 => SysReg::Fpcr,
            0b11_011_0100_0100_001 => SysReg::Fpsr,
            // DCZID_EL0: BS=4, a 64-byte `DC ZVA` block.
            0b11_011_0000_0000_111 => SysReg::Fixed(4),
            // CTR_EL0: the Cortex-A57 value, 64-byte cache lines and ERG/CWG.
            0b11_011_0000_0000_001 => SysReg::Fixed(0x8444_C004),
            // CNTFRQ_EL0 (3:3:14:0:0), CNTPCT_EL0 (…:1) and CNTVCT_EL0 (…:2).
            0b11_011_1110_0000_000 => SysReg::Fixed(TICK_HZ),
            0b11_011_1110_0000_001 | 0b11_011_1110_0000_010 => SysReg::SystemTick,
            _ => SysReg::Fixed(0),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SysOp {
    /// A hint, barrier, cache op or PSTATE-immediate write with no effect.
    Nop,
    /// `MRS Xt, <sysreg>`. `rd` is a resolved register-file slot.
    Mrs { rd: u8, reg: SysReg },
    /// `MSR <sysreg>, Xt`.
    Msr { rt: u8, reg: SysReg },
    /// The one `MSR` immediate form that has an effect.
    MsrNzcvImm { imm: u8 },
    /// `DC ZVA Xt`: zero the 64-byte block Xt points into.
    DcZva { rt: u8 },
    /// `CLREX`: clear the local exclusive monitor.
    ClearExclusive,
    /// `DMB`/`DSB`: order memory against the other cores.
    Barrier,
    /// An encoding this does not place. The caller reports it.
    Unhandled,
}

impl SysOp {
    pub fn of(insn: u32) -> SysOp {
        // HINT and barriers: CRn == 0011 is CLREX (op2 010), DSB (100), DMB (101), ISB (110).
        if (insn >> 16) & 0xFFFF == 0xD503 {
            if (insn >> 12) & 0xF == 0b0011 {
                match (insn >> 5) & 0b111 {
                    0b010 => return SysOp::ClearExclusive,
                    0b100 | 0b101 => return SysOp::Barrier,
                    _ => {}
                }
            }
            return SysOp::Nop;
        }
        let l = (insn >> 21) & 1;
        let op0 = (insn >> 19) & 0b11;
        let op1 = (insn >> 16) & 0b111;
        let crn = (insn >> 12) & 0xF;
        let crm = (insn >> 8) & 0xF;
        let op2 = (insn >> 5) & 0b111;
        let rt = (insn & 0x1F) as u8;

        if l == 1 {
            return SysOp::Mrs {
                rd: zr_write_slot(rt),
                reg: SysReg::of(insn),
            };
        }
        if op0 == 0 {
            // MSR (immediate). Only the PSTATE write has an effect.
            return match (op1, crn, crm, op2) {
                (0b010 | 0b011, 0b0100, 0b0010, 0b000) => SysOp::MsrNzcvImm {
                    imm: ((insn >> 8) & 0xF) as u8,
                },
                _ => SysOp::Nop,
            };
        }
        if op0 == 1 && crn == 7 {
            if op1 == 3 && crm == 4 && op2 == 1 {
                return SysOp::DcZva { rt };
            }
            return SysOp::Nop;
        }
        if op0 == 2 || op0 == 3 {
            return SysOp::Msr {
                rt,
                reg: SysReg::of(insn),
            };
        }
        SysOp::Unhandled
    }
}
