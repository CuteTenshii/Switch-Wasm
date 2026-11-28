//! The A64 load/store access kinds, shared by the interpreter and the JIT.

use crate::regs::zr_write_slot;

/// What a load/store does to its base register.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Wb {
    /// No writeback: the access is at `base + offset`.
    None,
    /// Pre-index: the access is at `base + offset`, which is also written back.
    Pre,
    /// Post-index: the access is at `base`, and `base + offset` is written back.
    Post,
}

/// A load or store's width, direction and sign-extension, from `size`:`opc`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Acc {
    Store8,
    Store16,
    Store32,
    Store64,
    Load8,
    Load16,
    Load32,
    Load64,
    /// Sign-extending loads into a 64-bit register (`opc == 10`).
    LoadS8,
    LoadS16,
    LoadS32,
    /// Sign-extending loads into a W register (`opc == 11`); the top half is zeroed.
    LoadS8To32,
    LoadS16To32,
    /// `PRFM`: no effect, but the addressing mode's writeback still happens.
    Prefetch,
}

impl Acc {
    pub fn writes_rt(self) -> bool {
        !matches!(
            self,
            Acc::Store8 | Acc::Store16 | Acc::Store32 | Acc::Store64 | Acc::Prefetch
        )
    }

    /// `size == 11` with `opc == 1x` is `PRFM`, not a sign-extending load.
    pub fn of(sz: u8, opc: u8) -> Acc {
        if sz == 0b11 && opc >= 0b10 {
            return Acc::Prefetch;
        }
        match (opc, sz) {
            (0b00, 0b00) => Acc::Store8,
            (0b00, 0b01) => Acc::Store16,
            (0b00, 0b10) => Acc::Store32,
            (0b00, _) => Acc::Store64,
            (0b01, 0b00) => Acc::Load8,
            (0b01, 0b01) => Acc::Load16,
            (0b01, 0b10) => Acc::Load32,
            (0b01, _) => Acc::Load64,
            (0b10, 0b00) => Acc::LoadS8,
            (0b10, 0b01) => Acc::LoadS16,
            (0b11, 0b00) => Acc::LoadS8To32,
            (0b11, 0b01) => Acc::LoadS16To32,
            (_, _) => Acc::LoadS32,
        }
    }
}

/// How a register-offset load/store extends its index register.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ext {
    /// `UXTW`: the low 32 bits, zero-extended.
    Uxtw,
    /// `SXTW`: the low 32 bits, sign-extended.
    Sxtw,
    /// `LSL`, `UXTX` and `SXTX`.
    None,
}

impl Ext {
    /// `None` for the undefined `option` encodings.
    pub fn of(option: u8) -> Option<Ext> {
        match option {
            0b010 => Some(Ext::Uxtw),
            0b110 => Some(Ext::Sxtw),
            0b011 | 0b111 => Some(Ext::None),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PairKind {
    Load32,
    /// `LDPSW`: two words, each sign-extended to 64 bits.
    Load32Sext,
    Load64,
    Store32,
    Store64,
    /// SIMD&FP `LDP`/`STP` of Q registers; Rt and Rt2 index `vregs`.
    LoadQ,
    StoreQ,
}

impl PairKind {
    pub fn loads(self) -> bool {
        matches!(
            self,
            PairKind::Load32 | PairKind::Load32Sext | PairKind::Load64 | PairKind::LoadQ
        )
    }

    pub fn vector(self) -> bool {
        matches!(self, PairKind::LoadQ | PairKind::StoreQ)
    }
}

/// The slot `Rt` names, which depends on whether the access writes it.
#[inline]
pub fn rt_slot(rt: u32, acc: Acc) -> u8 {
    if acc.writes_rt() {
        zr_write_slot(rt as u8)
    } else {
        (rt & 0x1F) as u8
    }
}

#[inline]
pub fn pair_slot(rt: u32, kind: PairKind) -> u8 {
    if kind.loads() && !kind.vector() {
        zr_write_slot(rt as u8)
    } else {
        (rt & 0x1F) as u8
    }
}
