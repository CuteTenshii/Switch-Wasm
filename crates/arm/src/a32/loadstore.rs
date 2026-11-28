//! The addressing fields of an A32 load or store.

/// The addressing common to every A32 load and store: which registers, which way, and when the base moves.
#[derive(Debug, Clone, Copy)]
pub struct Access {
    pub rn: u8,
    pub rt: u8,
    pub load: bool,
    pub pre: bool,
    pub add: bool,
    pub wb: bool,
}

impl Access {
    pub fn of(insn: u32) -> Access {
        Access {
            rn: ((insn >> 16) & 0xF) as u8,
            rt: ((insn >> 12) & 0xF) as u8,
            load: (insn >> 20) & 1 != 0,
            pre: (insn >> 24) & 1 != 0,
            add: (insn >> 23) & 1 != 0,
            wb: (insn >> 21) & 1 != 0,
        }
    }

    /// Whether the base register is written: post-indexed forms always are.
    pub fn writes_base(self) -> bool {
        !self.pre || self.wb
    }
}
