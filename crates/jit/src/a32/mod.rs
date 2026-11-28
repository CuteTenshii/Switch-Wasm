//! The A32 translator's blocks: pre-decoded ARM instructions, ending at the
//! first instruction that can write the PC.
//!
//! The same shape as the A64 side: [`decode`] turns each instruction into an
//! [`Op`] the core runs through the interpreter's helpers, and the emitter
//! writes a leading run of them out as wasm.

pub mod decode;

pub use decode::{a32_translates, translate};

use crate::host;
use crate::ir::Code;
use std::cell::Cell;
use switch_arm::a32::loadstore::Access;

/// The condition field of an instruction that always runs.
pub const ALWAYS: u8 = 0xE;

/// The second operand of a data-processing instruction, with the shifter's
/// immediate cases settled at translation.
#[derive(Debug, Clone, Copy)]
pub enum Operand {
    /// A rotated immediate; C comes from its top bit.
    Imm(u32),
    /// An unrotated immediate, which leaves C alone.
    ImmKeep(u32),
    /// `rm` shifted by a constant: `ty` is the shift type, 4 for `RRX`.
    RegImm { rm: u8, ty: u8, amount: u8 },
    /// `rm` shifted by the bottom byte of `rs`.
    RegReg { rm: u8, ty: u8, rs: u8 },
}

/// The offset of a load or store.
#[derive(Debug, Clone, Copy)]
pub enum Offset {
    Imm(u16),
    /// `rm` shifted by a constant.
    Reg {
        rm: u8,
        ty: u8,
        amount: u8,
    },
}

#[derive(Debug, Clone, Copy)]
pub enum Kind {
    Nop,
    /// An instruction the translator has no op for; it never writes the PC.
    Interpret {
        insn: u32,
    },
    Dp {
        opcode: u8,
        set_flags: bool,
        rd: u8,
        rn: u8,
        operand: Operand,
    },
    /// `LDR`, `STR`, `LDRB` and `STRB`.
    Single {
        access: Access,
        byte: bool,
        offset: Offset,
    },
    /// The halfword, signed and doubleword forms; `sh` is bits 6:5.
    Extra {
        access: Access,
        sh: u8,
        offset: Offset,
    },
    /// `MOVW` and `MOVT`: the halfword into the low half, or the high half over the low.
    MoveWide {
        rd: u8,
        imm: u16,
        top: bool,
    },
    /// `SXTB`, `SXTH`, `UXTB` and `UXTH` of `rm` rotated right by `rotate` bits, added to `rn` unless it is 15.
    Extend {
        rd: u8,
        rn: u8,
        rm: u8,
        rotate: u8,
        signed: bool,
        halfword: bool,
    },
    /// `SXTB16` and `UXTB16` of `rm` rotated right by `rotate` bits, added lane by lane to `rn` unless it is 15.
    Extend16 {
        rd: u8,
        rn: u8,
        rm: u8,
        rotate: u8,
        signed: bool,
    },
    /// `BFI`, or `BFC` when `rn` is 15: the bits of `mask` of `rd` replaced by `rn << lsb`.
    BitfieldInsert {
        rd: u8,
        rn: u8,
        lsb: u8,
        mask: u32,
    },
    /// `MUL`, `MLA`, `MLS` and the long forms; `op` is bits 23:21. The short forms write `rd_hi`.
    Multiply {
        op: u8,
        set_flags: bool,
        rd_hi: u8,
        rd_lo: u8,
        rs: u8,
        rm: u8,
    },
    /// `LDREX{,B,H}` and `STREX{,B,H}`: `rt` is loaded or stored, `rd` takes the status of a store.
    Exclusive {
        load: bool,
        size: u8,
        rd: u8,
        rn: u8,
        rt: u8,
    },
    /// `MRC` of `TPIDRURO`, or of `TPIDRURW` when `rw`.
    ReadThreadPointer {
        rt: u8,
        rw: bool,
    },
    /// `LDM` and `STM`, with no PC in the list.
    Block {
        access: Access,
        list: u16,
    },
}

/// One instruction of a block body, run only if its condition holds.
#[derive(Debug, Clone, Copy)]
pub struct Op {
    pub cond: u8,
    pub kind: Kind,
}

#[derive(Debug, Clone, Copy)]
pub enum TermKind {
    B {
        target: u32,
    },
    Bl {
        target: u32,
    },
    Bx {
        rm: u8,
    },
    Blx {
        rm: u8,
    },
    /// `LDR pc, [..]`: a word load into the PC.
    LdrPc {
        access: Access,
        offset: Offset,
    },
    /// `LDM` with the PC in the list.
    LdmPc {
        access: Access,
        list: u16,
    },
    Svc {
        imm: u16,
    },
    /// An instruction that can write the PC, run by the interpreter.
    Interpret {
        insn: u32,
    },
    /// Unreadable at translation time; retried at run time so the fault is current.
    Fetch,
}

/// The instruction a block ends on. A skipped one falls through to the next address.
#[derive(Debug, Clone, Copy)]
pub struct Term {
    pub cond: u8,
    pub kind: TermKind,
}

/// A run of instructions with a single entry point, translated once.
#[derive(Debug)]
pub struct Block {
    pub code: Cell<Code>,
    /// How many leading ops the emitted form covers.
    pub emitted: Cell<usize>,
    pub start: u32,
    pub ops: Vec<Op>,
    /// Original instruction words, kept for fault reports.
    pub words: Vec<u32>,
    /// `None` when the block was cut at the length limit.
    pub term: Option<Term>,
    /// Page numbers the block was read from; a store to any drops it.
    pub pages: Vec<u32>,
}

/// Free the function table slot when a block is dropped.
impl Drop for Block {
    fn drop(&mut self) {
        self.drop_code();
    }
}

impl Block {
    /// Release the emitted form's table slot; the block goes on being walked.
    pub fn drop_code(&self) {
        if let Code::Ready { entry, .. } = self.code.replace(Code::Never) {
            host::release(entry);
        }
    }
}
