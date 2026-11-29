//! What `examples/emit_difftest.rs` and `examples/a32_emit_selftest.rs` drive a
//! `Cpu` through: emitting one block against their own layout, and seeding and
//! reading the state emitted code touches.

use crate::cpu::Cpu;
use switch_jit::decode::translate;
use switch_jit::emit::{emit_a32, emit_block, writes_term};
use switch_jit::ir::{Exit, Term};
use switch_jit::{Layout, Refused};

impl Cpu {
    /// The same for the A32 block at `pc`, with how many instructions it can retire.
    pub fn emit_a32_block_at(&self, pc: u32, layout: Layout) -> Result<(Vec<u8>, usize), Refused> {
        let block = switch_jit::a32::translate(&*self.mem, pc);
        let emitted = emit_a32(&block, layout, false, self.mem.watchpoints_armed())?;
        Ok((emitted.module, emitted.retires))
    }

    /// Translate the block at `pc` and emit it against `layout`, for
    /// `examples/emit_difftest.rs`. Also reports the address of each covered
    /// instruction and the one after.
    pub fn emit_block_at(&self, pc: u32, layout: Layout) -> Result<(Vec<u8>, Vec<u32>), Refused> {
        let block = translate(&*self.mem, pc);
        let bytes = emit_block(&block, layout, self.mem.watchpoints_armed())?;
        let mut jumps = block.exits.iter().filter_map(|branch| match branch.exit {
            Exit::Jump { target } => Some((branch.at as usize + branch.span as usize, target)),
            _ => None,
        });
        let mut next_jump = jumps.next();
        let mut path = Vec::with_capacity(block.ops.len() + 1);
        let mut at = pc;
        for i in 0..=block.ops.len() {
            if let Some((_, target)) = next_jump.filter(|&(after, _)| after == i) {
                at = target;
                next_jump = jumps.next();
            }
            path.push(at);
            at = at.wrapping_add(4);
        }
        // A written terminator is covered too; no branch target is `u32::MAX`. A
        // folded PLT call reads its GOT slot, which difftests never map, so it is not.
        let covered = |term: &Term| {
            writes_term(term) && !matches!(term, Term::BlPlt { .. } | Term::BPlt { .. })
        };
        if block.term.as_ref().is_some_and(covered) {
            path.push(u32::MAX);
        }
        Ok((bytes, path))
    }

    /// The thread registers `MRS` reads, for the difftests to seed.
    pub fn set_thread_pointers(&mut self, tpidr: u64, tpidr_rw: u64) {
        self.tpidr = tpidr;
        self.tpidr_rw = tpidr_rw;
    }

    /// `TPIDRRO_EL0` and `TPIDR_EL0`, for the difftests to carry into a case.
    pub fn thread_pointers(&self) -> (u64, u64) {
        (self.tpidr, self.tpidr_rw)
    }

    /// Arm the exclusive monitor at `addr` as having read `value`, or disarm it.
    pub fn set_exclusive(&mut self, armed: bool, addr: u64, value: [u64; 2]) {
        if armed {
            self.exclusive.arm(addr, value);
        } else {
            self.exclusive = Default::default();
        }
    }

    /// The monitor as `(address, armed, doublewords)`, which the difftests compare.
    pub fn exclusive_state(&self) -> (u64, bool, [u64; 2]) {
        (
            self.exclusive.addr,
            self.exclusive.armed != 0,
            self.exclusive.value,
        )
    }

    /// The register file by slot, including the three register 31 resolves to.
    pub fn reg_slots(&self) -> [u64; switch_arm::regs::REG_SLOTS] {
        let mut out = [0u64; switch_arm::regs::REG_SLOTS];
        out.copy_from_slice(&self.regs[..switch_arm::regs::REG_SLOTS]);
        out
    }
}
