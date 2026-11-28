//! The chain table emitted code reads and writes to jump from one compiled region to the next.

/// Chain-table slots, indexed by entry address; retail titles compile some ten thousand blocks.
pub const CHAIN_SLOTS: usize = 256 * 1024;

/// What emitted blocks read and write to jump straight into the next one.
#[derive(Debug)]
pub struct Chain {
    /// Instructions jumped-from blocks may still retire; a jump that would take it below zero returns.
    pub fuel: i32,
    /// `cycles` plus `fuel` when `run_jit` entered a block: emitted code's clock
    /// is this less the fuel left, plus the instruction's place in its block.
    pub origin: u64,
    /// Jumps since `run_jit` last entered a block.
    pub hops: u32,
    /// Entry address of the last block jumped to.
    pub last: u32,
    /// `[entry address, table entry]` of compiled blocks, by [`Chain::slot`].
    pub slots: Box<[[u32; 2]; CHAIN_SLOTS]>,
}

impl Chain {
    /// The slot `pc` hashes to, as emitted code computes it.
    #[inline(always)]
    pub fn slot(pc: u32) -> usize {
        (pc >> 2) as usize & (CHAIN_SLOTS - 1)
    }

    /// An address that hashes to another slot, so no lookup can match it.
    pub fn vacant(slot: usize) -> u32 {
        (((slot + 1) & (CHAIN_SLOTS - 1)) << 2) as u32
    }

    /// Empty every slot.
    pub fn reset(&mut self) {
        for (slot, entry) in self.slots.iter_mut().enumerate() {
            *entry = [Chain::vacant(slot), 0];
        }
    }
}

impl Default for Chain {
    fn default() -> Chain {
        let mut chain = Chain {
            fuel: -1,
            origin: 0,
            hops: 0,
            last: 0,
            slots: vec![[0; 2]; CHAIN_SLOTS]
                .into_boxed_slice()
                .try_into()
                .expect("CHAIN_SLOTS long by construction"),
        };
        chain.reset();
        chain
    }
}
