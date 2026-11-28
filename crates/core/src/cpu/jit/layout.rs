//! Where emitted code finds a `Cpu`'s guest state, and the checks that keep
//! what `switch_jit` assumes about that state true.

use super::cache::Jit;
use crate::cpu::power::CLOCK_RATES_HZ;
use crate::cpu::{Cpu, Monitor, SELF_RETURN_TRAMPOLINE};
use crate::mem::{self, AddressSpace, Memory, Offsets};
use switch_jit::emit::{MONITOR_ADDR, MONITOR_ARMED, MONITOR_VALUE};
use switch_jit::{page, Chain, CodeSource, Layout};

impl Cpu {
    /// Where [`Layout`]'s state sits inside a real `Cpu`.
    pub const LAYOUT: Layout = {
        let m = Offsets::OF_MEMORY;
        let chain = std::mem::offset_of!(Cpu, jit) + std::mem::offset_of!(Jit, chain);
        Layout {
            regs: std::mem::offset_of!(Cpu, regs) as u32,
            nzcv: std::mem::offset_of!(Cpu, nzcv) as u32,
            fpsr: std::mem::offset_of!(Cpu, fpsr) as u32,
            fpcr: std::mem::offset_of!(Cpu, fpcr) as u32,
            fpscr_nzcv: std::mem::offset_of!(Cpu, fpscr_nzcv) as u32,
            pc: std::mem::offset_of!(Cpu, pc) as u32,
            fuel: (chain + std::mem::offset_of!(Chain, fuel)) as u32,
            vregs: std::mem::offset_of!(Cpu, vregs) as u32,
            memory: std::mem::offset_of!(Cpu, mem) as u32 + AddressSpace::MEMORY_AT,
            blocks: m.blocks,
            block_pages: m.block_pages,
            block_watched: m.block_watched,
            read_watch_lo: m.read_watch_lo,
            read_watch_hi: m.read_watch_hi,
            watch_lo: m.watch_lo,
            watch_hi: m.watch_hi,
            pair_lock: m.pair_lock,
            exclusive: std::mem::offset_of!(Cpu, exclusive) as u32,
            tpidr: std::mem::offset_of!(Cpu, tpidr) as u32,
            tpidr_rw: std::mem::offset_of!(Cpu, tpidr_rw) as u32,
            core: std::mem::offset_of!(Cpu, core) as u32,
            clock_at: std::mem::offset_of!(Cpu, clock_at) as u32,
            origin: (chain + std::mem::offset_of!(Chain, origin)) as u32,
            hops: (chain + std::mem::offset_of!(Chain, hops)) as u32,
            last: (chain + std::mem::offset_of!(Chain, last)) as u32,
            slots: (chain + std::mem::offset_of!(Chain, slots)) as u32,
            self_return: SELF_RETURN_TRAMPOLINE,
            clock_hz: CLOCK_RATES_HZ[0],
        }
    };
}

const _: () = {
    assert!(std::mem::offset_of!(Monitor, addr) as u32 == MONITOR_ADDR);
    assert!(std::mem::offset_of!(Monitor, armed) as u32 == MONITOR_ARMED);
    assert!(std::mem::offset_of!(Monitor, value) as u32 == MONITOR_VALUE);
};

const _: () = assert!(
    page::PAGE_SIZE == mem::PAGE_SIZE
        && page::PAGE_BITS == mem::PAGE_BITS
        && page::ADDRESS_BITS == mem::ADDRESS_BITS
        && page::BLOCK_BITS == mem::BLOCK_BITS
        && page::BLOCK_PAGES == mem::BLOCK_PAGES
        && page::BLOCK_COUNT == mem::BLOCK_COUNT,
    "emitted code walks the page table by switch_jit's geometry, so Memory must have it"
);

impl CodeSource for Memory {
    fn word(&self, pc: u32) -> Option<u32> {
        self.fetch(pc).ok()
    }
}

#[cfg(test)]
mod tests {
    use crate::cpu::Cpu;
    use switch_jit::emit::{MONITOR_ADDR, MONITOR_ARMED, MONITOR_VALUE};
    use switch_jit::page::{BLOCK_BITS, BLOCK_COUNT, BLOCK_PAGES, PAGE_BITS, PAGE_SIZE};

    /// Walks guest state from the `Cpu`'s address by [`Cpu::LAYOUT`]
    /// offsets alone, as emitted code does, to an address above 4 GiB.
    #[test]
    fn emitted_code_finds_guest_state_through_the_layout() {
        const SLOT: u8 = 5;
        const VALUE: u64 = 0x0123_4567_89AB_CDEF;
        const ADDR: u64 = 0x20_0800_1234;
        const BYTE: u8 = 0xA7;

        let mut cpu = Cpu::new();
        cpu.set_reg_at(SLOT, VALUE);
        cpu.nzcv = 0xC000_0000;
        cpu.exclusive.arm(ADDR, [VALUE, 0]);
        cpu.mem.write_u8(ADDR, BYTE).expect("the page is writable");
        cpu.mem.watch_reads(0x1000, 0x40);
        cpu.mem.watch_writes(0x2000, 0x80);
        cpu.mem.mark_readonly(0x3000, 0x4000);
        cpu.mem.mark_code_page(ADDR);

        let layout = Cpu::LAYOUT;
        let base = &cpu as *const Cpu as usize;
        // SAFETY: every read is at an in-bounds offset from a live `Cpu`, of
        // the type the field there holds.
        unsafe {
            let memory = *((base + layout.memory as usize) as *const usize);
            let u64_at = |off: u32| *((memory + off as usize) as *const u64);

            assert_eq!(
                *((base + layout.regs as usize + 8 * SLOT as usize) as *const u64),
                VALUE,
                "the register file is not where an emitted block reads it"
            );
            assert_eq!(
                *((base + layout.nzcv as usize) as *const u32),
                0xC000_0000,
                "NZCV moved"
            );

            let monitor = (base + layout.exclusive as usize) as *const u8;
            assert_eq!(
                (
                    *(monitor.add(MONITOR_ADDR as usize) as *const u64),
                    *(monitor.add(MONITOR_ARMED as usize) as *const u32),
                    *(monitor.add(MONITOR_VALUE as usize) as *const u64),
                ),
                (ADDR, 1, VALUE),
                "the exclusive monitor moved"
            );

            assert_eq!(
                (u64_at(layout.read_watch_lo), u64_at(layout.read_watch_hi)),
                (0x1000, 0x1040),
                "the read watchpoint moved"
            );
            assert_eq!(
                (u64_at(layout.watch_lo), u64_at(layout.watch_hi)),
                (0x2000, 0x2080),
                "the write watchpoint moved"
            );

            // The walk: the table, the address's block, then its page's entry and bit.
            let table = *((memory + layout.blocks as usize) as *const *const *const u8);
            let block_of = |addr: u64| {
                *table.add(((addr >> (PAGE_BITS + BLOCK_BITS)) as usize) & (BLOCK_COUNT - 1))
            };
            let in_block = |addr: u64| ((addr >> PAGE_BITS) as usize) & (BLOCK_PAGES - 1);
            let watched = |addr: u64| {
                let bits = block_of(addr).add(layout.block_watched as usize) as *const u64;
                *bits.add(in_block(addr) >> 6) & (1u64 << (in_block(addr) & 63)) != 0
            };
            let entry = |addr: u64| {
                let pages = block_of(addr).add(layout.block_pages as usize) as *const *const u8;
                *pages.add(in_block(addr))
            };
            assert!(
                watched(ADDR),
                "the marked page's bit is not where an emitted store looks"
            );
            assert!(
                watched(0x3000),
                "a write-protected page is not set where an emitted store looks"
            );
            assert!(!entry(ADDR).is_null(), "a written page has no storage");
            assert_eq!(
                *entry(ADDR).add((ADDR as usize) & (PAGE_SIZE - 1)),
                BYTE,
                "the page-table walk does not reach the byte that was written"
            );
            const NOWHERE: u64 = 0x40_F000_0000;
            assert!(
                !block_of(NOWHERE).is_null(),
                "an untouched block's entry is null, which the walk does not test for"
            );
            assert!(
                entry(NOWHERE).is_null(),
                "an unmapped page is not a null entry"
            );
            assert!(
                !watched(NOWHERE),
                "an untouched block has a watched bit set"
            );
        }
    }

    /// The same for what a jump between regions touches.
    #[test]
    fn a_jump_finds_the_chain_table_through_its_layout() {
        let mut cpu = Cpu::new();
        cpu.jit.chain.fuel = -7;
        cpu.jit.chain.hops = 11;
        cpu.jit.chain.last = 0x0800_0010;
        cpu.jit.chain.slots[5] = [0x0800_0014, 42];

        let at = Cpu::LAYOUT;
        let fuel = at.fuel;
        let base = &cpu as *const Cpu as usize;
        // SAFETY: as above, in-bounds offsets from a live `Cpu` of the right types.
        unsafe {
            let u32_at = |off: u32| *((base + off as usize) as *const u32);
            assert_eq!(u32_at(fuel) as i32, -7, "the fuel moved");
            assert_eq!(u32_at(at.hops), 11, "the jump count moved");
            assert_eq!(u32_at(at.last), 0x0800_0010, "the last target moved");
            let slots = *((base + at.slots as usize) as *const *const u32);
            assert_eq!(
                (*slots.add(10), *slots.add(11)),
                (0x0800_0014, 42),
                "a chain slot is not two words at eight bytes a slot"
            );
        }
    }
}
