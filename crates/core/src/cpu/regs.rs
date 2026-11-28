//! Register file layout, register access and condition flags.

use super::*;
pub use switch_arm::regs::DISCARD_SLOT;
pub(crate) use switch_arm::regs::{
    mask, x_slot, zr_write_slot, CONDITION_MASKS, REG_FILE, REG_SLOTS, SP_SLOT,
};

/// SIMD register file; indices come from 5-bit fields, so accesses are in range.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct VRegs([u128; 32]);

impl Deref for VRegs {
    type Target = [u128; 32];

    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl DerefMut for VRegs {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl Index<usize> for VRegs {
    type Output = u128;

    #[inline(always)]
    fn index(&self, index: usize) -> &Self::Output {
        debug_assert!(index < 32);
        // SAFETY: all architectural register fields are five bits and the
        // public u8 accessors mask them before indexing.
        unsafe { self.0.get_unchecked(index) }
    }
}

impl IndexMut<usize> for VRegs {
    #[inline(always)]
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        debug_assert!(index < 32);
        // SAFETY: see `Index` above.
        unsafe { self.0.get_unchecked_mut(index) }
    }
}

/// A slot as an index into the register file.
#[inline(always)]
fn reg_slot(slot: u8) -> usize {
    debug_assert!(
        (slot as usize) < REG_SLOTS,
        "register slot {slot} is not one"
    );
    slot as usize
}

impl Cpu {
    // ---- register access ----

    #[inline]
    pub fn get_pc(&self) -> u32 {
        self.pc
    }

    /// SP from [`SP_SLOT`] in A64 or `r13` in AArch32.
    #[inline]
    pub fn sp(&self) -> u64 {
        match self.mode {
            ExecMode::A64 => self.regs[SP_SLOT],
            ExecMode::A32 => self.regs[13],
        }
    }

    /// Whether the A32 thread is in the Thumb instruction set.
    pub fn is_thumb(&self) -> bool {
        self.thumb
    }

    pub fn set_pc(&mut self, pc: u32) {
        self.pc = pc;
    }

    /// The pc an indirect branch to `target` lands on. Code is only ever loaded below
    /// 4 GiB, so a target above is a fault rather than an address to truncate.
    pub(crate) fn branch_target(&self, target: u64) -> Result<u32> {
        u32::try_from(target).map_err(|_| {
            Error::Cpu(format!(
                "branch to {target:#x} from {:#x}: no code is loaded above 4 GiB",
                self.pc
            ))
        })
    }

    /// Read a register where 31 is SP.
    #[inline(always)]
    pub fn read_x(&self, idx: u8) -> u64 {
        self.regs[reg_slot(x_slot(idx))]
    }

    pub fn read_reg(&self, idx: u8) -> u64 {
        self.read_x(idx)
    }

    pub fn read_vreg(&self, idx: u8) -> u128 {
        self.vregs.0[idx as usize]
    }

    pub fn tls_base(&self) -> u64 {
        self.tpidr
    }

    pub fn set_vreg(&mut self, idx: u8, val: u128) {
        self.vregs.0[idx as usize] = val;
    }

    /// Read a register where 31 is `XZR`.
    #[inline(always)]
    pub(crate) fn read_zr(&self, idx: u8) -> u64 {
        self.regs[(idx & 0x1F) as usize]
    }

    /// Write a register where 31 is `XZR`.
    #[inline(always)]
    pub(crate) fn write_zr(&mut self, idx: u8, val: u64) {
        self.regs[reg_slot(zr_write_slot(idx))] = val;
    }

    /// Write a register where 31 is SP.
    #[inline(always)]
    pub(crate) fn write_x(&mut self, idx: u8, val: u64) {
        self.regs[reg_slot(x_slot(idx))] = val;
    }

    /// Read the register file by slot; see [`REG_SLOTS`].
    #[inline(always)]
    pub(crate) fn reg_at(&self, slot: u8) -> u64 {
        self.regs[reg_slot(slot)]
    }

    #[inline(always)]
    pub(crate) fn set_reg_at(&mut self, slot: u8, val: u64) {
        self.regs[reg_slot(slot)] = val;
    }

    pub fn set_reg(&mut self, idx: u8, val: u64) {
        self.write_zr(idx, val);
    }

    pub fn read_u32_reg(&self, idx: u8) -> u32 {
        self.read_zr(idx) as u32
    }

    pub fn set_pc_and_sp(&mut self, pc: u32, sp: u64) {
        self.pc = pc;
        match self.mode {
            ExecMode::A64 => self.regs[SP_SLOT] = sp,
            ExecMode::A32 => self.regs[13] = sp,
        }
    }

    #[inline]
    pub fn nzcv(&self) -> u32 {
        self.nzcv
    }

    pub fn set_nzcv(&mut self, nzcv: u32) {
        self.nzcv = nzcv;
    }

    pub fn fpsr(&self) -> u32 {
        self.fpsr
    }

    pub fn set_fpsr(&mut self, fpsr: u32) {
        self.fpsr = fpsr;
    }

    pub fn fpcr(&self) -> u32 {
        self.fpcr
    }

    pub fn set_fpcr(&mut self, fpcr: u32) {
        self.fpcr = fpcr;
    }

    /// The flags `VCMP` leaves in the FPSCR.
    pub fn fpscr_nzcv(&self) -> u32 {
        self.fpscr_nzcv
    }

    pub fn set_fpscr_nzcv(&mut self, flags: u32) {
        self.fpscr_nzcv = flags;
    }

    #[inline(always)]
    pub(crate) fn condition_holds(&self, cond: u8) -> bool {
        (CONDITION_MASKS[(cond & 0xF) as usize] >> (self.nzcv >> 28)) & 1 == 1
    }

    /// `a + b + carry_in` as (result, carry-out, overflow), with operands masked to the operation size.
    #[inline(always)]
    pub(crate) fn add_carry_overflow(a: u64, b: u64, carry_in: u64, sf: bool) -> (u64, u32, u32) {
        let mask = mask(sf);
        let a = a & mask;
        let b = b & mask;
        // Two exclusive `overflowing_add`s form the carry chain without u128 or a width branch.
        let (sum, c1) = a.overflowing_add(b);
        let (sum, c2) = sum.overflowing_add(carry_in);
        let carry = if sf {
            u32::from(c1 | c2)
        } else {
            ((sum >> 32) & 1) as u32
        };
        let result = sum & mask;
        // Both operands the same sign and the result a different one.
        let sign = 1u64 << (if sf { 63 } else { 31 });
        let overflow = u32::from((!(a ^ b) & (a ^ result) & sign) != 0);
        (result, carry, overflow)
    }

    pub(crate) fn set_nzcv_from_alu(&mut self, result: u64, sf: bool, carry: u32, overflow: u32) {
        let n = ((result >> (if sf { 63 } else { 31 })) & 1) as u32;
        let z = (result == 0) as u32;
        self.nzcv = (n << 31) | (z << 30) | (carry << 29) | (overflow << 28);
    }

    pub(crate) fn set_nzcv_from_compare(
        &mut self,
        a: u64,
        b: u64,
        sub: bool,
        carry_in: u64,
        sf: bool,
    ) {
        let (result, carry, overflow) = if sub {
            Self::add_carry_overflow(a, !b, carry_in, sf)
        } else {
            Self::add_carry_overflow(a, b, carry_in, sf)
        };
        self.set_nzcv_from_alu(result, sf, carry, overflow);
    }

    /// The ADD/SUB core. `sp_form`: register 31 is SP (immediate and extended forms)
    /// rather than XZR (shifted-register form).
    #[inline(always)]
    pub(crate) fn add_sub(
        &mut self,
        rd: u8,
        rn: u8,
        rhs: u64,
        set_flags: bool,
        sub: bool,
        sf: bool,
        sp_form: bool,
    ) {
        // Rd=31 is SP only for the non-flag-setting immediate and extended forms.
        let rd = if set_flags || !sp_form {
            zr_write_slot(rd)
        } else {
            x_slot(rd)
        };
        let rn = if sp_form { x_slot(rn) } else { rn & 0x1F };
        // Subtraction is addition of the inverted operand with a carry in.
        self.add_sub_pre(
            rd,
            rn,
            if sub { !rhs } else { rhs },
            u8::from(sub),
            set_flags,
            sf,
        );
    }

    /// ADD/SUB with direction folded into `rhs`/`carry` and register 31 resolved; shared
    /// by [`Cpu::add_sub`] and the block translator.
    #[inline(always)]
    pub(crate) fn add_sub_pre(
        &mut self,
        rd: u8,
        rn: u8,
        rhs: u64,
        carry: u8,
        set_flags: bool,
        sf: bool,
    ) {
        let a = self.reg_at(rn) & mask(sf);
        let (result, c, v) = Self::add_carry_overflow(a, rhs, u64::from(carry), sf);
        if set_flags {
            self.set_nzcv_from_alu(result, sf, c, v);
        }
        self.set_reg_at(rd, result);
    }
}
