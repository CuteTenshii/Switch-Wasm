//! System instructions: MRS/MSR, barriers, hints and `DC ZVA`.
//!
//! [`SysOp::of`] classifies an encoding; the `Cpu` methods below execute it.

use super::bits::{FPCR_MASK, FPSR_MASK};
use super::power::CLOCK_RATES_HZ;
use super::Cpu;
use crate::{Error, Result};
pub(super) use switch_arm::system::{SysOp, SysReg, TICK_HZ};

impl Cpu {
    pub(super) fn system(&mut self, insn: u32, next_pc: u32) -> Result<()> {
        let op = SysOp::of(insn);
        if op == SysOp::Unhandled {
            return Err(Error::Cpu(format!(
                "unimplemented system instruction 0x{:08x} at {:#x}",
                insn, self.pc
            )));
        }
        self.exec_sys(op)?;
        self.pc = next_pc;
        Ok(())
    }

    /// The 19.2 MHz generic-timer count, read by `CNTPCT_EL0` and `svcGetSystemTick`.
    pub(crate) fn system_tick(&self) -> u64 {
        let cycles = if self.core == 0 {
            self.cycles
        } else {
            self.clock.load(std::sync::atomic::Ordering::Relaxed)
        };
        (u128::from(cycles) * u128::from(TICK_HZ) / u128::from(CLOCK_RATES_HZ[0])) as u64
    }

    /// Execute a classified system instruction. `Unhandled` is the caller's to report.
    #[inline(always)]
    pub(super) fn exec_sys(&mut self, op: SysOp) -> Result<()> {
        match op {
            SysOp::Nop | SysOp::Unhandled => {}
            SysOp::Mrs { rd, reg } => {
                let val = match reg {
                    SysReg::Nzcv => u64::from(self.nzcv),
                    SysReg::Tpidr => self.tpidr_rw,
                    SysReg::TpidrRo => self.tpidr,
                    SysReg::Fpcr => u64::from(self.fpcr),
                    SysReg::Fpsr => u64::from(self.fpsr),
                    SysReg::SystemTick => self.system_tick(),
                    SysReg::Fixed(v) => u64::from(v),
                };
                self.set_reg_at(rd, val);
            }
            SysOp::Msr { rt, reg } => match reg {
                SysReg::Nzcv => self.nzcv = self.reg_at(rt) as u32,
                // Only the architecturally defined bits stick.
                SysReg::Fpcr => self.fpcr = self.reg_at(rt) as u32 & FPCR_MASK,
                SysReg::Fpsr => self.fpsr = self.reg_at(rt) as u32 & FPSR_MASK,
                SysReg::Tpidr => self.tpidr_rw = self.reg_at(rt),
                SysReg::TpidrRo | SysReg::SystemTick | SysReg::Fixed(_) => {}
            },
            SysOp::MsrNzcvImm { imm } => self.nzcv = u32::from(imm),
            SysOp::ClearExclusive => self.exclusive.clear(),
            SysOp::Barrier => std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst),
            SysOp::DcZva { rt } => {
                // Eight doubleword stores rather than sixty-four byte ones.
                let addr = self.reg_at(rt) & !0x3F;
                for i in 0..8u64 {
                    self.mem.write_u64(addr.wrapping_add(i * 8), 0)?;
                }
            }
        }
        Ok(())
    }
}
