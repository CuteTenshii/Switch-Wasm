//! `dmnt:cht`: Atmosphère's cheat service, present but never attached to a process.
//!
//! Homebrew such as EdiZon checks that the name is registered before touching its own
//! state, so the service has to exist even though it never reads or writes guest memory.

use crate::cpu::Cpu;
use crate::Result;

/// `dmnt` module 13, description 6500.
pub(crate) const CHEAT_NOT_ATTACHED: u32 = 13 | (6500 << 9);

const HAS_CHEAT_PROCESS: u32 = 65000;
const GET_CHEAT_PROCESS_EVENT: u32 = 65001;
const FORCE_OPEN_CHEAT_PROCESS: u32 = 65003;
const FORCE_CLOSE_CHEAT_PROCESS: u32 = 65006;

/// Whether `cmd_id` is one of `dmnt:cht`'s commands: process, memory, cheat and
/// frozen-address groups, numbered from 65000, 65100, 65200 and 65300.
fn is_cheat_command(cmd_id: u32) -> bool {
    matches!(cmd_id, 65000..=65006 | 65100..=65104 | 65200..=65209 | 65300..=65304)
}

impl Cpu {
    /// `dmnt:cht`: with no cheat process, every command that needs one is refused.
    pub(crate) fn dmnt_cht_request(&mut self, tls: u64, cmd_id: Option<u32>) -> Result<()> {
        if self.ipc_is_control_request(tls) {
            return self.write_ipc_response(tls, 0, &[], &[], &[]);
        }
        match cmd_id {
            Some(HAS_CHEAT_PROCESS) => self.write_ipc_response(tls, 0, &[], &[0u8], &[]),
            // Signalled on attach and detach, neither of which happens here.
            Some(GET_CHEAT_PROCESS_EVENT) => {
                let event = self.alloc_event("dmnt:cht-process", true);
                self.write_ipc_reply(tls, 0, &[event], &[], &[], &[])
            }
            // Atmosphère would attach to the running application, even hbl; there is
            // no debugger here for it to attach with.
            Some(FORCE_OPEN_CHEAT_PROCESS) => {
                self.warn_stub("dmnt:cht", cmd_id, "refused: no cheat process to attach");
                self.write_ipc_response(tls, CHEAT_NOT_ATTACHED, &[], &[], &[])
            }
            // Closing when nothing is open succeeds, as on Atmosphère.
            Some(FORCE_CLOSE_CHEAT_PROCESS) => self.write_ipc_response(tls, 0, &[], &[], &[]),
            Some(cmd) if is_cheat_command(cmd) => {
                self.write_ipc_response(tls, CHEAT_NOT_ATTACHED, &[], &[], &[])
            }
            _ => self.unimplemented_command(tls, "dmnt:cht", cmd_id),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::CHEAT_NOT_ATTACHED;
    use crate::kernel::ipc::testing::*;

    #[test]
    fn there_is_no_cheat_process() {
        let mut cpu = request(false, 65000, &[]);
        cpu.dmnt_cht_request(TLS, Some(65000)).unwrap();
        assert_eq!(cpu.mem.read_u32(TLS + 0x18).unwrap(), 0, "result");
        assert_eq!(
            cpu.mem.read_u8(TLS + 0x20).unwrap(),
            0,
            "has a cheat process"
        );
    }

    #[test]
    fn commands_that_need_a_process_report_none_attached() {
        // Open, metadata, memory query, cheat count, frozen address count.
        for cmd in [65003, 65002, 65104, 65200, 65300] {
            let mut cpu = request(false, cmd, &[]);
            cpu.dmnt_cht_request(TLS, Some(cmd)).unwrap();
            assert_eq!(
                cpu.mem.read_u32(TLS + 0x18).unwrap(),
                CHEAT_NOT_ATTACHED,
                "cmd {cmd}"
            );
        }
    }

    #[test]
    fn closing_without_a_process_succeeds() {
        let mut cpu = request(false, 65006, &[]);
        cpu.dmnt_cht_request(TLS, Some(65006)).unwrap();
        assert_eq!(cpu.mem.read_u32(TLS + 0x18).unwrap(), 0);
    }

    #[test]
    fn the_process_event_is_a_real_unsignalled_event() {
        let mut cpu = request(false, 65001, &[]);
        cpu.dmnt_cht_request(TLS, Some(65001)).unwrap();
        let handle = u64::from(cpu.mem.read_u32(TLS + 0xC).unwrap());
        assert_eq!(cpu.event_signaled(handle), Some(false));
    }
}
