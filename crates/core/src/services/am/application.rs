//! `IApplicationCreator` and `IApplicationAccessor`: the Home Menu starting an installed game
//! as a process of its own beside it.

use super::*;
use crate::services::ns::NACP_SIZE;

/// ncm `ContentMetaNotFound` (2005-0007): no installed program has the id.
const CONTENT_META_NOT_FOUND: u32 = 5 | (7 << 9);

/// `am` 1, the generic failure, for a game whose process could not be started.
const AM_FAILED_TO_START: u32 = 128 | (1 << 9);

/// An application an `IApplicationCreator` made, by accessor object: not started yet, running,
/// or ended.
#[derive(Debug, Default)]
pub(crate) struct Application {
    program_id: u64,
    /// The process running it, once started.
    process: Option<u64>,
    ended: bool,
    /// Launch parameters pushed before it started, by `LaunchParameterKind`.
    launch_parameters: Vec<(u32, Vec<u8>)>,
}

impl Cpu {
    /// IApplicationCreator.
    pub(super) fn am_application_creator_request(
        &mut self,
        tls: u64,
        handle: u64,
        cmd_id: Option<u32>,
        iface: &str,
    ) -> Result<()> {
        match cmd_id {
            // CreateApplication(u64 application_id) -> IApplicationAccessor.
            Some(0) => {
                let program_id = self.mem.read_u64(self.ipc_request_data(tls))?;
                if !self.is_installed(program_id) {
                    self.log(
                        Level::Warn,
                        &format!("[am] CreateApplication: {program_id:016x} is not installed"),
                    );
                    return self.write_ipc_response(tls, CONTENT_META_NOT_FOUND, &[], &[], &[]);
                }
                self.log(
                    Level::Info,
                    &format!("[am] CreateApplication: {program_id:016x}"),
                );
                let key = self.reply_with_interface(tls, handle, "am:application-accessor")?;
                self.process_mut().am_applications.insert(
                    key,
                    Application {
                        program_id,
                        ..Application::default()
                    },
                );
                Ok(())
            }
            _ => self.unimplemented_command(tls, iface, cmd_id),
        }
    }

    /// IApplicationAccessor.
    pub(super) fn am_application_accessor_request(
        &mut self,
        tls: u64,
        handle: u64,
        cmd_id: Option<u32>,
        iface: &str,
    ) -> Result<()> {
        let key = self.ipc_object_key(tls, handle);
        let Some(application) = self.process().am_applications.get(&key) else {
            return self.unimplemented_command(tls, iface, cmd_id);
        };
        let (program_id, process, ended) = (
            application.program_id,
            application.process,
            application.ended,
        );
        match cmd_id {
            // GetAppletStateChangedEvent: fired when the game ends.
            Some(0) => {
                let event = self.kept_event("am:application-state-changed", key);
                if ended {
                    self.signal_event(event);
                }
                self.write_ipc_reply(tls, 0, &[event], &[], &[], &[])
            }
            // IsCompleted.
            Some(1) => self.write_ipc_response(tls, 0, &[], &[u8::from(ended)], &[]),
            // Start.
            Some(10) => {
                let result = if process.is_some() || ended {
                    0
                } else {
                    self.start_application(key, program_id)
                };
                self.write_ipc_response(tls, result, &[], &[], &[])
            }
            // RequestExit: the game is asked to exit, and answers by exiting.
            Some(20) => {
                match process {
                    Some(pid) => self.in_process(pid, |cpu| {
                        cpu.queue_applet_message(AppletMessage::ExitRequest)
                    }),
                    None => self.finish_application(key),
                }
                self.write_ipc_response(tls, 0, &[], &[], &[])
            }
            // Terminate.
            Some(25) => {
                match process {
                    Some(pid) => self.end_process(pid, Ending::Terminated),
                    None => self.finish_application(key),
                }
                self.write_ipc_response(tls, 0, &[], &[], &[])
            }
            // GetResult: how the game ended, which is never a failure here.
            Some(30) => self.write_ipc_response(tls, 0, &[], &[], &[]),
            // RequestForApplicationToGetForeground: the game takes focus and the screen.
            Some(101) => {
                if let Some(pid) = process {
                    self.bring_application_to_foreground(pid);
                }
                self.write_ipc_response(tls, 0, &[], &[], &[])
            }
            // GetApplicationId.
            Some(120) => self.write_ipc_response(tls, 0, &[], &program_id.to_le_bytes(), &[]),
            // PushLaunchParameter(u32 kind, IStorage).
            Some(121) => {
                let kind = self.mem.read_u32(self.ipc_request_data(tls))?;
                let data = self
                    .ipc_input_object_key(tls, handle, 0)
                    .and_then(|storage| self.process().am_storages.get(&storage))
                    .cloned()
                    .unwrap_or_default();
                match process {
                    Some(pid) => self.in_process(pid, |cpu| {
                        cpu.process_mut().am_launch_parameters.insert(kind, data);
                    }),
                    None => {
                        if let Some(application) = self.process_mut().am_applications.get_mut(&key)
                        {
                            application.launch_parameters.push((kind, data));
                        }
                    }
                }
                self.write_ipc_response(tls, 0, &[], &[], &[])
            }
            // GetApplicationControlProperty: the NACP into the buffer.
            Some(122) => {
                let nacp = self
                    .application_controls
                    .get(&program_id)
                    .map(|control| control[..control.len().min(NACP_SIZE)].to_vec())
                    .unwrap_or_default();
                let (addr, size) = self.ipc_output_buffer(tls, 0).unwrap_or((0, 0));
                if addr != 0 {
                    let mut out = vec![0u8; size as usize];
                    let n = nacp.len().min(out.len());
                    out[..n].copy_from_slice(&nacp[..n]);
                    self.mem.write_bytes(addr, &out)?;
                }
                self.write_ipc_response(tls, 0, &[], &[], &[])
            }
            // SetUsers(bool, buffer uids): every user may play.
            Some(130) => self.write_ipc_response(tls, 0, &[], &[], &[]),
            // CheckRightsEnvironmentAvailable -> bool: rights are never checked.
            Some(131) => self.write_ipc_response(tls, 0, &[], &[1u8], &[]),
            // GetNsRightsEnvironmentHandle -> u64: the accessor stands for it.
            Some(132) => self.write_ipc_response(tls, 0, &[], &key.to_le_bytes(), &[]),
            // ReportApplicationExitTimeout.
            Some(150) => self.write_ipc_response(tls, 0, &[], &[], &[]),
            _ => self.unimplemented_command(tls, iface, cmd_id),
        }
    }

    /// Start the game behind `accessor` with the launch parameters pushed so far. Returns the
    /// result `Start` answers with.
    fn start_application(&mut self, accessor: u64, program_id: u64) -> u32 {
        match self.spawn_application(program_id) {
            Ok(pid) => {
                let caller = self.pid;
                let parameters = self
                    .process_mut()
                    .am_applications
                    .get_mut(&accessor)
                    .map(|application| {
                        application.process = Some(pid);
                        std::mem::take(&mut application.launch_parameters)
                    })
                    .unwrap_or_default();
                let process = self.machine.process_mut(pid);
                process.caller = Some((caller, accessor));
                process.am_launch_parameters.extend(parameters);
                self.log(
                    Level::Info,
                    &format!("[am] started {program_id:016x} as process {pid}"),
                );
                0
            }
            Err(e) => {
                self.log(
                    Level::Error,
                    &format!("[am] {program_id:016x} could not start: {e}"),
                );
                AM_FAILED_TO_START
            }
        }
    }

    /// Give game process `pid` the focus, and send the running applet (the Home Menu) to the
    /// background.
    fn bring_application_to_foreground(&mut self, pid: u64) {
        if !self.process().in_focus {
            return;
        }
        self.process_mut().in_focus = false;
        self.queue_applet_message(AppletMessage::ChangeIntoBackground);
        self.in_process(pid, |cpu| cpu.process_mut().in_focus = true);
    }

    /// The program id of a game the Home Menu started, while it runs.
    pub fn running_application(&self) -> Option<u64> {
        self.machine.processes.values().find_map(|process| {
            let (caller, accessor) = process.caller?;
            let started = self.machine.processes.get(&caller)?;
            started
                .am_applications
                .contains_key(&accessor)
                .then_some(process.program_id)
        })
    }

    /// Whether `accessor` in the running process is a game it started, rather than a library
    /// applet.
    pub(crate) fn is_application_accessor(&self, accessor: u64) -> bool {
        self.process().am_applications.contains_key(&accessor)
    }

    /// The game behind `accessor` ended: fire its state event, and give the screen back.
    pub(crate) fn finish_application(&mut self, accessor: u64) {
        let Some(application) = self.process_mut().am_applications.get_mut(&accessor) else {
            return;
        };
        application.ended = true;
        application.process = None;
        let event = self.kept_event("am:application-state-changed", accessor);
        self.signal_event(event);
        if !self.process().in_focus {
            self.process_mut().in_focus = true;
            self.queue_applet_message(AppletMessage::ChangeIntoForeground);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::rc::Rc;

    use crate::cpu::{AppletMessage, Cpu, Ending, Installed};
    use crate::kernel::ipc::testing::*;
    use switch_formats::nca::{ContentType, Nca};
    use switch_formats::source::MemSource;

    const GAME: u64 = 0x0100_4890_117B_2000;

    /// A program the kernel knows by id, with no ExeFS to start.
    fn unstartable(program_id: u64) -> Installed {
        Installed {
            nca: Nca {
                distribution_type: 0,
                content_type: ContentType::Program,
                content_type_raw: 0,
                title_id: program_id,
                sdk_version: 0,
                crypto_type: 0,
                sections: Vec::new(),
                file_size: 0,
                program_id,
                rights_id: [0; 16],
                key_index: 0,
                key_generation_old: 0,
                key_generation_new: 0,
                encrypted_key_area: [0; 0x40],
                fs_headers: std::array::from_fn(|_| None),
            },
            exefs: Rc::new(MemSource(Vec::new())),
            exefs_index: 0,
            romfs: None,
            add_on_content: Vec::new(),
            manual: None,
            nacp: None,
        }
    }

    /// The Home Menu with an application creator at handle 9 and `GAME` installed.
    fn home_menu() -> Cpu {
        let mut cpu = Cpu::new();
        cpu.mem.map_zero(TLS, 0x200).unwrap();
        cpu.mem.map_zero(0x10000, 0x8000).unwrap();
        cpu.set_applet_is_application(false);
        cpu.register_service_handle(9, "am:application-creator");
        cpu.install_program(unstartable(GAME));
        cpu
    }

    fn result(cpu: &Cpu) -> u32 {
        cpu.mem.read_u32(TLS + 0x18).unwrap()
    }

    /// `CreateApplication(id)`: the result, and the accessor session it moved back.
    fn create(cpu: &mut Cpu, id: u64) -> (u32, u64) {
        marshal(cpu, false, 0, &id.to_le_bytes());
        cpu.applet_request(TLS, 9, Some(0)).unwrap();
        (
            result(cpu),
            u64::from(cpu.mem.read_u32(TLS + 0x0C).unwrap()),
        )
    }

    fn call(cpu: &mut Cpu, accessor: u64, cmd: u32, payload: &[u8]) -> u32 {
        marshal(cpu, false, cmd, payload);
        cpu.applet_request(TLS, accessor, Some(cmd)).unwrap();
        result(cpu)
    }

    #[test]
    fn only_an_installed_game_can_be_created() {
        let mut cpu = home_menu();
        let (refused, _) = create(&mut cpu, GAME + 0x1000);
        assert_ne!(refused, 0);
        let (created, accessor) = create(&mut cpu, GAME);
        assert_eq!(created, 0);
        assert_eq!(cpu.service_name(accessor), Some("am:application-accessor"));

        assert_eq!(call(&mut cpu, accessor, 120, &[]), 0, "GetApplicationId");
        assert_eq!(cpu.mem.read_u64(TLS + 0x20).unwrap(), GAME);
        assert_eq!(call(&mut cpu, accessor, 131, &[]), 0, "rights available");
        assert_eq!(cpu.mem.read_u8(TLS + 0x20).unwrap(), 1);
    }

    #[test]
    fn the_control_property_is_the_games_nacp() {
        let mut cpu = home_menu();
        cpu.add_application_control(GAME, b"A Short Hike", &[0xFF, 0xD8]);
        let (_, accessor) = create(&mut cpu, GAME);
        cpu.mem.write_bytes(0x10000, &[0xAA; 0x4800]).unwrap();
        write_map_buffer_request(&mut cpu, 122, &[], 0x10000, 0x4000, false);
        cpu.applet_request(TLS, accessor, Some(122)).unwrap();
        assert_eq!(result(&cpu), 0);
        assert_eq!(cpu.read_bytes(0x10000, 12), b"A Short Hike");
        assert_eq!(
            cpu.mem.read_u8(0x10000 + 12).unwrap(),
            0,
            "the rest of the NACP"
        );
        assert_eq!(
            cpu.mem.read_u8(0x14000).unwrap(),
            0xAA,
            "nothing past the buffer"
        );
    }

    #[test]
    fn a_game_that_cannot_start_fails_and_one_never_started_can_still_end() {
        let mut cpu = home_menu();
        let (_, accessor) = create(&mut cpu, GAME);
        assert_ne!(
            call(&mut cpu, accessor, 10, &[]),
            0,
            "Start without an ExeFS"
        );

        assert_eq!(call(&mut cpu, accessor, 0, &[]), 0);
        let event = u64::from(cpu.mem.read_u32(TLS + 0x0C).unwrap());
        assert_eq!(cpu.event_signaled(event), Some(false));
        assert_eq!(call(&mut cpu, accessor, 25, &[]), 0, "Terminate");
        assert_eq!(cpu.event_signaled(event), Some(true));
        assert_eq!(call(&mut cpu, accessor, 1, &[]), 0);
        assert_eq!(cpu.mem.read_u8(TLS + 0x20).unwrap(), 1, "completed");
    }

    #[test]
    fn a_running_game_takes_focus_and_gives_it_back_when_it_ends() {
        let mut cpu = home_menu();
        let (_, accessor) = create(&mut cpu, GAME);
        let key = Cpu::object_key(accessor, 0);
        let home = cpu.pid;
        let applet = cpu.create_process();
        cpu.machine.process_mut(applet).caller = Some((home, key + 1));
        assert_eq!(cpu.running_application(), None, "an applet is no game");
        let game = cpu.create_process();
        cpu.machine.process_mut(game).caller = Some((home, key));
        cpu.machine.process_mut(game).program_id = GAME;
        assert_eq!(cpu.running_application(), Some(GAME));
        cpu.process_mut()
            .am_applications
            .get_mut(&key)
            .unwrap()
            .process = Some(game);
        while cpu.next_applet_message().is_some() {}

        assert_eq!(call(&mut cpu, accessor, 101, &[]), 0, "to the foreground");
        assert!(!cpu.process().in_focus);
        assert_eq!(
            cpu.next_applet_message(),
            Some(AppletMessage::ChangeIntoBackground as u32)
        );

        cpu.end_process(game, Ending::Exited);
        assert_eq!(cpu.running_application(), None);
        assert!(cpu.process().in_focus);
        assert_eq!(
            cpu.next_applet_message(),
            Some(AppletMessage::ChangeIntoForeground as u32)
        );
        assert_eq!(call(&mut cpu, accessor, 1, &[]), 0);
        assert_eq!(cpu.mem.read_u8(TLS + 0x20).unwrap(), 1, "completed");
    }
}
