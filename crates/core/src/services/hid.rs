//! `hid`: controller negotiation and the shared memory input state is published in
//! ([`crate::cpu::hid_shmem`]).

use crate::cpu::Cpu;
use crate::services::input::vibration_device_info;
use crate::Result;

impl Cpu {
    /// HasBattery, HasLeftRightBattery, GetNpadInterfaceType, GetNpadLeftRightInterfaceType:
    /// the handheld pad is on the rails, player 1 on Bluetooth.
    fn npad_power_or_interface(&mut self, tls: u64, data: u64, cmd_id: Option<u32>) -> Result<()> {
        /// `HidNpadInterfaceType_Bluetooth` and `_Rail`.
        const BLUETOOTH: u8 = 1;
        const RAIL: u8 = 2;
        let handheld = self.mem.read_u32(data)? == crate::cpu::NPAD_ID_HANDHELD;
        let reply: &[u8] = match cmd_id {
            Some(403) => &[1],
            Some(404) if handheld => &[1, 1],
            Some(404) => &[0, 0],
            Some(406) if handheld => &[RAIL, RAIL],
            Some(406) => &[BLUETOOTH, BLUETOOTH],
            _ if handheld => &[RAIL],
            _ => &[BLUETOOTH],
        };
        self.write_ipc_response(tls, 0, &[], reply, &[])
    }

    /// Which `hid` interface a session stands for; `hid:dbg` is `IHidServer`, `hid:sys` is not.
    fn hid_interface_for(name: Option<&str>) -> String {
        match name {
            Some("hid") | Some("hid:dbg") | None => "hid:server".to_string(),
            Some(name) => name.to_string(),
        }
    }

    pub(crate) fn hid_request(&mut self, tls: u64, handle: u64, cmd_id: Option<u32>) -> Result<()> {
        const CONVERT_TO_DOMAIN: u32 = 0;
        if self.ipc_is_control_request(tls) {
            return match cmd_id {
                Some(CONVERT_TO_DOMAIN) => {
                    let name = Self::hid_interface_for(self.service_name(handle));
                    let obj = self.alloc_domain_object();
                    self.record_domain_object(handle, obj, &name);
                    self.write_ipc_response(tls, 0, &[], &obj.to_le_bytes(), &[])
                }
                _ => self.unimplemented_command(tls, "hid:control", cmd_id),
            };
        }
        let object_id = self.ipc_domain_object_id(tls);
        let iface = if self.ipc_is_domain_request(tls) {
            self.domain_interface(handle, object_id)
                .unwrap_or("hid:server")
                .to_string()
        } else {
            Self::hid_interface_for(self.service_name(handle))
        };
        let data = self.ipc_request_data(tls);
        match iface.as_str() {
            "hid:server" => match cmd_id {
                // CreateAppletResource(aruid) -> IAppletResource.
                Some(0) => {
                    self.reply_with_interface(tls, handle, "hid:applet-resource")?;
                    Ok(())
                }
                // Setters with no effect: shared memory always publishes the same connected pads.
                Some(1) | Some(11) | Some(21) | Some(31) | Some(66) | Some(67) | Some(91)
                | Some(103) | Some(104) | Some(107) | Some(109) | Some(122..=125) | Some(128)
                | Some(1000..=1004) => self.write_ipc_response(tls, 0, &[], &[], &[]),
                // SetGestureOutputRanges(u32 width, u32 height, u64 aruid): no gestures are synthesised.
                Some(92) => self.write_ipc_response(tls, 0, &[], &[], &[]),
                // Set/Get/ResetGyroscopeZeroDriftMode(handle, mode, aruid): stored and read back.
                Some(79) => {
                    self.gyroscope_zero_drift_mode = self.mem.read_u32(data.wrapping_add(4))?;
                    self.write_ipc_response(tls, 0, &[], &[], &[])
                }
                Some(80) => {
                    let mode = self.gyroscope_zero_drift_mode;
                    self.write_ipc_response(tls, 0, &[], &mode.to_le_bytes(), &[])
                }
                Some(81) => {
                    self.gyroscope_zero_drift_mode = GYROSCOPE_ZERO_DRIFT_STANDARD;
                    self.write_ipc_response(tls, 0, &[], &[], &[])
                }
                // IsSixAxisSensorAtRest(handle, aruid): the one host sensor, whatever the handle.
                Some(82) => {
                    let at_rest = u8::from(self.motion.at_rest());
                    self.write_ipc_response(tls, 0, &[], &[at_rest], &[])
                }
                // Enable/IsSixAxisSensorUnalteredPassthroughEnabled(flag, handle, aruid):
                // stored and read back; published samples are the same either way.
                Some(84) => {
                    self.six_axis_passthrough = self.mem.read_u8(data)? != 0;
                    self.write_ipc_response(tls, 0, &[], &[], &[])
                }
                Some(85) => {
                    let enabled = u8::from(self.six_axis_passthrough);
                    self.write_ipc_response(tls, 0, &[], &[enabled], &[])
                }
                // LoadSixAxisSensorCalibrationParameter(handle, aruid) -> 0x744 bytes: nothing
                // was ever stored by 86, so the zeroed block Eden answers with.
                Some(87) => {
                    if let Some((addr, len)) = self.ipc_output_buffer(tls, 0) {
                        self.mem
                            .fill_le(addr, 1, 0, len.min(SIX_AXIS_CALIBRATION_SIZE))?;
                    }
                    self.write_ipc_response(tls, 0, &[], &[], &[])
                }
                // GetSixAxisSensorIcInformation(handle, aruid) -> the sensor's ranges, in a
                // buffer: there is no sensor, so the defaults Eden answers with.
                Some(88) => {
                    if let Some((addr, len)) = self.ipc_output_buffer(tls, 0) {
                        let info = six_axis_ic_information();
                        for (i, &byte) in info.iter().take(len as usize).enumerate() {
                            self.mem
                                .write_u8(addr.wrapping_add(u64::from(i as u32)), byte)?;
                        }
                    }
                    self.write_ipc_response(tls, 0, &[], &[], &[])
                }
                // SetSupportedNpadStyleSet and its readback; the set also picks how the pad is published.
                Some(100) => {
                    let styles = self.mem.read_u32(data)?;
                    if styles != self.npad_style_set {
                        self.npad_style_set = styles;
                        if let Some(event) = self.npad_style_update_event {
                            self.signal_event(event);
                        }
                    }
                    self.write_ipc_response(tls, 0, &[], &[], &[])
                }
                Some(101) => {
                    let styles = self.npad_style_set;
                    self.write_ipc_response(tls, 0, &[], &styles.to_le_bytes(), &[])
                }
                // SetSupportedNpadIdType: the one pad goes in a slot the title reads.
                Some(102) => {
                    let mut ids = Vec::new();
                    if let Some((addr, len)) = self.ipc_input_buffer(tls, 0) {
                        for i in 0..len / 4 {
                            ids.push(self.mem.read_u32(addr.wrapping_add(u64::from(i * 4)))?);
                        }
                    }
                    self.npad_id_types = ids;
                    self.write_ipc_response(tls, 0, &[], &[], &[])
                }
                // AcquireNpadStyleSetUpdateEventHandle: one event, starting signalled since the pad is already published.
                Some(106) => {
                    let event = match self.npad_style_update_event {
                        Some(event) => event,
                        None => {
                            let event = self.alloc_console_event("hid:npad-style-update", true);
                            self.npad_style_update_event = Some(event);
                            event
                        }
                    };
                    self.signal_event(event);
                    self.write_ipc_reply(tls, 0, &[event], &[], &[], &[])
                }
                // GetPlayerLedPattern: player 1.
                Some(108) => self.write_ipc_response(tls, 0, &[], &1u64.to_le_bytes(), &[]),
                // Set/GetNpadJoyHoldType(aruid, u64).
                Some(120) => {
                    self.npad_joy_hold_type = self.mem.read_u64(data.wrapping_add(8))?;
                    // `GetNpadJoyHoldType` reads shared memory, so keep it in sync.
                    self.write_npad_condition();
                    self.write_ipc_response(tls, 0, &[], &[], &[])
                }
                Some(121) => {
                    let hold = self.npad_joy_hold_type;
                    self.write_ipc_response(tls, 0, &[], &hold.to_le_bytes(), &[])
                }
                // GetNpadHandheldActivationMode.
                Some(129) => self.write_ipc_response(tls, 0, &[], &0u64.to_le_bytes(), &[]),
                // Vibration: each motor's low and high band amplitudes; the host plays both motors
                // on its one dual-rumble actuator.
                // GetVibrationDeviceInfo(handle) -> { device_type, position }.
                Some(200) => {
                    let handle = self.mem.read_u32(data)?;
                    let (device_type, position) = vibration_device_info(handle);
                    let mut info = Vec::with_capacity(8);
                    info.extend_from_slice(&device_type.to_le_bytes());
                    info.extend_from_slice(&position.to_le_bytes());
                    self.write_ipc_response(tls, 0, &[], &info, &[])
                }
                // SendVibrationValue(handle, HidVibrationValue, aruid): amplitudes at +4 and +0xc.
                Some(201) => {
                    let handle = self.mem.read_u32(data)?;
                    let low = f32::from_bits(self.mem.read_u32(data.wrapping_add(4))?);
                    let high = f32::from_bits(self.mem.read_u32(data.wrapping_add(0xc))?);
                    self.set_vibration(handle, low, high);
                    self.write_ipc_response(tls, 0, &[], &[], &[])
                }
                // GetActualVibrationValue(handle, aruid).
                Some(202) => {
                    let handle = self.mem.read_u32(data)?;
                    let (low, high) = self.motor_vibration(handle);
                    let mut value = Vec::with_capacity(16);
                    value.extend_from_slice(&low.to_bits().to_le_bytes());
                    value.extend_from_slice(&160.0f32.to_bits().to_le_bytes());
                    value.extend_from_slice(&high.to_bits().to_le_bytes());
                    value.extend_from_slice(&320.0f32.to_bits().to_le_bytes());
                    self.write_ipc_response(tls, 0, &[], &value, &[])
                }
                // CreateActiveVibrationDeviceList -> IActiveVibrationDeviceList.
                Some(203) => {
                    self.reply_with_interface(tls, handle, "hid:vibration-devices")?;
                    Ok(())
                }
                // PermitVibration / Begin/EndPermitVibrationSession.
                Some(204) | Some(209) | Some(210) => self.write_ipc_response(tls, 0, &[], &[], &[]),
                // IsVibrationPermitted / IsVibrationDeviceMounted.
                Some(205) | Some(211) => {
                    self.write_ipc_response(tls, 0, &[], &1u8.to_le_bytes(), &[])
                }
                // SendVibrationValues(aruid, handles[], values[]): 4-byte handles, 16-byte values.
                Some(206) => {
                    let handles = self.ipc_input_buffer(tls, 0);
                    let values = self.ipc_input_buffer(tls, 1);
                    if let (Some((handles, handles_size)), Some((values, values_size))) =
                        (handles, values)
                    {
                        let count = (handles_size / 4).min(values_size / 16);
                        for i in 0..u64::from(count) {
                            let handle = self.mem.read_u32(handles + i * 4)?;
                            let value = values + i * 16;
                            let low = f32::from_bits(self.mem.read_u32(value)?);
                            let high = f32::from_bits(self.mem.read_u32(value + 8)?);
                            self.set_vibration(handle, low, high);
                        }
                    }
                    self.write_ipc_response(tls, 0, &[], &[], &[])
                }
                // HasBattery, HasLeftRightBattery, GetNpadInterfaceType, GetNpadLeftRightInterfaceType:
                // the handheld pad is on the rails, player 1 on Bluetooth.
                Some(403..=406) => self.npad_power_or_interface(tls, data, cmd_id),
                _ => self.unimplemented_command(tls, &iface, cmd_id),
            },
            // `IHidSystemServer`; command ids from libnx `hidsys.c`.
            "hid:sys" => match cmd_id {
                // GetPlatformConfig: rail interface and SIO MCU, as `set:sys` reports them.
                Some(161) => self.write_ipc_response(tls, 0, &[], &3u32.to_le_bytes(), &[]),
                // Acquire{Home,Sleep,Capture}ButtonEventHandle: never signalled.
                Some(101) => {
                    let event = self.alloc_event("hid:sys-home-button", true);
                    self.write_ipc_reply(tls, 0, &[event], &[], &[], &[])
                }
                Some(121) => {
                    let event = self.alloc_event("hid:sys-sleep-button", true);
                    self.write_ipc_reply(tls, 0, &[event], &[], &[], &[])
                }
                Some(141) => {
                    let event = self.alloc_event("hid:sys-capture-button", true);
                    self.write_ipc_reply(tls, 0, &[event], &[], &[], &[])
                }
                // AcquireJoyDetachOnBluetoothOffEventHandle / AcquireUniquePadConnectionEventHandle: never signalled.
                Some(751) | Some(702) => {
                    let name = if cmd_id == Some(751) {
                        "hid:sys-joy-detach"
                    } else {
                        "hid:sys-unique-pad-connection"
                    };
                    let event = self.alloc_event(name, true);
                    self.write_ipc_reply(tls, 0, &[event], &[], &[], &[])
                }
                // AcquireConnectionTriggerTimeoutEvent / AcquireDeviceRegisteredEventForControllerSupport: never signalled.
                Some(544) | Some(546) => {
                    let name = if cmd_id == Some(544) {
                        "hid:sys-connection-trigger-timeout"
                    } else {
                        "hid:sys-device-registered"
                    };
                    let event = self.alloc_event(name, true);
                    self.write_ipc_reply(tls, 0, &[event], &[], &[], &[])
                }
                // Activate{Home,Sleep,Capture}Button and EnableAppletToGetInput: no state to set.
                // SetSupportedNpadStyleSetAll is accepted without changing the set, which
                // ApplyNpadSystemCommonPolicy has already granted in full.
                Some(111) | Some(131) | Some(151) | Some(301) | Some(304) | Some(305)
                | Some(312) | Some(503) => self.write_ipc_response(tls, 0, &[], &[], &[]),
                // ApplyNpadSystemCommonPolicy(Full): how system applets ask for controllers; grants every publishable style.
                Some(303) | Some(308) => {
                    let styles = crate::cpu::supported_npad_style_set();
                    if styles != self.npad_style_set {
                        self.npad_style_set = styles;
                        if let Some(event) = self.npad_style_update_event {
                            self.signal_event(event);
                        }
                    }
                    self.write_ipc_response(tls, 0, &[], &[], &[])
                }
                // GetMaskedSupportedNpadStyleSet: every style the pad can be published in.
                Some(310) => {
                    let styles = crate::cpu::supported_npad_style_set();
                    self.write_ipc_response(tls, 0, &[], &styles.to_le_bytes(), &[])
                }
                // GetNpadCaptureButtonAssignment: no capture buttons assigned.
                Some(313) => self.write_ipc_response(tls, 0, &[], &0u64.to_le_bytes(), &[]),
                // GetAppletDetailedUiType(npad id): variant 0 and, in the last byte, the footer icon.
                Some(315) => {
                    let id = self.mem.read_u32(data)?;
                    let footer = self.npad_footer_type(id);
                    self.write_ipc_response(tls, 0, &[], &[0, 0, 0, footer], &[])
                }
                // The same four as `hid` commands 405, 406, 403 and 404.
                Some(316) => self.npad_power_or_interface(tls, data, Some(405)),
                Some(317) => self.npad_power_or_interface(tls, data, Some(406)),
                Some(318) => self.npad_power_or_interface(tls, data, Some(403)),
                Some(319) => self.npad_power_or_interface(tls, data, Some(404)),
                // GetUniquePadsFromNpad(npad id) -> count: no pad has a unique id, as in Eden.
                Some(321) => self.write_ipc_response(tls, 0, &[], &0u64.to_le_bytes(), &[]),
                // SetNpadSystemExtStateEnabled: the pad always carries SystemExt.
                Some(322) => self.write_ipc_response(tls, 0, &[], &[], &[]),
                // GetLastActiveUniquePad: id 0, which names no pad, since none has a unique id.
                Some(323) => self.write_ipc_response(tls, 0, &[], &0u64.to_le_bytes(), &[]),
                // IsButtonConfigStorage{Embedded,Full,Left,Right}Empty(slot): no button remap was ever saved.
                Some(1255..=1258) => self.write_ipc_response(tls, 0, &[], &[1u8], &[]),
                // Firmware update setup and teardown: no pad firmware to flash.
                Some(1000) | Some(1120) | Some(1131) | Some(1135) => {
                    self.write_ipc_response(tls, 0, &[], &[], &[])
                }
                // CheckUsbFirmwareUpdateRequired: no.
                Some(1132) => self.write_ipc_response(tls, 0, &[], &[0u8], &[]),
                // IsJoyConRailEnabled / IsJoyConAttachedOnAllRail: true, matching handheld mode.
                Some(523) | Some(525) => self.write_ipc_response(tls, 0, &[], &[1u8], &[]),
                // IsUsbFullKeyControllerEnabled: no.
                Some(850) => self.write_ipc_response(tls, 0, &[], &[0u8], &[]),
                // IsHandheldButtonPressedOnConsoleMode: no. The controller applet aborts with 10-0221 when it is refused.
                Some(870) => self.write_ipc_response(tls, 0, &[], &[0u8], &[]),
                // SetTouchScreenMagnification / SetTouchScreenDefaultConfiguration / SetForceHandheldStyleVibration.
                Some(1150) | Some(1152) | Some(1155) => {
                    self.write_ipc_response(tls, 0, &[], &[], &[])
                }
                // GetTouchScreenFirmwareVersion: FTS version 0x31, device identifier "TS".
                Some(1151) => {
                    let mut version = [0u8; 0x10];
                    version[0] = 0x31;
                    version[4..8].copy_from_slice(&0x5354u32.to_le_bytes());
                    self.write_ipc_response(tls, 0, &[], &version, &[])
                }
                // GetTouchScreenDefaultConfiguration: mode 0 is `UseSystemSetting`.
                Some(1153) => self.write_ipc_response(tls, 0, &[], &[0u8; 0x10], &[]),
                // GetLastActiveNpad: always npad 0.
                Some(306) => self.write_ipc_response(tls, 0, &[], &0u32.to_le_bytes(), &[]),
                // GetNpadFullKeyGripColor(npad id) -> left and right grip colours.
                Some(309) => {
                    let (left, right) = self.npad_full_key_grip_color(self.mem.read_u32(data)?);
                    let reply = [left.to_le_bytes(), right.to_le_bytes()].concat();
                    self.write_ipc_response(tls, 0, &[], &reply, &[])
                }
                // GetUniquePadIds: none.
                Some(703) => self.write_ipc_response(tls, 0, &[], &0i64.to_le_bytes(), &[]),
                // GetRegisteredDevices (543 before 13.0.0, 548 after) and, from 20.0.0, its
                // ForControllerSupport form (551): no Bluetooth pairings; connected pads come from
                // shared memory. The controller applet aborts with 10-0221 when either is refused.
                Some(543) | Some(548) | Some(551) => {
                    self.write_ipc_response(tls, 0, &[], &0i64.to_le_bytes(), &[])
                }
                // SetNotificationLedPattern and its timeout form.
                Some(830) | Some(831) => self.write_ipc_response(tls, 0, &[], &[], &[]),
                _ => self.unimplemented_command(tls, &iface, cmd_id),
            },
            // IActiveVibrationDeviceList::InitializeVibrationDevice.
            "hid:vibration-devices" => match cmd_id {
                Some(0) => self.write_ipc_response(tls, 0, &[], &[], &[]),
                _ => self.unimplemented_command(tls, &iface, cmd_id),
            },
            // IAppletResource: hands over the input shared memory.
            "hid:applet-resource" => match cmd_id {
                Some(0) => {
                    let shmem = self.alloc_handle();
                    self.process_mut().hid_shmem_handle = Some(shmem);
                    self.write_ipc_reply(tls, 0, &[shmem], &[], &[], &[])
                }
                _ => self.unimplemented_command(tls, &iface, cmd_id),
            },
            _ => self.unimplemented_command(tls, &iface, cmd_id),
        }
    }
}

/// `GyroscopeZeroDriftMode_Standard`, the default and what Reset restores.
pub(crate) const GYROSCOPE_ZERO_DRIFT_STANDARD: u32 = 1;

/// `SixAxisSensorCalibrationParameter`'s size; its layout is unknown.
const SIX_AXIS_CALIBRATION_SIZE: u32 = 0x744;

/// `SixAxisSensorIcInformation` (0xC8 bytes): the gyroscope's range in degrees per
/// second and the accelerometer's in G, each with its bounds and calibration matrices.
fn six_axis_ic_information() -> Vec<u8> {
    const RANGE_GYRO: [f32; 1] = [2000.0];
    const BOUNDS_GYRO: [f32; 6] = [-10.0, -10.0, -10.0, 10.0, 10.0, 10.0];
    const RANGE_ACCEL: [f32; 1] = [8.0];
    const BOUNDS_ACCEL: [f32; 6] = [-0.0612, -0.0612, -0.0612, 0.0612, 0.0612, 0.0612];
    const LOW: [f32; 9] = [
        0.95, -0.003, -0.003, -0.003, 0.95, -0.003, -0.003, -0.003, 0.95,
    ];
    const HIGH: [f32; 9] = [1.05, 0.003, 0.003, 0.003, 1.05, 0.003, 0.003, 0.003, 1.05];
    [
        &RANGE_GYRO[..],
        &BOUNDS_GYRO,
        &LOW,
        &HIGH,
        &RANGE_ACCEL,
        &BOUNDS_ACCEL,
        &LOW,
        &HIGH,
    ]
    .concat()
    .iter()
    .flat_map(|value| value.to_le_bytes())
    .collect()
}

#[cfg(test)]
mod tests {
    use crate::cpu::Cpu;
    use crate::kernel::ipc::testing::*;

    #[test]
    fn six_axis_ic_information_fills_the_buffer_with_the_sensor_ranges() {
        // Nintendo Switch Sports asks after its first scene change; a refusal reads as no sensor.
        const BUFFER: u64 = 0x3_0000;
        // { handle, padding, aruid }
        let mut payload = 0x2000_0000u32.to_le_bytes().to_vec();
        payload.extend_from_slice(&[0; 12]);
        let mut cpu = request_with_recv_static(88, &payload, BUFFER, 0xC8);
        cpu.mem.map_zero(BUFFER, 0x1000).unwrap();
        cpu.register_service_handle(9, "hid");
        cpu.hid_request(TLS, 9, Some(88)).unwrap();
        assert_eq!(cpu.mem.read_u32(TLS + 0x18).unwrap(), 0, "a refusal");
        let float = |at: u64| f32::from_bits(cpu.mem.read_u32(BUFFER + at).unwrap());
        assert_eq!(super::six_axis_ic_information().len(), 0xC8);
        assert_eq!(float(0), 2000.0, "the gyroscope's range");
        assert_eq!(float(0x64), 8.0, "the accelerometer's range");
        assert_eq!(float(0xC4), 1.05, "the last calibration entry");
    }

    #[test]
    fn six_axis_calibration_is_loaded_as_a_zeroed_block() {
        // Nintendo Switch Sports asks for it with a map-alias buffer and retries on a refusal.
        const BUFFER: u64 = 0x3_0000;
        let size = super::SIX_AXIS_CALIBRATION_SIZE;
        // { handle, padding, aruid }
        let mut payload = 0x2000_0000u32.to_le_bytes().to_vec();
        payload.extend_from_slice(&[0; 12]);
        let mut cpu = request_with_recv_buffer(87, &payload, BUFFER, size);
        cpu.mem.map_zero(BUFFER, 0x1000).unwrap();
        cpu.mem.fill_le(BUFFER, 1, 0xAA, 0x1000).unwrap();
        cpu.register_service_handle(9, "hid");
        cpu.hid_request(TLS, 9, Some(87)).unwrap();
        assert_eq!(cpu.mem.read_u32(TLS + 0x18).unwrap(), 0, "a refusal");
        assert_eq!(cpu.mem.read_u8(BUFFER).unwrap(), 0, "the first byte");
        assert_eq!(
            cpu.mem.read_u8(BUFFER + u64::from(size) - 1).unwrap(),
            0,
            "the last byte"
        );
        assert_eq!(
            cpu.mem.read_u8(BUFFER + u64::from(size)).unwrap(),
            0xAA,
            "past the block"
        );
    }

    #[test]
    fn gyroscope_zero_drift_mode_reads_back_what_was_set_until_reset() {
        let call = |cpu: &mut Cpu, cmd: u32, payload: &[u8]| -> u32 {
            let mut next = request(false, cmd, payload);
            next.gyroscope_zero_drift_mode = cpu.gyroscope_zero_drift_mode;
            next.register_service_handle(9, "hid");
            next.hid_request(TLS, 9, Some(cmd)).unwrap();
            assert_eq!(
                next.mem.read_u32(TLS + 0x18).unwrap(),
                0,
                "cmd {cmd} refused"
            );
            *cpu = next;
            cpu.mem.read_u32(TLS + 0x20).unwrap()
        };
        // { handle, mode, aruid }
        let mut set = 0x2000_0000u32.to_le_bytes().to_vec();
        set.extend_from_slice(&2u32.to_le_bytes());
        set.extend_from_slice(&0u64.to_le_bytes());
        let query = [0u8; 16];

        let mut cpu = request(false, 80, &query);
        assert_eq!(call(&mut cpu, 80, &query), 1, "the default is Standard");
        call(&mut cpu, 79, &set);
        assert_eq!(call(&mut cpu, 80, &query), 2);
        call(&mut cpu, 81, &query);
        assert_eq!(call(&mut cpu, 80, &query), 1);
    }

    #[test]
    fn six_axis_unaltered_passthrough_reads_back_what_was_set() {
        // Nintendo Switch Sports sets it, reads it back, and panics on a refusal of either.
        let ask = |cpu: &mut Cpu| -> u8 {
            let mut probe = request(false, 85, &[0; 16]);
            probe.six_axis_passthrough = cpu.six_axis_passthrough;
            probe.register_service_handle(9, "hid");
            probe.hid_request(TLS, 9, Some(85)).unwrap();
            assert_eq!(probe.mem.read_u32(TLS + 0x18).unwrap(), 0, "a refusal");
            probe.mem.read_u8(TLS + 0x20).unwrap()
        };

        for enable in [1u8, 0] {
            // { enable, padding, handle, aruid }
            let mut payload = vec![enable, 0, 0, 0];
            payload.extend_from_slice(&0x2000_0000u32.to_le_bytes());
            payload.extend_from_slice(&0u64.to_le_bytes());
            let mut cpu = request(false, 84, &payload);
            cpu.register_service_handle(9, "hid");
            cpu.hid_request(TLS, 9, Some(84)).unwrap();
            assert_eq!(cpu.mem.read_u32(TLS + 0x18).unwrap(), 0, "a refusal");
            assert_eq!(ask(&mut cpu), enable, "after setting {enable}");
        }
    }

    /// Map the console's hid block at `addr`, as `svcMapSharedMemory` does.
    fn map_hid(cpu: &mut Cpu, addr: u64) {
        let block = cpu.hid_shmem.clone();
        cpu.mem.map_shared(addr, &block).unwrap();
        cpu.process_mut().hid_shmem_addr = addr;
        cpu.hid_mapped = true;
    }

    #[test]
    fn every_process_that_maps_hid_sees_the_same_pad() {
        use crate::cpu::hid_shmem as h;
        const SHMEM: u64 = 0x3000_0000;
        const BUTTONS: u64 = 0x5;

        let mut cpu = Cpu::new();
        map_hid(&mut cpu, SHMEM);
        let other = cpu.create_process();
        cpu.in_process(other, |cpu| map_hid(cpu, SHMEM));
        cpu.set_gamepad_state(BUTTONS, 0, 0, 0, 0);

        let entry = h::NPAD + h::HANDHELD_SLOT * h::ENTRY_SIZE;
        for pid in [crate::cpu::ROOT_PID, other] {
            let mem = &cpu.processes[&pid].mem;
            let lifo = entry + h::SYSTEM_EXT_LIFO + h::LIFO_STORAGE;
            assert_eq!(
                mem.read_u64(SHMEM + u64::from(lifo + h::STATE_BUTTONS))
                    .unwrap(),
                BUTTONS,
                "process {pid} does not see the pad"
            );
        }
    }

    #[test]
    fn the_motion_sensor_is_published_in_the_handheld_six_axis_lifo() {
        use crate::cpu::hid_shmem as h;
        const SHMEM: u64 = 0x3000_0000;

        let mut cpu = Cpu::new();
        map_hid(&mut cpu, SHMEM);
        cpu.cycles = crate::kernel::sched::HID_SAMPLE_PERIOD_CYCLES + 1;
        cpu.push_motion_sample([0.0, 0.0, -1.0], [0.0, 0.0, 1.0]);
        cpu.hid_tick();

        let lifo = SHMEM
            + u64::from(
                h::NPAD
                    + h::HANDHELD_SLOT * h::ENTRY_SIZE
                    + h::SIX_AXIS_FULL_KEY_LIFO
                    + h::SIX_AXIS_HANDHELD * h::SIX_AXIS_LIFO_SIZE,
            );
        assert_eq!(
            cpu.mem.read_u64(lifo + u64::from(h::LIFO_COUNT)).unwrap(),
            1
        );
        let state = lifo + u64::from(h::LIFO_STORAGE + h::SIX_AXIS_STATE);
        let float = |at: u32| {
            f32::from_bits(
                cpu.mem
                    .read_u32(state + u64::from(h::SIX_AXIS_FLOATS + at))
                    .unwrap(),
            )
        };
        assert_eq!(float(8), -1.0, "acceleration z");
        assert_eq!(float(20), 1.0, "angular velocity z");
        assert!(
            (float(32) - 1.0 / 200.0).abs() < 1e-6,
            "one tick of rotation about z"
        );
        assert_eq!(
            cpu.mem
                .read_u32(state + u64::from(h::SIX_AXIS_ATTRIBUTES))
                .unwrap(),
            h::SIX_AXIS_ATTR_CONNECTED
        );
        // A turn about z leaves the z axis where it was and tips x toward y.
        assert_eq!(float(68), 1.0, "orientation zz");
        assert!(float(36) > 0.99 && float(40) > 0.0, "orientation x row");

        cpu.disconnect_motion();
        cpu.cycles += crate::kernel::sched::HID_SAMPLE_PERIOD_CYCLES;
        cpu.hid_tick();
        let newest = newest_six_axis_state(&cpu, lifo);
        assert_eq!(
            cpu.mem
                .read_u32(newest + u64::from(h::SIX_AXIS_ATTRIBUTES))
                .unwrap(),
            0
        );
    }

    /// The state behind a six-axis LIFO's tail.
    fn newest_six_axis_state(cpu: &Cpu, lifo: u64) -> u64 {
        use crate::cpu::hid_shmem as h;
        let tail = cpu.mem.read_u64(lifo + u64::from(h::LIFO_TAIL)).unwrap();
        lifo + u64::from(h::LIFO_STORAGE + h::SIX_AXIS_STATE)
            + tail * u64::from(h::SIX_AXIS_STORAGE_SIZE)
    }

    #[test]
    fn each_motion_sample_is_its_own_entry_in_the_six_axis_ring() {
        use crate::cpu::hid_shmem as h;
        const SHMEM: u64 = 0x3000_0000;
        let period = crate::kernel::sched::HID_SAMPLE_PERIOD_CYCLES;

        let mut cpu = Cpu::new();
        map_hid(&mut cpu, SHMEM);
        let lifo = SHMEM
            + u64::from(
                h::NPAD
                    + h::HANDHELD_SLOT * h::ENTRY_SIZE
                    + h::SIX_AXIS_FULL_KEY_LIFO
                    + h::SIX_AXIS_HANDHELD * h::SIX_AXIS_LIFO_SIZE,
            );
        let accel_x = |cpu: &Cpu, state: u64| {
            f32::from_bits(
                cpu.mem
                    .read_u32(state + u64::from(h::SIX_AXIS_FLOATS))
                    .unwrap(),
            )
        };
        let sampling_number = |cpu: &Cpu, state: u64| {
            cpu.mem
                .read_u64(state + u64::from(h::SIX_AXIS_SAMPLING_NUMBER))
                .unwrap()
        };

        for x in [0.1, 0.2, 0.3] {
            cpu.push_motion_sample([x, 0.0, -1.0], [0.0; 3]);
        }
        let mut published = Vec::new();
        for _ in 0..4 {
            cpu.cycles += period + 1;
            cpu.hid_tick();
            let state = newest_six_axis_state(&cpu, lifo);
            published.push((accel_x(&cpu, state), sampling_number(&cpu, state)));
        }
        // The fourth tick finds the backlog empty and holds the last sample.
        assert_eq!(
            published.iter().map(|&(x, _)| x).collect::<Vec<_>>(),
            [0.1, 0.2, 0.3, 0.3]
        );
        assert!(published.windows(2).all(|w| w[1].1 == w[0].1 + 1));
        assert_eq!(
            cpu.mem.read_u64(lifo + u64::from(h::LIFO_COUNT)).unwrap(),
            4
        );

        // The ring keeps the 17 newest and wraps its tail.
        for _ in 0..20 {
            cpu.push_motion_sample([0.5, 0.0, -1.0], [0.0; 3]);
            cpu.cycles += period + 1;
            cpu.hid_tick();
        }
        assert_eq!(
            cpu.mem.read_u64(lifo + u64::from(h::LIFO_COUNT)).unwrap(),
            17
        );
        assert!(cpu.mem.read_u64(lifo + u64::from(h::LIFO_TAIL)).unwrap() < 17);
    }

    #[test]
    fn a_motion_backlog_drops_its_oldest_samples_once_full() {
        use crate::cpu::hid_shmem as h;
        const SHMEM: u64 = 0x3000_0000;

        let mut cpu = Cpu::new();
        map_hid(&mut cpu, SHMEM);
        let lifo = SHMEM
            + u64::from(
                h::NPAD
                    + h::HANDHELD_SLOT * h::ENTRY_SIZE
                    + h::SIX_AXIS_FULL_KEY_LIFO
                    + h::SIX_AXIS_HANDHELD * h::SIX_AXIS_LIFO_SIZE,
            );
        // Far more than the core keeps between ticks.
        for i in 0..100 {
            cpu.push_motion_sample([i as f32, 0.0, -1.0], [0.0; 3]);
        }
        cpu.cycles += crate::kernel::sched::HID_SAMPLE_PERIOD_CYCLES + 1;
        cpu.hid_tick();
        let state = newest_six_axis_state(&cpu, lifo);
        let first = f32::from_bits(
            cpu.mem
                .read_u32(state + u64::from(h::SIX_AXIS_FLOATS))
                .unwrap(),
        );
        assert!(first > 90.0, "published {first}, an old sample");
    }

    #[test]
    fn the_pad_is_published_in_a_style_the_title_actually_asked_for() {
        // A title that supports Joy-Con pairs but not Pro Controllers must find a style it asked for.
        use crate::cpu::hid_shmem as h;
        const SHMEM: u64 = 0x3000_0000;

        let mut cpu = request(false, 100, &h::STYLE_JOY_DUAL.to_le_bytes());
        map_hid(&mut cpu, SHMEM);
        cpu.register_service_handle(9, "hid");
        cpu.hid_request(TLS, 9, Some(100)).unwrap();
        assert_eq!(cpu.mem.read_u32(TLS + 0x18).unwrap(), 0);

        cpu.set_gamepad_state(0x3, 0, 0, 0, 0);

        // Player 1 is a dual pair, with its state in the joy_dual LIFO.
        let slot = h::NPAD;
        assert_eq!(
            cpu.mem
                .read_u32(SHMEM + u64::from(slot + h::STYLE_SET))
                .unwrap(),
            h::STYLE_JOY_DUAL
        );
        assert_eq!(
            cpu.mem
                .read_u32(SHMEM + u64::from(slot + h::DEVICE_TYPE))
                .unwrap(),
            h::DEVICE_JOY_LEFT | h::DEVICE_JOY_RIGHT
        );
        let entry = slot + h::JOY_DUAL_LIFO + h::LIFO_STORAGE;
        assert_eq!(
            cpu.mem
                .read_u64(SHMEM + u64::from(entry + h::STATE_BUTTONS))
                .unwrap(),
            0x3
        );
        assert_eq!(
            cpu.mem
                .read_u32(SHMEM + u64::from(entry + h::STATE_ATTRIBUTES))
                .unwrap()
                & 1,
            1
        );
        // Nothing in the Pro Controller's LIFO.
        let full_key = slot + h::FULL_KEY_LIFO + h::LIFO_STORAGE;
        assert_eq!(
            cpu.mem
                .read_u64(SHMEM + u64::from(full_key + h::STATE_BUTTONS))
                .unwrap(),
            0
        );

        // The handheld slot, which the title did not ask for, is empty.
        let handheld = h::NPAD + h::HANDHELD_SLOT * h::ENTRY_SIZE;
        assert_eq!(
            cpu.mem
                .read_u32(SHMEM + u64::from(handheld + h::STYLE_SET))
                .unwrap(),
            0
        );
    }

    #[test]
    fn there_is_one_pad_in_the_one_slot_the_title_can_use() {
        use crate::cpu::hid_shmem as h;
        use crate::cpu::OperationMode::{Docked, Handheld};
        const SHMEM: u64 = 0x3000_0000;
        const BUTTONS: u64 = 0x3;
        const PLAYER_1: u32 = 0;

        let both = h::STYLE_FULL_KEY | h::STYLE_HANDHELD;
        for (styles, ids, mode, slot, style, lifo) in [
            (
                both,
                vec![],
                Handheld,
                h::HANDHELD_SLOT,
                h::STYLE_HANDHELD,
                h::HANDHELD_LIFO,
            ),
            (
                both,
                vec![],
                Docked,
                PLAYER_1,
                h::STYLE_FULL_KEY,
                h::FULL_KEY_LIFO,
            ),
            (
                both,
                vec![0],
                Handheld,
                PLAYER_1,
                h::STYLE_FULL_KEY,
                h::FULL_KEY_LIFO,
            ),
            (
                both,
                vec![0x20],
                Docked,
                h::HANDHELD_SLOT,
                h::STYLE_HANDHELD,
                h::HANDHELD_LIFO,
            ),
            (
                h::STYLE_HANDHELD,
                vec![],
                Docked,
                h::HANDHELD_SLOT,
                h::STYLE_HANDHELD,
                h::HANDHELD_LIFO,
            ),
            (
                h::STYLE_FULL_KEY,
                vec![],
                Handheld,
                PLAYER_1,
                h::STYLE_FULL_KEY,
                h::FULL_KEY_LIFO,
            ),
            (
                0,
                vec![],
                Handheld,
                h::HANDHELD_SLOT,
                h::STYLE_HANDHELD,
                h::HANDHELD_LIFO,
            ),
            (
                0,
                vec![],
                Docked,
                PLAYER_1,
                h::STYLE_FULL_KEY,
                h::FULL_KEY_LIFO,
            ),
        ] {
            let case = format!("styles {styles:#x}, ids {ids:?}, {mode:?}");
            let mut cpu = request(false, 100, &styles.to_le_bytes());
            map_hid(&mut cpu, SHMEM);
            cpu.register_service_handle(9, "hid");
            cpu.hid_request(TLS, 9, Some(100)).unwrap();
            cpu.npad_id_types = ids;
            cpu.set_operation_mode(mode);
            cpu.set_gamepad_state(BUTTONS, 0, 0, 0, 0);

            let entry = |slot: u32| h::NPAD + slot * h::ENTRY_SIZE;
            let live = entry(slot);
            assert_eq!(
                cpu.mem
                    .read_u32(SHMEM + u64::from(live + h::STYLE_SET))
                    .unwrap(),
                style,
                "{case}"
            );
            let state = live + lifo + h::LIFO_STORAGE;
            assert_eq!(
                cpu.mem
                    .read_u64(SHMEM + u64::from(state + h::STATE_BUTTONS))
                    .unwrap(),
                BUTTONS,
                "{case}"
            );

            let idle = entry(if slot == PLAYER_1 {
                h::HANDHELD_SLOT
            } else {
                PLAYER_1
            });
            assert_eq!(
                cpu.mem
                    .read_u32(SHMEM + u64::from(idle + h::STYLE_SET))
                    .unwrap(),
                0,
                "{case}"
            );
            for lifo in [lifo, h::SYSTEM_EXT_LIFO] {
                let state = idle + lifo + h::LIFO_STORAGE;
                assert_eq!(
                    cpu.mem
                        .read_u64(SHMEM + u64::from(state + h::STATE_BUTTONS))
                        .unwrap(),
                    0,
                    "{case}"
                );
                assert_eq!(
                    cpu.mem
                        .read_u32(SHMEM + u64::from(state + h::STATE_ATTRIBUTES))
                        .unwrap(),
                    0,
                    "{case}"
                );
            }
        }
    }

    #[test]
    fn a_lone_joy_con_is_player_1_in_its_own_style_when_the_title_takes_one() {
        use crate::cpu::hid_shmem as h;
        use crate::cpu::HostPad;
        use crate::cpu::OperationMode::Handheld;
        const SHMEM: u64 = 0x3000_0000;
        const BUTTONS: u64 = 0x1;
        const PLAYER_1: u32 = 0;

        let every = h::STYLE_FULL_KEY
            | h::STYLE_HANDHELD
            | h::STYLE_JOY_DUAL
            | h::STYLE_JOY_LEFT
            | h::STYLE_JOY_RIGHT;
        for (styles, pad, slot, style, lifo) in [
            (
                every,
                HostPad::JoyRight,
                PLAYER_1,
                h::STYLE_JOY_RIGHT,
                h::JOY_RIGHT_LIFO,
            ),
            (
                every,
                HostPad::JoyLeft,
                PLAYER_1,
                h::STYLE_JOY_LEFT,
                h::JOY_LEFT_LIFO,
            ),
            (
                h::STYLE_FULL_KEY | h::STYLE_HANDHELD,
                HostPad::JoyRight,
                h::HANDHELD_SLOT,
                h::STYLE_HANDHELD,
                h::HANDHELD_LIFO,
            ),
        ] {
            let case = format!("styles {styles:#x}, {pad:?}");
            let mut cpu = request(false, 100, &styles.to_le_bytes());
            map_hid(&mut cpu, SHMEM);
            cpu.register_service_handle(9, "hid");
            cpu.hid_request(TLS, 9, Some(100)).unwrap();
            cpu.set_operation_mode(Handheld);
            cpu.set_host_pad(pad);
            cpu.set_gamepad_state(BUTTONS, 0, 0, 0, 0);

            let live = h::NPAD + slot * h::ENTRY_SIZE;
            assert_eq!(
                cpu.mem
                    .read_u32(SHMEM + u64::from(live + h::STYLE_SET))
                    .unwrap(),
                style,
                "{case}"
            );
            let state = live + lifo + h::LIFO_STORAGE;
            assert_eq!(
                cpu.mem
                    .read_u64(SHMEM + u64::from(state + h::STATE_BUTTONS))
                    .unwrap(),
                BUTTONS,
                "{case}"
            );
        }
    }

    #[test]
    fn player_1_is_wireless_with_the_battery_and_colours_its_controller_reports() {
        use crate::cpu::hid_shmem as h;
        use crate::cpu::OperationMode::Docked;
        use crate::cpu::{HostController, HostPad, PadColors};
        const SHMEM: u64 = 0x3000_0000;
        const BODY: u32 = 0xff32_3232;
        const BUTTONS: u32 = 0xff0a_0a0a;

        let mut cpu = request(false, 100, &h::STYLE_JOY_LEFT.to_le_bytes());
        map_hid(&mut cpu, SHMEM);
        cpu.register_service_handle(9, "hid");
        cpu.hid_request(TLS, 9, Some(100)).unwrap();
        let word = |cpu: &Cpu, at: u32| cpu.mem.read_u32(SHMEM + u64::from(at)).unwrap();
        let player_1 = h::NPAD;

        cpu.set_operation_mode(Docked);
        cpu.set_gamepad_state(0, 0, 0, 0, 0);
        let attributes = word(
            &cpu,
            player_1 + h::JOY_LEFT_LIFO + h::LIFO_STORAGE + h::STATE_ATTRIBUTES,
        );
        assert_eq!(attributes, h::ATTR_CONNECTED | h::ATTR_LEFT_CONNECTED);
        let properties = word(&cpu, player_1 + h::SYSTEM_PROPERTIES);
        assert_eq!(
            properties & (h::SYSTEM_PROP_POWER_CONNECTED | h::SYSTEM_PROP_CHARGING),
            0
        );
        assert_eq!(word(&cpu, player_1 + h::BATTERY_LEVEL), h::BATTERY_FULL);

        cpu.set_host_pad(HostPad::JoyLeft);
        cpu.set_host_controller(Some(HostController {
            pad: HostPad::JoyLeft,
            colors: Some(PadColors {
                body: BODY,
                buttons: BUTTONS,
                grips: (0, 0),
            }),
            battery: 2,
            charging: true,
            powered: false,
        }));
        cpu.set_gamepad_state(0, 0, 0, 0, 0);
        let properties = word(&cpu, player_1 + h::SYSTEM_PROPERTIES);
        assert_eq!(
            properties & h::SYSTEM_PROP_CHARGING,
            h::SYSTEM_PROP_CHARGING
        );
        assert_eq!(properties & h::SYSTEM_PROP_POWER_CONNECTED, 0);
        assert_eq!(word(&cpu, player_1 + h::BATTERY_LEVEL), 2);
        let joy_color: Vec<u32> = (0..5)
            .map(|i| word(&cpu, player_1 + h::JOY_COLOR + i * 4))
            .collect();
        assert_eq!(
            joy_color,
            [0, BODY, BUTTONS, 0, 0],
            "only the left half has colours"
        );

        // On the rails, the pad is the console's, not the host controller.
        let mut cpu = request(false, 100, &h::STYLE_HANDHELD.to_le_bytes());
        map_hid(&mut cpu, SHMEM);
        cpu.register_service_handle(9, "hid");
        cpu.hid_request(TLS, 9, Some(100)).unwrap();
        cpu.set_host_controller(Some(HostController {
            pad: HostPad::Full,
            colors: Some(PadColors {
                body: BODY,
                buttons: BUTTONS,
                grips: (0, 0),
            }),
            battery: 1,
            charging: false,
            powered: false,
        }));
        cpu.set_gamepad_state(0, 0, 0, 0, 0);
        let handheld = h::NPAD + h::HANDHELD_SLOT * h::ENTRY_SIZE;
        let properties = word(&cpu, handheld + h::SYSTEM_PROPERTIES);
        assert_eq!(
            properties & h::SYSTEM_PROP_POWER_CONNECTED,
            h::SYSTEM_PROP_POWER_CONNECTED
        );
        assert_eq!(word(&cpu, handheld + h::BATTERY_LEVEL), h::BATTERY_FULL);
        assert_eq!(word(&cpu, handheld + h::FULL_KEY_COLOR + 4), 0);
    }

    #[test]
    fn a_change_of_host_pad_signals_the_style_update_event() {
        let mut cpu = request(false, 106, &[0; 16]);
        cpu.register_service_handle(9, "hid");
        cpu.hid_request(TLS, 9, Some(106)).unwrap();
        let event = cpu.npad_style_update_event.unwrap();
        cpu.clear_event(event);

        cpu.set_host_pad(crate::cpu::HostPad::JoyRight);
        assert_eq!(cpu.event_signaled(event), Some(true));
    }

    #[test]
    fn the_pad_carries_the_system_ext_lifo_the_home_menu_reads() {
        // SystemExt is a second copy the pad carries, whatever style was asked for.
        use crate::cpu::hid_shmem as h;
        const SHMEM: u64 = 0x3000_0000;

        let mut cpu = request(false, 100, &h::STYLE_JOY_DUAL.to_le_bytes());
        map_hid(&mut cpu, SHMEM);
        cpu.register_service_handle(9, "hid");
        cpu.hid_request(TLS, 9, Some(100)).unwrap();
        cpu.set_gamepad_state(0x3, 1000, -2000, 3000, -4000);

        let slot = h::NPAD;
        let entry = slot + h::SYSTEM_EXT_LIFO + h::LIFO_STORAGE;
        assert_eq!(
            cpu.mem
                .read_u64(SHMEM + u64::from(entry + h::STATE_BUTTONS))
                .unwrap(),
            0x3,
            "player 1 publishes buttons in the SystemExt LIFO"
        );
        assert_eq!(
            cpu.mem
                .read_u32(SHMEM + u64::from(entry + h::STATE_STICK_L))
                .unwrap() as i32,
            1000,
            "player 1 publishes sticks there too"
        );
        assert_eq!(
            cpu.mem
                .read_u64(SHMEM + u64::from(slot + h::SYSTEM_EXT_LIFO + h::LIFO_COUNT))
                .unwrap(),
            1,
            "player 1's SystemExt LIFO header says it holds an entry"
        );

        // The style tag names only the physical controller.
        assert_eq!(
            cpu.mem
                .read_u32(SHMEM + u64::from(h::NPAD + h::STYLE_SET))
                .unwrap(),
            h::STYLE_JOY_DUAL
        );
    }

    #[test]
    fn apply_npad_system_common_policy_is_how_an_applet_asks_for_controllers() {
        // System applets configure input with this instead of `SetSupportedNpadStyleSet`.
        let mut cpu = request(false, 303, &[]);
        cpu.register_service_handle(9, "hid:sys");
        cpu.hid_request(TLS, 9, Some(303)).unwrap();
        assert_eq!(cpu.mem.read_u32(TLS + 0x18).unwrap(), 0);
        assert_eq!(
            cpu.npad_style_set,
            crate::cpu::supported_npad_style_set(),
            "the policy grants every style this console can publish"
        );

        // 310 must agree with 303.
        marshal(&mut cpu, false, 310, &[]);
        cpu.hid_request(TLS, 9, Some(310)).unwrap();
        assert_eq!(
            cpu.mem.read_u32(TLS + 0x20).unwrap(),
            crate::cpu::supported_npad_style_set()
        );
    }

    #[test]
    fn the_home_menu_finds_no_active_unique_pad_and_no_saved_button_config() {
        let mut cpu = request(false, 323, &[]);
        cpu.mem.write_u64(TLS + 0x20, u64::MAX).unwrap();
        cpu.register_service_handle(9, "hid:sys");
        cpu.hid_request(TLS, 9, Some(323)).unwrap();
        assert_eq!(cpu.mem.read_u32(TLS + 0x18).unwrap(), 0, "323 refused");
        assert_eq!(cpu.mem.read_u64(TLS + 0x20).unwrap(), 0, "a unique pad id");

        for cmd in 1255..=1258 {
            marshal(&mut cpu, false, cmd, &0u32.to_le_bytes());
            cpu.mem.write_u8(TLS + 0x20, 0).unwrap();
            cpu.hid_request(TLS, 9, Some(cmd)).unwrap();
            assert_eq!(cpu.mem.read_u32(TLS + 0x18).unwrap(), 0, "{cmd} refused");
            assert_eq!(
                cpu.mem.read_u8(TLS + 0x20).unwrap(),
                1,
                "{cmd}: storage empty"
            );
        }
    }

    #[test]
    fn the_controller_applet_is_told_which_icon_the_pad_has() {
        use crate::cpu::hid_shmem as h;
        for (styles, id, footer) in [
            (h::STYLE_FULL_KEY | h::STYLE_HANDHELD, 0x20u32, 4u8),
            (h::STYLE_FULL_KEY | h::STYLE_HANDHELD, 0, 0),
            (h::STYLE_FULL_KEY, 0, 12),
            (h::STYLE_FULL_KEY, 0x20, 0),
            (h::STYLE_JOY_LEFT, 0, 8),
        ] {
            let mut cpu = request(false, 315, &id.to_le_bytes());
            cpu.npad_style_set = styles;
            cpu.register_service_handle(9, "hid:sys");
            cpu.hid_request(TLS, 9, Some(315)).unwrap();
            assert_eq!(cpu.mem.read_u32(TLS + 0x18).unwrap(), 0);
            assert_eq!(
                cpu.mem.read_u32(TLS + 0x20).unwrap(),
                u32::from(footer) << 24,
                "styles {styles:#x}, id {id:#x}"
            );
        }
    }

    #[test]
    fn the_grip_colours_are_the_host_pro_controllers() {
        use crate::cpu::hid_shmem as h;
        use crate::cpu::{HostController, HostPad, PadColors};
        const LEFT: u32 = 0xff11_2233;
        const RIGHT: u32 = 0xff44_5566;
        for (styles, pad, id, grips) in [
            (h::STYLE_FULL_KEY, HostPad::Full, 0u32, (LEFT, RIGHT)),
            (h::STYLE_FULL_KEY, HostPad::Full, 0x20, (0, 0)),
            (h::STYLE_JOY_DUAL, HostPad::Full, 0, (0, 0)),
            (h::STYLE_FULL_KEY, HostPad::JoyLeft, 0, (0, 0)),
        ] {
            let mut cpu = request(false, 309, &id.to_le_bytes());
            cpu.npad_style_set = styles;
            cpu.set_host_controller(Some(HostController {
                pad,
                colors: Some(PadColors {
                    body: 0,
                    buttons: 0,
                    grips: (LEFT, RIGHT),
                }),
                battery: 4,
                charging: false,
                powered: false,
            }));
            cpu.register_service_handle(9, "hid:sys");
            cpu.hid_request(TLS, 9, Some(309)).unwrap();
            let case = format!("styles {styles:#x}, {pad:?}, id {id:#x}");
            assert_eq!(cpu.mem.read_u32(TLS + 0x18).unwrap(), 0, "{case}");
            let reply = (
                cpu.mem.read_u32(TLS + 0x20).unwrap(),
                cpu.mem.read_u32(TLS + 0x24).unwrap(),
            );
            assert_eq!(reply, grips, "{case}");
        }
    }

    #[test]
    fn the_npad_condition_is_published_so_the_hold_type_can_be_read_at_all() {
        // `GetNpadJoyHoldType` reads `NpadCondition` from shared memory and aborts unless it is valid.
        use crate::cpu::hid_shmem as h;
        const SHMEM: u64 = 0x3000_0000;
        const HORIZONTAL: u64 = 1;

        let mut cpu = request(false, 120, &[]);
        map_hid(&mut cpu, SHMEM);
        cpu.register_service_handle(9, "hid");
        cpu.set_gamepad_state(0, 0, 0, 0, 0);

        let at = h::NPAD_CONDITION;
        assert_eq!(
            cpu.mem
                .read_u32(SHMEM + u64::from(at + h::NPAD_CONDITION_VALID))
                .unwrap(),
            1,
            "is_valid"
        );
        assert_eq!(
            cpu.mem
                .read_u32(SHMEM + u64::from(at + h::NPAD_CONDITION_INITIALIZED))
                .unwrap(),
            1,
            "is_initialized"
        );

        // The hold type is at +8 of the request, and shared memory must follow it.
        marshal(&mut cpu, false, 120, &[]);
        let data = cpu.ipc_request_data(TLS);
        cpu.mem.write_u64(data + 8, HORIZONTAL).unwrap();
        cpu.hid_request(TLS, 9, Some(120)).unwrap();
        assert_eq!(
            cpu.mem
                .read_u32(SHMEM + u64::from(at + h::NPAD_CONDITION_HOLD_TYPE))
                .unwrap() as u64,
            HORIZONTAL
        );

        marshal(&mut cpu, false, 121, &[]);
        cpu.hid_request(TLS, 9, Some(121)).unwrap();
        assert_eq!(
            cpu.mem.read_u64(TLS + 0x20).unwrap(),
            HORIZONTAL,
            "command 121 agrees"
        );
    }

    #[test]
    fn a_title_that_names_no_styles_still_gets_the_pair_that_always_worked() {
        // A style set of zero (libnx defaults) means a Pro Controller in slot 0 and a handheld in slot 8.
        use crate::cpu::hid_shmem as h;
        assert_eq!(
            crate::cpu::npad_presentation_for(0).style,
            h::STYLE_FULL_KEY
        );
        // Only unsupported styles still resolves to something.
        assert_eq!(
            crate::cpu::npad_presentation_for(1 << 10).style,
            h::STYLE_FULL_KEY
        );
        // Best first: a title taking both gets the Pro Controller.
        assert_eq!(
            crate::cpu::npad_presentation_for(h::STYLE_FULL_KEY | h::STYLE_JOY_DUAL).style,
            h::STYLE_FULL_KEY
        );
        assert_eq!(
            crate::cpu::npad_presentation_for(h::STYLE_JOY_RIGHT).style,
            h::STYLE_JOY_RIGHT
        );
    }

    /// Run one `hid` command with a single `u32 npad_id` and return its reply bytes.
    fn hid_npad_query(command_id: u32, npad_id: u32, len: u32) -> Vec<u8> {
        let mut cpu = request(false, command_id, &npad_id.to_le_bytes());
        cpu.register_service_handle(9, "hid");
        cpu.hid_request(TLS, 9, Some(command_id)).unwrap();
        assert_eq!(
            cpu.mem.read_u32(TLS + 0x18).unwrap(),
            0,
            "Result for command {command_id}, npad {npad_id}"
        );
        (0..len)
            .map(|i| cpu.mem.read_u8(TLS + 0x20 + u64::from(i)).unwrap())
            .collect()
    }

    #[test]
    fn the_handheld_pad_is_on_its_rails_and_player_1_on_bluetooth() {
        // The two published pads are attached differently.
        const HANDHELD: u32 = 0x20;
        const PLAYER_1: u32 = 0;
        const BLUETOOTH: u8 = 1;
        const RAIL: u8 = 2;

        assert_eq!(hid_npad_query(405, HANDHELD, 1), [RAIL]);
        assert_eq!(hid_npad_query(406, HANDHELD, 2), [RAIL, RAIL]);
        assert_eq!(hid_npad_query(405, PLAYER_1, 1), [BLUETOOTH]);
        assert_eq!(hid_npad_query(406, PLAYER_1, 2), [BLUETOOTH, BLUETOOTH]);
    }

    #[test]
    fn every_pad_has_a_battery_and_only_the_handheld_one_has_two() {
        // Both pads have a battery; only the handheld pad's is split.
        const HANDHELD: u32 = 0x20;
        const PLAYER_1: u32 = 0;

        assert_eq!(hid_npad_query(403, HANDHELD, 1), [1]);
        assert_eq!(hid_npad_query(404, HANDHELD, 2), [1, 1]);
        assert_eq!(hid_npad_query(403, PLAYER_1, 1), [1]);
        assert_eq!(hid_npad_query(404, PLAYER_1, 2), [0, 0]);
    }
}
