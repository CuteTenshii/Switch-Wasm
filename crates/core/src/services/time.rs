//! `time`: the console's clocks and calendar arithmetic, derived from the
//! host-set Unix time (`Cpu::set_unix_time`) and `cycles`.

use super::settings::LOCATION_NAME_SIZE;
use crate::cpu::Cpu;
use crate::trace::Level;
use crate::uuid::{self, Uuid};
use crate::Result;

/// `time`'s shared memory: a steady time point, the local and network clock contexts,
/// the automatic-correction flag and the continuous adjustment, each double-buffered
/// behind a counter whose low bit picks the current copy.
pub(crate) const SHARED_MEMORY_SIZE: usize = 0x1000;
const STEADY_TIME_POINT_AT: u32 = 0x00;
const LOCAL_CONTEXT_AT: u32 = 0x38;
const NETWORK_CONTEXT_AT: u32 = 0x80;
const AUTOMATIC_CORRECTION_AT: u32 = 0xC8;
const CONTINUOUS_ADJUSTMENT_AT: u32 = 0xD0;

/// The start of a `TimeZoneRule` this service wrote, followed by the zone's `LocationName`.
/// The rest of the 0x4000-byte rule is never read.
const RULE_MAGIC: [u8; 4] = *b"SWTZ";
const RULE_SIZE: usize = RULE_MAGIC.len() + LOCATION_NAME_SIZE;

/// Seconds east of UTC in a zone (by IANA name) at a POSIX time, or `None` for a zone the
/// host does not know.
pub type ZoneOffsets = Box<dyn FnMut(&str, i64) -> Option<i32>>;

/// The host's [`ZoneOffsets`], once it gives one.
#[derive(Default)]
pub(crate) struct HostZones(pub(crate) Option<ZoneOffsets>);

impl std::fmt::Debug for HostZones {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str(if self.0.is_some() {
            "HostZones"
        } else {
            "HostZones(none)"
        })
    }
}

/// The steady clock's source id; a context naming another one is from a past boot.
const CLOCK_SOURCE: Uuid = uuid::parse("2c14f919-ede2-4ab3-94d3-dec441af3396");
const _: () = assert!(uuid::is_valid(&CLOCK_SOURCE));

/// `SteadyClockTimePoint`: a steady-clock value and the clock's source id.
fn steady_time_point(value: i64) -> [u8; 0x18] {
    let mut raw = [0u8; 0x18];
    raw[..8].copy_from_slice(&value.to_le_bytes());
    raw[8..].copy_from_slice(&CLOCK_SOURCE);
    raw
}

/// A zone name for an offset that fits `CalendarAdditionalInfo`: `UTC`, `UTC+2`, `UTC-0930`.
fn zone_name(utc_offset: i32) -> String {
    let sign = if utc_offset < 0 { '-' } else { '+' };
    let (hours, minutes) = (utc_offset.abs() / 3600, utc_offset.abs() / 60 % 60);
    match (hours, minutes) {
        (0, 0) => "UTC".to_owned(),
        (_, 0) => format!("UTC{sign}{hours}"),
        _ => format!("UTC{sign}{hours:02}{minutes:02}"),
    }
}

/// Days since 1970-01-01 to (year, month, day), after Howard Hinnant's
/// `civil_from_days`.
pub(crate) fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719468;
    let era = z.div_euclid(146097);
    let doe = z.rem_euclid(146097); // [0, 146096]
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365; // [0, 399]
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let d = doy - (153 * mp + 2) / 5 + 1; // [1, 31]
    let m = if mp < 10 { mp + 3 } else { mp - 9 }; // [1, 12]
    let year = if m <= 2 { y + 1 } else { y };
    (year, m as u32, d as u32)
}

/// Inverse of [`civil_from_days`].
pub(crate) fn days_from_civil(y: i64, m: u32, d: u32) -> i64 {
    let (m, d) = (m as i64, d as i64);
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y.rem_euclid(400); // [0, 399]
    let mp = if m > 2 { m - 3 } else { m + 9 }; // [0, 11]
    let doy = (153 * mp + 2) / 5 + d - 1; // [0, 365]
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy; // [0, 146096]
    era * 146097 + doe - 719468
}

impl Cpu {
    /// `ITimeServiceManager` (`time:s`/`time:u`/`time:a`/`time:r`).
    ///
    /// Its command ids overlap `ConvertToDomain`/`QueryPointerBufferSize`, so
    /// Control requests must be checked first.
    pub(crate) fn time_request(
        &mut self,
        tls: u64,
        cmd_id: Option<u32>,
        handle: u64,
    ) -> Result<()> {
        const CONVERT_TO_DOMAIN: u32 = 0;
        if self.ipc_is_control_request(tls) {
            return match cmd_id {
                Some(CONVERT_TO_DOMAIN) => {
                    let obj = self.alloc_domain_object();
                    self.record_domain_object(handle, obj, "time");
                    self.write_ipc_response(tls, 0, &[], &obj.to_le_bytes(), &[])
                }
                _ => self.write_ipc_response(tls, 0, &[], &[], &[]),
            };
        }
        const GET_STANDARD_USER_SYSTEM_CLOCK: u32 = 0;
        const GET_STANDARD_NETWORK_SYSTEM_CLOCK: u32 = 1;
        const GET_STANDARD_STEADY_CLOCK: u32 = 2;
        const GET_TIME_ZONE_SERVICE: u32 = 3;
        const GET_STANDARD_LOCAL_SYSTEM_CLOCK: u32 = 4;
        const GET_SHARED_MEMORY_NATIVE_HANDLE: u32 = 20;
        const GET_STANDARD_STEADY_CLOCK_RTC_VALUE: u32 = 51;
        const IS_STANDARD_USER_SYSTEM_CLOCK_AUTOMATIC_CORRECTION_ENABLED: u32 = 100;
        match cmd_id {
            // All three system clocks are the same clock.
            Some(GET_STANDARD_USER_SYSTEM_CLOCK)
            | Some(GET_STANDARD_NETWORK_SYSTEM_CLOCK)
            | Some(GET_STANDARD_LOCAL_SYSTEM_CLOCK) => {
                self.reply_with_interface(tls, handle, "time:system-clock")?;
                Ok(())
            }
            Some(GET_STANDARD_STEADY_CLOCK) => {
                self.reply_with_interface(tls, handle, "time:steady-clock")?;
                Ok(())
            }
            Some(GET_TIME_ZONE_SERVICE) => {
                self.reply_with_interface(tls, handle, "time:timezone")?;
                Ok(())
            }
            Some(GET_SHARED_MEMORY_NATIVE_HANDLE) => {
                let shmem = self.alloc_handle();
                self.process_mut().time_shmem_handle = Some(shmem);
                self.write_ipc_reply(tls, 0, &[shmem], &[], &[], &[])
            }
            Some(GET_STANDARD_STEADY_CLOCK_RTC_VALUE) => self.write_ipc_response(
                tls,
                0,
                &[],
                &(self.steady_clock_seconds() as u64).to_le_bytes(),
                &[],
            ),
            // Always "corrected": the host pushes wall-clock time.
            Some(IS_STANDARD_USER_SYSTEM_CLOCK_AUTOMATIC_CORRECTION_ENABLED) => {
                self.write_ipc_response(tls, 0, &[], &[1u8], &[])
            }
            _ => self.write_ipc_response(tls, 0, &[], &[], &[]),
        }
    }

    /// `ISystemClock`: POSIX seconds from [`Cpu::set_unix_time`]; setters are
    /// accepted but have no effect.
    pub(crate) fn time_system_clock_request(
        &mut self,
        tls: u64,
        cmd_id: Option<u32>,
    ) -> Result<()> {
        const GET_CURRENT_TIME: u32 = 0;
        const SET_CURRENT_TIME: u32 = 1;
        const GET_SYSTEM_CLOCK_CONTEXT: u32 = 2;
        const SET_SYSTEM_CLOCK_CONTEXT: u32 = 3;
        match cmd_id {
            Some(GET_CURRENT_TIME) => {
                let posix = self.unix_time();
                self.write_ipc_response(tls, 0, &[], &posix.to_le_bytes(), &[])
            }
            Some(SET_CURRENT_TIME) => self.write_ipc_response(tls, 0, &[], &[], &[]),
            Some(GET_SYSTEM_CLOCK_CONTEXT) => {
                let context = self.system_clock_context();
                self.write_ipc_response(tls, 0, &[], &context, &[])
            }
            Some(SET_SYSTEM_CLOCK_CONTEXT) => self.write_ipc_response(tls, 0, &[], &[], &[]),
            _ => self.write_ipc_response(tls, 0, &[], &[], &[]),
        }
    }

    pub(crate) fn time_steady_clock_request(
        &mut self,
        tls: u64,
        cmd_id: Option<u32>,
    ) -> Result<()> {
        const GET_CURRENT_TIME_POINT: u32 = 0;
        const GET_RTC_VALUE: u32 = 100;
        const IS_RTC_RESET_DETECTED: u32 = 101;
        const GET_SETUP_RESULT_VALUE: u32 = 102;
        match cmd_id {
            Some(GET_CURRENT_TIME_POINT) => {
                let point = steady_time_point(self.steady_clock_seconds());
                self.write_ipc_response(tls, 0, &[], &point, &[])
            }
            Some(GET_RTC_VALUE) => self.write_ipc_response(
                tls,
                0,
                &[],
                &(self.steady_clock_seconds() as u64).to_le_bytes(),
                &[],
            ),
            Some(IS_RTC_RESET_DETECTED) => self.write_ipc_response(tls, 0, &[], &[0u8], &[]),
            Some(GET_SETUP_RESULT_VALUE) => {
                self.write_ipc_response(tls, 0, &[], &0u32.to_le_bytes(), &[])
            }
            _ => self.write_ipc_response(tls, 0, &[], &[], &[]),
        }
    }

    /// Seconds since boot by the guest's own clock, the 19.2 MHz tick.
    fn steady_clock_seconds(&self) -> i64 {
        (self.system_tick() / 19_200_000) as i64
    }

    /// `SystemClockContext`: the offset that turns the steady clock into the host's time.
    fn system_clock_context(&self) -> [u8; 0x20] {
        let steady = self.steady_clock_seconds();
        let mut raw = [0u8; 0x20];
        raw[..8].copy_from_slice(&(self.unix_time - steady).to_le_bytes());
        raw[8..].copy_from_slice(&steady_time_point(steady));
        raw
    }

    /// Bring `time`'s shared memory up to the host's time, as each slice starts.
    pub(crate) fn publish_time(&mut self) {
        let block = &self.time_shmem;
        // Copy `value` into the slot after the current one, then make it current.
        let write = |at: u32, align: u32, value: &[u8]| {
            let counter = block.read_u32(at).unwrap_or(0).wrapping_add(1);
            let slot = at + align + (counter % 2) * value.len() as u32;
            let _ = block.write(slot, value);
            let _ = block.write_u32(at, counter);
        };
        // Boot is the steady clock's zero, in nanoseconds.
        write(STEADY_TIME_POINT_AT, 8, &steady_time_point(0));
        let context = self.system_clock_context();
        write(LOCAL_CONTEXT_AT, 8, &context);
        write(NETWORK_CONTEXT_AT, 8, &context);
        write(AUTOMATIC_CORRECTION_AT, 4, &[1]);
        // `ContinuousAdjustmentTimePoint`: no drift to correct, so only the source id.
        let mut adjustment = [0u8; 0x38];
        adjustment[0x28..].copy_from_slice(&CLOCK_SOURCE);
        write(CONTINUOUS_ADJUSTMENT_AT, 8, &adjustment);
    }

    /// `ntc` and its `IEnsureNetworkClockAvailabilityService`. The network clock is the host's
    /// and already in sync, so a task to ensure it finishes as soon as it starts.
    pub(crate) fn ntc_request(&mut self, tls: u64, handle: u64, cmd_id: Option<u32>) -> Result<()> {
        if self.ipc_answer_control(tls, handle, "ntc", cmd_id)? {
            return Ok(());
        }
        let iface = self.ipc_interface(tls, handle, "ntc");
        if iface == "ntc:ensure" {
            let task = self.ipc_object_key(tls, handle);
            return match cmd_id {
                // StartTask, and Cancel of a task that is already done.
                Some(0) | Some(3) => {
                    let finished = self.kept_event("ntc:finished", task);
                    self.signal_event(finished);
                    self.write_ipc_response(tls, 0, &[], &[], &[])
                }
                // GetFinishNotificationEvent.
                Some(1) => {
                    let finished = self.kept_event("ntc:finished", task);
                    self.write_ipc_reply(tls, 0, &[finished], &[], &[], &[])
                }
                // GetResult.
                Some(2) => self.write_ipc_response(tls, 0, &[], &[], &[]),
                // IsProcessing.
                Some(4) => self.write_ipc_response(tls, 0, &[], &[0u8], &[]),
                // GetServerTime -> POSIX seconds.
                Some(5) => {
                    let posix = self.unix_time();
                    self.write_ipc_response(tls, 0, &[], &posix.to_le_bytes(), &[])
                }
                _ => self.unimplemented_command(tls, &iface, cmd_id),
            };
        }
        match cmd_id {
            // OpenEnsureNetworkClockAvailabilityService.
            Some(0) => {
                self.reply_with_interface(tls, handle, "ntc:ensure")?;
                Ok(())
            }
            // SuspendAutonomicTimeCorrection / ResumeAutonomicTimeCorrection.
            Some(100) | Some(101) => self.write_ipc_response(tls, 0, &[], &[], &[]),
            _ => self.unimplemented_command(tls, &iface, cmd_id),
        }
    }

    /// `ITimeZoneService`: the host works out each zone's offset at the time converted, and
    /// lists the zones; a rule carries only its zone's name.
    pub(crate) fn time_timezone_request(&mut self, tls: u64, cmd_id: Option<u32>) -> Result<()> {
        const GET_DEVICE_LOCATION_NAME: u32 = 0;
        const SET_DEVICE_LOCATION_NAME: u32 = 1;
        const SET_DEVICE_LOCATION_NAME_WITH_TIME_ZONE_RULE: u32 = 7;
        const GET_TOTAL_LOCATION_NAME_COUNT: u32 = 2;
        const LOAD_LOCATION_NAME_LIST: u32 = 3;
        const LOAD_TIME_ZONE_RULE: u32 = 4;
        const TO_CALENDAR_TIME: u32 = 100;
        const TO_CALENDAR_TIME_WITH_MY_RULE: u32 = 101;
        const TO_POSIX_TIME: u32 = 201;
        const TO_POSIX_TIME_WITH_MY_RULE: u32 = 202;
        match cmd_id {
            Some(GET_DEVICE_LOCATION_NAME) => {
                let raw = self.system_settings().device_time_zone_location_name;
                self.write_ipc_response(tls, 0, &[], &raw, &[])
            }
            // Set(LocationName), or with the zone's TZif too, which conversions have no use for.
            Some(SET_DEVICE_LOCATION_NAME) | Some(SET_DEVICE_LOCATION_NAME_WITH_TIME_ZONE_RULE) => {
                let raw = self.read_bytes(self.ipc_request_data(tls), LOCATION_NAME_SIZE as u32);
                let mut name = [0u8; LOCATION_NAME_SIZE];
                // The last byte stays the NUL, however long the name sent.
                name[..LOCATION_NAME_SIZE - 1].copy_from_slice(&raw[..LOCATION_NAME_SIZE - 1]);
                self.store_system_settings(|settings| {
                    settings.device_time_zone_location_name = name;
                });
                self.write_ipc_response(tls, 0, &[], &[], &[])
            }
            Some(GET_TOTAL_LOCATION_NAME_COUNT) => {
                let count = self.time_zone_names.len() as u32;
                self.write_ipc_response(tls, 0, &[], &count.to_le_bytes(), &[])
            }
            // LoadLocationNameList(u32 index) -> (u32 count, buffer<LocationName>).
            Some(LOAD_LOCATION_NAME_LIST) => {
                let first = self.ipc_arg_u32(tls, 0) as usize;
                let (addr, size) = self.ipc_buffers(tls).1.first().copied().unwrap_or((0, 0));
                let names = self.time_zone_names.get(first..).unwrap_or_default();
                let room = size as usize / LOCATION_NAME_SIZE;
                let count = names.len().min(room);
                if count > 0 {
                    self.mem.write_bytes(addr, &names[..count].concat())?;
                }
                self.write_ipc_response(tls, 0, &[], &(count as u32).to_le_bytes(), &[])
            }
            // LoadTimeZoneRule(LocationName) -> buffer<TimeZoneRule>: the rule only names its zone.
            Some(LOAD_TIME_ZONE_RULE) => {
                let name = self.read_bytes(self.ipc_request_data(tls), LOCATION_NAME_SIZE as u32);
                if let Some((addr, size)) = self.ipc_output_buffer(tls, 0) {
                    if size as usize >= RULE_SIZE {
                        self.mem.write_bytes(addr, &RULE_MAGIC)?;
                        self.mem
                            .write_bytes(addr + RULE_MAGIC.len() as u64, &name)?;
                    }
                }
                self.write_ipc_response(tls, 0, &[], &[], &[])
            }
            Some(TO_CALENDAR_TIME) | Some(TO_CALENDAR_TIME_WITH_MY_RULE) => {
                let posix = self.mem.read_u64(self.ipc_request_data(tls)).unwrap_or(0) as i64;
                let zone = self.conversion_zone(tls, cmd_id == Some(TO_CALENDAR_TIME));
                let offset = self.zone_offset(&zone, posix);
                let calendar = Self::to_calendar_time(posix, offset);
                self.write_ipc_response(tls, 0, &[], &calendar, &[])
            }
            // Always exactly one match: a time skipped or repeated by a DST change is not told apart.
            Some(TO_POSIX_TIME) | Some(TO_POSIX_TIME_WITH_MY_RULE) => {
                let data = self.ipc_request_data(tls);
                let local = Self::from_calendar_time(
                    self.mem.read_u16(data).unwrap_or(1970),
                    self.mem.read_u8(data.wrapping_add(2)).unwrap_or(1),
                    self.mem.read_u8(data.wrapping_add(3)).unwrap_or(1),
                    self.mem.read_u8(data.wrapping_add(4)).unwrap_or(0),
                    self.mem.read_u8(data.wrapping_add(5)).unwrap_or(0),
                    self.mem.read_u8(data.wrapping_add(6)).unwrap_or(0),
                );
                let zone = self.conversion_zone(tls, cmd_id == Some(TO_POSIX_TIME));
                // The offset at the local time read as UTC is off by at most a DST change, so
                // asking again at the time it gives settles it.
                let guess = local - i64::from(self.zone_offset(&zone, local));
                let posix = local - i64::from(self.zone_offset(&zone, guess));
                if let Some((addr, size)) = self.ipc_output_buffer(tls, 0) {
                    if size >= 8 {
                        self.mem.write_u64(addr, posix as u64)?;
                    }
                }
                self.write_ipc_response(tls, 0, &[], &1u32.to_le_bytes(), &[])
            }
            _ => self.write_ipc_response(tls, 0, &[], &[], &[]),
        }
    }

    /// The zone a conversion uses: the one a rule from `LoadTimeZoneRule` names when the
    /// request carries a rule, else the device's.
    fn conversion_zone(&mut self, tls: u64, with_rule: bool) -> String {
        if with_rule {
            if let Some((addr, size)) = self.ipc_input_buffer(tls, 0) {
                if size as usize >= RULE_SIZE {
                    let rule = self.read_bytes(addr, RULE_SIZE as u32);
                    if let Some(name) = rule.strip_prefix(&RULE_MAGIC) {
                        let end = name.iter().position(|&b| b == 0).unwrap_or(name.len());
                        return String::from_utf8_lossy(&name[..end]).into_owned();
                    }
                }
            }
        }
        self.time_zone()
    }

    /// Seconds east of UTC in `zone` at `posix`, from the host; the device's current offset
    /// when the host cannot tell.
    fn zone_offset(&mut self, zone: &str, posix: i64) -> i32 {
        let Some(offsets) = self.zone_offsets.0.as_mut() else {
            return self.utc_offset;
        };
        if let Some(offset) = offsets(zone, posix) {
            return offset;
        }
        if self.unknown_zone.as_deref() != Some(zone) {
            self.unknown_zone = Some(zone.to_owned());
            self.log(
                Level::Warn,
                &format!("Time zone {zone}: the host does not know it, so it converts with the device's offset"),
            );
        }
        self.utc_offset
    }

    /// `CalendarTime` (8 bytes) then `CalendarAdditionalInfo` (0x18 bytes) for
    /// a POSIX time, `utc_offset` seconds east of UTC.
    pub(crate) fn to_calendar_time(posix: i64, utc_offset: i32) -> [u8; 0x20] {
        let local = posix + i64::from(utc_offset);
        let days = local.div_euclid(86400);
        let secs_of_day = local.rem_euclid(86400);
        let (year, month, day) = civil_from_days(days);
        let day_of_week = (days + 4).rem_euclid(7); // 1970-01-01 was a Thursday
        let day_of_year = days - days_from_civil(year, 1, 1);

        let mut raw = [0u8; 0x20];
        raw[0..2].copy_from_slice(&(year.clamp(0, u16::MAX as i64) as u16).to_le_bytes());
        raw[2] = month as u8;
        raw[3] = day as u8;
        raw[4] = (secs_of_day / 3600) as u8;
        raw[5] = ((secs_of_day / 60) % 60) as u8;
        raw[6] = (secs_of_day % 60) as u8;
        raw[8..12].copy_from_slice(&(day_of_week as u32).to_le_bytes());
        raw[12..16].copy_from_slice(&(day_of_year as u32).to_le_bytes());
        // libnx builds its `TZ` from this name, and an empty one reads as UTC.
        let name = zone_name(utc_offset);
        raw[16..16 + name.len()].copy_from_slice(name.as_bytes());
        raw[28..32].copy_from_slice(&utc_offset.to_le_bytes());
        raw
    }

    /// The POSIX time of a calendar time in UTC.
    pub(crate) fn from_calendar_time(
        year: u16,
        month: u8,
        day: u8,
        hour: u8,
        minute: u8,
        second: u8,
    ) -> i64 {
        let days = days_from_civil(year as i64, month.max(1) as u32, day.max(1) as u32);
        days * 86400 + hour as i64 * 3600 + minute as i64 * 60 + second as i64
    }
}

#[cfg(test)]
mod tests {
    use crate::cpu::Cpu;
    use crate::kernel::ipc::testing::*;

    /// What a client reads: the current copy of a double-buffered value.
    fn read_current(cpu: &Cpu, at: u64, len: u32) -> Vec<u8> {
        let counter = cpu.mem.read_u32(at).unwrap();
        cpu.read_bytes(at + 8 + u64::from((counter % 2) * len), len)
    }

    #[test]
    fn the_shared_memory_clock_reads_the_host_time_as_it_moves() {
        const SHMEM: u64 = 0x3000_0000;
        let mut cpu = request(false, 20, &[]);
        cpu.register_service_handle(9, "time:u");
        cpu.time_request(TLS, Some(20), 9).unwrap();
        let handle = u64::from(cpu.mem.read_u32(TLS + 0x0c).unwrap());
        assert_eq!(cpu.process().time_shmem_handle, Some(handle));
        let block = cpu.time_shmem.clone();
        cpu.mem.map_shared(SHMEM, &block).unwrap();

        // Offset plus the steady clock is the time; the steady clock moves with the tick.
        let now = |cpu: &Cpu| {
            let context = read_current(cpu, SHMEM + u64::from(super::LOCAL_CONTEXT_AT), 0x20);
            let offset = i64::from_le_bytes(context[..8].try_into().unwrap());
            assert_eq!(
                &context[0x10..0x20],
                &super::CLOCK_SOURCE,
                "not this boot's clock"
            );
            offset + cpu.steady_clock_seconds()
        };
        cpu.set_unix_time(1_700_000_000);
        assert_eq!(now(&cpu), 1_700_000_000);
        cpu.cycles += 5 * 1_020_000_000;
        cpu.set_unix_time(1_700_000_007);
        assert_eq!(now(&cpu), 1_700_000_007);
        let steady = read_current(&cpu, SHMEM + u64::from(super::STEADY_TIME_POINT_AT), 0x18);
        assert_eq!(&steady[8..], &super::CLOCK_SOURCE);
    }

    #[test]
    fn civil_days_round_trip_the_epoch_and_a_leap_day() {
        use crate::services::time::{civil_from_days, days_from_civil};
        assert_eq!(days_from_civil(1970, 1, 1), 0);
        assert_eq!(civil_from_days(0), (1970, 1, 1));
        for &(y, m, d) in &[
            (1969, 12, 31), // just before the epoch
            (2024, 2, 29),  // a leap day
            (2001, 9, 9),   // the "1 billion seconds" date
            (1900, 1, 1),   // not a leap year despite ending in 00
            (2000, 2, 29),  // is a leap year (divisible by 400)
        ] {
            let days = days_from_civil(y, m, d);
            assert_eq!(
                civil_from_days(days),
                (y, m, d),
                "{y}-{m}-{d} (days={days})"
            );
        }
    }

    #[test]
    fn to_calendar_time_matches_the_epoch_and_a_known_date() {
        let epoch = Cpu::to_calendar_time(0, 0);
        assert_eq!(&epoch[0..2], &1970u16.to_le_bytes()[..]);
        assert_eq!(epoch[2], 1); // month
        assert_eq!(epoch[3], 1); // day
        assert_eq!(epoch[4], 0); // hour
        assert_eq!(epoch[5], 0); // minute
        assert_eq!(epoch[6], 0); // second
        assert_eq!(u32::from_le_bytes(epoch[8..12].try_into().unwrap()), 4); // Thursday
        assert_eq!(u32::from_le_bytes(epoch[12..16].try_into().unwrap()), 0);

        let east = Cpu::to_calendar_time(0, 2 * 3600);
        assert_eq!(east[4], 2, "the local hour is two hours east of UTC");
        assert_eq!(i32::from_le_bytes(east[28..32].try_into().unwrap()), 7200);
        assert_eq!(
            &east[16..21],
            b"UTC+2",
            "libnx reads an unnamed zone as UTC"
        );
        assert_eq!(super::zone_name(-(9 * 3600 + 30 * 60)), "UTC-0930");

        let billion = Cpu::to_calendar_time(1_000_000_000, 0);
        assert_eq!(&billion[0..2], &2001u16.to_le_bytes()[..]);
        assert_eq!(billion[2], 9);
        assert_eq!(billion[3], 9);
        assert_eq!(billion[4], 1);
        assert_eq!(billion[5], 46);
        assert_eq!(billion[6], 40);

        assert_eq!(
            Cpu::from_calendar_time(2001, 9, 9, 1, 46, 40),
            1_000_000_000
        );
    }

    #[test]
    fn system_clock_get_current_time_reports_the_host_supplied_value() {
        let mut cpu = request(false, 0, &[]);
        cpu.set_unix_time(1_700_000_000);
        cpu.time_system_clock_request(TLS, Some(0)).unwrap();
        assert_eq!(cpu.mem.read_u64(TLS + 0x20).unwrap() as i64, 1_700_000_000);
    }

    #[test]
    fn ensuring_the_network_clock_finishes_at_once_with_the_host_time() {
        let mut cpu = request(false, 0, &[0u32, 0].map(u32::to_le_bytes).concat());
        cpu.set_unix_time(1_700_000_000);
        cpu.register_service_handle(9, "ntc");
        cpu.ntc_request(TLS, 9, Some(0)).unwrap();
        assert_eq!(cpu.mem.read_u32(TLS + 0x18).unwrap(), 0, "open");
        let ensure = u64::from(cpu.mem.read_u32(TLS + 0x0c).unwrap());
        assert_eq!(cpu.service_name(ensure), Some("ntc:ensure"));

        write_request(&mut cpu, 1, &[]);
        cpu.ntc_request(TLS, ensure, Some(1)).unwrap();
        let finished = u64::from(cpu.mem.read_u32(TLS + 0x0c).unwrap());
        assert_eq!(
            cpu.event_signaled(finished),
            Some(false),
            "done before it started"
        );

        write_request(&mut cpu, 0, &[]);
        cpu.ntc_request(TLS, ensure, Some(0)).unwrap();
        assert_eq!(
            cpu.event_signaled(finished),
            Some(true),
            "the task finished"
        );

        write_request(&mut cpu, 2, &[]);
        cpu.ntc_request(TLS, ensure, Some(2)).unwrap();
        assert_eq!(
            cpu.mem.read_u32(TLS + 0x18).unwrap(),
            0,
            "the task's result"
        );

        write_request(&mut cpu, 5, &[]);
        cpu.ntc_request(TLS, ensure, Some(5)).unwrap();
        assert_eq!(cpu.mem.read_u64(TLS + 0x20).unwrap() as i64, 1_700_000_000);
    }

    /// A CMIF request carrying map-alias send then receive buffers.
    fn marshal_with_buffers(
        cpu: &mut Cpu,
        command_id: u32,
        payload: &[u8],
        send: &[(u64, u32)],
        recv: &[(u64, u32)],
    ) {
        for at in (0..0x200u64).step_by(4) {
            cpu.mem.write_u32(TLS + at, 0).unwrap();
        }
        let counts = (send.len() as u32) << 20 | (recv.len() as u32) << 24;
        cpu.mem.write_u32(TLS, 4 | counts).unwrap();
        cpu.mem.write_u32(TLS + 4, 16).unwrap();
        for (i, &(address, size)) in send.iter().chain(recv).enumerate() {
            for (word, value) in map_descriptor(address, size).into_iter().enumerate() {
                let at = TLS + 8 + 12 * i as u64 + 4 * word as u64;
                cpu.mem.write_u32(at, value).unwrap();
            }
        }
        let data = TLS + u64::from(cpu.ipc_reply_start(TLS));
        cpu.mem.write_u32(data, SFCI).unwrap();
        cpu.mem.write_u32(data + 8, command_id).unwrap();
        for (i, &byte) in payload.iter().enumerate() {
            cpu.mem.write_u8(data + 0x10 + i as u64, byte).unwrap();
        }
    }

    /// A host that knows Tokyo (UTC+9) and Paris (UTC+2, then UTC+1 from 2001-10-28 01:00
    /// UTC), and notes each time it is asked about.
    fn fake_host(cpu: &mut Cpu) -> std::rc::Rc<std::cell::RefCell<Vec<(String, i64)>>> {
        let autumn = Cpu::from_calendar_time(2001, 10, 28, 1, 0, 0);
        let asked = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
        let seen = asked.clone();
        cpu.set_zone_offsets(Box::new(move |zone, posix| {
            seen.borrow_mut().push((zone.to_owned(), posix));
            match zone {
                "Asia/Tokyo" => Some(9 * 3600),
                "Europe/Paris" if posix >= autumn => Some(3600),
                "Europe/Paris" => Some(2 * 3600),
                _ => None,
            }
        }));
        asked
    }

    fn in_paris(cpu: &mut Cpu) {
        let settings = cpu.console_settings();
        cpu.set_console_settings(&crate::cpu::ConsoleSettings {
            time_zone: "Europe/Paris".to_owned(),
            ..settings
        })
        .unwrap();
    }

    #[test]
    fn a_loaded_rule_converts_in_its_zone_and_my_rule_in_the_devices() {
        const LOAD_TIME_ZONE_RULE: u32 = 4;
        const TO_CALENDAR_TIME: u32 = 100;
        const TO_CALENDAR_TIME_WITH_MY_RULE: u32 = 101;
        const TO_POSIX_TIME: u32 = 201;
        const RULE: u64 = 0x4000;
        const OUT: u64 = 0x8000;
        // 2001-09-09 01:46:40 UTC.
        const BILLION: i64 = 1_000_000_000;

        let mut cpu = request(false, 0, &[]);
        let asked = fake_host(&mut cpu);
        in_paris(&mut cpu);
        cpu.mem.map_zero(RULE, 0x4000).unwrap();
        cpu.mem.map_zero(OUT, 0x1000).unwrap();

        let tokyo = crate::services::settings::location_name("Asia/Tokyo").unwrap();
        marshal_with_buffers(
            &mut cpu,
            LOAD_TIME_ZONE_RULE,
            &tokyo,
            &[],
            &[(RULE, 0x4000)],
        );
        cpu.time_timezone_request(TLS, Some(LOAD_TIME_ZONE_RULE))
            .unwrap();

        let posix = BILLION.to_le_bytes();
        marshal_with_buffers(&mut cpu, TO_CALENDAR_TIME, &posix, &[(RULE, 0x4000)], &[]);
        cpu.time_timezone_request(TLS, Some(TO_CALENDAR_TIME))
            .unwrap();
        assert_eq!(cpu.mem.read_u8(TLS + 0x24).unwrap(), 10, "Tokyo's hour");
        assert_eq!(cpu.mem.read_u32(TLS + 0x3c).unwrap() as i32, 9 * 3600);
        assert_eq!(
            asked.borrow().last(),
            Some(&("Asia/Tokyo".to_owned(), BILLION))
        );

        marshal_with_buffers(&mut cpu, TO_CALENDAR_TIME_WITH_MY_RULE, &posix, &[], &[]);
        cpu.time_timezone_request(TLS, Some(TO_CALENDAR_TIME_WITH_MY_RULE))
            .unwrap();
        assert_eq!(
            cpu.mem.read_u8(TLS + 0x24).unwrap(),
            3,
            "Paris's summer hour"
        );

        // 2001-09-09 10:46:40 in Tokyo.
        let calendar = [&2001u16.to_le_bytes()[..], &[9, 9, 10, 46, 40, 0]].concat();
        marshal_with_buffers(
            &mut cpu,
            TO_POSIX_TIME,
            &calendar,
            &[(RULE, 0x4000)],
            &[(OUT, 8)],
        );
        cpu.time_timezone_request(TLS, Some(TO_POSIX_TIME)).unwrap();
        assert_eq!(cpu.mem.read_u64(OUT).unwrap() as i64, BILLION);
    }

    #[test]
    fn a_zone_system_settings_sets_through_time_is_stored_in_the_settings_save() {
        for command in [1, 7] {
            let tokyo = crate::services::settings::location_name("Asia/Tokyo").unwrap();
            let mut cpu = request(false, command, &tokyo);
            cpu.time_timezone_request(TLS, Some(command)).unwrap();
            assert_eq!(cpu.time_zone(), "Asia/Tokyo", "command {command}");

            write_request(&mut cpu, 0, &[]);
            cpu.time_timezone_request(TLS, Some(0)).unwrap();
            assert_eq!(
                cpu.read_bytes(TLS + 0x20, 0x24),
                tokyo,
                "GetDeviceLocationName"
            );

            use crate::services::settings::{SYSTEM_SETTINGS_FILE, SYSTEM_SETTINGS_SAVE};
            let stored = cpu
                .save_data(SYSTEM_SETTINGS_SAVE)
                .and_then(|save| save.file(SYSTEM_SETTINGS_FILE))
                .expect("stored in the settings save")
                .to_vec();
            let mut next = request(false, 0, &[]);
            next.save_data_mut(SYSTEM_SETTINGS_SAVE)
                .write_file(SYSTEM_SETTINGS_FILE, stored);
            assert_eq!(next.time_zone(), "Asia/Tokyo", "the next session's");
        }
    }

    #[test]
    fn local_time_across_a_dst_change_reads_back_at_the_offset_it_had() {
        const TO_POSIX_TIME_WITH_MY_RULE: u32 = 202;
        const OUT: u64 = 0x8000;
        let mut cpu = request(false, 0, &[]);
        fake_host(&mut cpu);
        in_paris(&mut cpu);
        cpu.mem.map_zero(OUT, 0x1000).unwrap();

        // 2001-10-28 01:30 in Paris is still summer time, though read as UTC it is past the change.
        let calendar = [&2001u16.to_le_bytes()[..], &[10, 28, 1, 30, 0, 0]].concat();
        marshal_with_buffers(
            &mut cpu,
            TO_POSIX_TIME_WITH_MY_RULE,
            &calendar,
            &[],
            &[(OUT, 8)],
        );
        cpu.time_timezone_request(TLS, Some(TO_POSIX_TIME_WITH_MY_RULE))
            .unwrap();
        assert_eq!(
            cpu.mem.read_u64(OUT).unwrap() as i64,
            Cpu::from_calendar_time(2001, 10, 27, 23, 30, 0)
        );
    }

    #[test]
    fn a_zone_the_host_does_not_know_converts_with_the_devices_offset() {
        let mut cpu = request(false, 101, &1_000_000_000i64.to_le_bytes());
        fake_host(&mut cpu);
        cpu.set_utc_offset(-5 * 3600);
        // The device is in UTC, which this host does not know.
        cpu.time_timezone_request(TLS, Some(101)).unwrap();
        assert_eq!(
            cpu.mem.read_u8(TLS + 0x24).unwrap(),
            20,
            "the hour five hours west"
        );
    }

    #[test]
    fn the_zone_list_is_the_hosts_paged_by_index_and_cut_to_the_buffer() {
        const LOAD_LOCATION_NAME_LIST: u32 = 3;
        const NAMES: u64 = 0x3000;
        let mut cpu = request(false, 2, &[]);
        let names = [
            "Asia/Tokyo",
            "Europe/Paris",
            "UTC",
            "Way/Too/Long/To/Fit/In/A/LocationName",
        ]
        .map(str::to_owned);
        cpu.set_time_zone_names(&names);
        cpu.time_timezone_request(TLS, Some(2)).unwrap();
        assert_eq!(
            cpu.mem.read_u32(TLS + 0x20).unwrap(),
            3,
            "GetTotalLocationNameCount"
        );

        // From index 1, into room for one name and a half.
        cpu.mem.map_zero(NAMES, 0x100).unwrap();
        marshal_with_buffers(
            &mut cpu,
            LOAD_LOCATION_NAME_LIST,
            &1u32.to_le_bytes(),
            &[],
            &[(NAMES, 0x24 + 0x12)],
        );
        cpu.time_timezone_request(TLS, Some(LOAD_LOCATION_NAME_LIST))
            .unwrap();
        assert_eq!(cpu.mem.read_u32(TLS + 0x20).unwrap(), 1, "names written");
        assert_eq!(cpu.read_bytes(NAMES, 13), b"Europe/Paris\0");
        assert_eq!(cpu.mem.read_u8(NAMES + 0x24).unwrap(), 0, "no half name");
    }

    #[test]
    fn timezone_service_converts_posix_time_to_calendar_time_over_ipc() {
        let mut cpu = request(false, 101, &1_000_000_000i64.to_le_bytes());
        cpu.time_timezone_request(TLS, Some(101)).unwrap();
        assert_eq!(cpu.mem.read_u16(TLS + 0x20).unwrap(), 2001);
        assert_eq!(cpu.mem.read_u8(TLS + 0x22).unwrap(), 9); // month
        assert_eq!(cpu.mem.read_u8(TLS + 0x23).unwrap(), 9); // day
    }
}
