//! Horizon IPC: parsing CMIF/HIPC/TIPC requests from the TLS message buffer
//! and writing replies, plus `sm:` and a few trivial services.

use crate::cpu::{Cpu, ROOT_PID};
use crate::trace::Level;
use crate::Result;

/// How a guest request went unanswered, for [`Cpu::take_service_gaps`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum GapKind {
    /// Unknown command id, refused with an error.
    Refused,
    /// Unimplemented service, answered with a fabricated success.
    Missing,
    /// Answered, with nothing behind the answer.
    Stub,
    /// `nvdrv` ioctl with no handler.
    Ioctl,
}

impl GapKind {
    pub const fn name(self) -> &'static str {
        match self {
            GapKind::Refused => "refused",
            GapKind::Missing => "missing",
            GapKind::Stub => "stub",
            GapKind::Ioctl => "ioctl",
        }
    }
}

/// One unanswered request and its count since the last [`Cpu::take_service_gaps`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ServiceGap {
    pub kind: GapKind,
    /// Interface, service or device node.
    pub name: String,
    pub command: Option<u32>,
    pub calls: u64,
}

/// Maximum distinct gaps [`Cpu::count_gap`] tracks between readings.
const GAP_CAP: usize = 64;

/// The process id `svcGetProcessId` and `pm` report.
const PROCESS_ID: u64 = 1;
/// Program id used until a loader sets one (the Album applet's).
pub(crate) const DEFAULT_PROGRAM_ID: u64 = 0x0100_0000_0000_1000;

/// A request's buffers, as `(address, length)` pairs in descriptor order.
pub(crate) type Buffers = Vec<(u64, u32)>;
/// `pm` module 15, description 1.
const PM_PROCESS_NOT_FOUND: u32 = 15 | (1 << 9);

/// `sm` module 21, description 4.
const SM_ALREADY_REGISTERED: u32 = 21 | (4 << 9);
/// `sm` module 21, description 7.
const SM_NOT_REGISTERED: u32 = 21 | (7 << 9);
/// `sm` module 21, description 8: the name belongs to another process.
const SM_NOT_ALLOWED: u32 = 21 | (8 << 9);

/// The `DeviceId` `spl:` reports.
const SPL_DEVICE_ID: u64 = 0x0000_5357_4153_4D00;

/// What every session answers `QueryPointerBufferSize` with.
pub const POINTER_BUFFER_SIZE: u16 = 0x8000;

/// Pick between the static and map-alias descriptors of an AutoSelect buffer.
fn ipc_pick_buffer(map: Option<(u64, u32)>, pointer: Option<(u64, u32)>) -> Option<(u64, u32)> {
    match (map, pointer) {
        (Some((_, 0)), Some(pointer)) => Some(pointer),
        (map, pointer) => map.or(pointer),
    }
}

/// The counts packed into a hipc message header.
#[derive(Debug, Clone, Copy)]
pub(crate) struct HipcHeader {
    /// Send-static ("pointer") descriptors.
    pub send_statics: u32,
    /// Map-alias descriptors, after the statics.
    pub send_buffers: u32,
    pub recv_buffers: u32,
    pub exch_buffers: u32,
    /// Words of raw data.
    pub data_words: u32,
    /// Receive-static descriptor count, decoded from the 0/2/2+n field.
    pub recv_statics: u32,
}

/// The `sm` names this emulator answers, for `HasService`; sub-interfaces are not registered.
const SM_SERVICES: &[&str] = &[
    "acc:su",
    "acc:u0",
    "acc:u1",
    "aoc:u",
    "apm",
    "apm:am",
    "apm:p",
    "apm:sys",
    "appletAE",
    "appletOE",
    "audctl",
    "audout:a",
    "audout:d",
    "audout:u",
    "audren:u",
    "bcat:a",
    "bcat:m",
    "bcat:s",
    "bcat:u",
    "bsd:s",
    "bsd:u",
    "btm:core",
    "btm:sys",
    "caps:a",
    "clkrst",
    "clkrst:i",
    "csrng",
    "dmnt:cht",
    "erpt:c",
    "erpt:r",
    "es",
    "fatal:p",
    "fatal:u",
    "friend:a",
    "friend:m",
    "friend:s",
    "friend:u",
    "friend:v",
    "fsp-srv",
    "gpio",
    "hid",
    "hid:dbg",
    "hid:server",
    "hid:sys",
    "hwopus",
    "lbl",
    "ldn:m",
    "ldn:u",
    "ldr:ro",
    "lm",
    "lp2p:m",
    "mii:e",
    "mii:u",
    "miiimg",
    "mm:u",
    "news:a",
    "news:c",
    "news:m",
    "news:p",
    "news:v",
    "nfc:sys",
    "nfp:sys",
    "nfp:user",
    "ngc:u",
    "ngct:s",
    "ngct:u",
    "nifm:a",
    "nifm:s",
    "nifm:u",
    "nim:eca",
    "notif:a",
    "notif:s",
    "npns:s",
    "npns:u",
    "ns:am",
    "ns:am2",
    "ns:dev",
    "ns:ec",
    "ns:rid",
    "ns:ro",
    "ns:rt",
    "ns:su",
    "ns:vm",
    "ns:web",
    "nsd:a",
    "nsd:u",
    "ntc",
    "nvdrv",
    "nvdrv:a",
    "nvdrv:s",
    "nvdrv:t",
    "olsc:s",
    "ovln:rcv",
    "ovln:snd",
    "pctl",
    "pctl:a",
    "pctl:r",
    "pctl:s",
    "pcv",
    "pdm:info",
    "pdm:ntfy",
    "pdm:qry",
    "pl:s",
    "pl:u",
    "pm:bm",
    "pm:dmnt",
    "pm:info",
    "pm:shell",
    "prepo:a",
    "prepo:a2",
    "prepo:m",
    "prepo:s",
    "prepo:u",
    "psc:m",
    "psm",
    "set",
    "set:sys",
    "sfdnsres",
    "sm:",
    "spl:",
    "spl:es",
    "spl:fs",
    "spl:manu",
    "spl:mig",
    "spl:ssl",
    "ssl",
    "ssl:s",
    "time:a",
    "time:r",
    "time:s",
    "time:u",
    "ts",
    "usb:ds",
    "usb:hs",
    "vi:m",
    "vi:s",
    "vi:u",
];

impl Cpu {
    pub(crate) fn ipc_message_type(&self, tls: u64) -> u32 {
        self.mem.read_u32(tls).unwrap_or(0) & 0xFFFF
    }

    /// Whether the request is TIPC (command id in the type field as `16 + cmd`).
    pub(crate) fn ipc_is_tipc_request(&self, tls: u64) -> bool {
        self.ipc_message_type(tls) >= 16
    }

    pub(crate) fn ipc_header(&self, tls: u64) -> HipcHeader {
        let hdr1 = self.mem.read_u32(tls).unwrap_or(0);
        let hdr2 = self.mem.read_u32(tls.wrapping_add(4)).unwrap_or(0);
        HipcHeader {
            send_statics: (hdr1 >> 16) & 0xf,
            send_buffers: (hdr1 >> 20) & 0xf,
            recv_buffers: (hdr1 >> 24) & 0xf,
            exch_buffers: (hdr1 >> 28) & 0xf,
            data_words: hdr2 & 0x3ff,
            recv_statics: match (hdr2 >> 10) & 0xf {
                0 | 1 => 0,
                2 => 1,
                mode => mode - 2,
            },
        }
    }

    /// Offset of the descriptor area, past the header and optional special header.
    pub(crate) fn ipc_descriptor_start(&self, tls: u64) -> u32 {
        let hdr2 = self.mem.read_u32(tls.wrapping_add(4)).unwrap_or(0);
        let mut off = 8u32;
        if (hdr2 >> 31) & 1 != 0 {
            let special = self.mem.read_u32(tls.wrapping_add(8)).unwrap_or(0);
            off += 4;
            if special & 1 != 0 {
                off += 8; // pid
            }
            // `HipcSpecialHeader { send_pid:1, num_copy_handles:4, num_move_handles:4 }`
            off += 4 * (((special >> 1) & 0xf) + ((special >> 5) & 0xf));
        }
        off
    }

    /// The copy handles a request carries.
    pub(crate) fn ipc_request_copy_handles(&self, tls: u64) -> Vec<u64> {
        let word = |at: u32| {
            self.mem
                .read_u32(tls.wrapping_add(u64::from(at)))
                .unwrap_or(0)
        };
        if (word(4) >> 31) & 1 == 0 {
            return Vec::new();
        }
        let special = word(8);
        let first = 12 + if special & 1 != 0 { 8 } else { 0 };
        (0..(special >> 1) & 0xf)
            .map(|i| u64::from(word(first + 4 * i)))
            .collect()
    }

    /// The data area past the descriptors, where TIPC arguments begin.
    pub(crate) fn ipc_data_area(&self, tls: u64) -> u32 {
        let header = self.ipc_header(tls);
        self.ipc_descriptor_start(tls)
            + 8 * header.send_statics
            + 12 * (header.send_buffers + header.recv_buffers + header.exch_buffers)
    }

    /// Start of a CMIF reply: the data area aligned to 16 bytes.
    pub(crate) fn ipc_reply_start(&self, tls: u64) -> u32 {
        (self.ipc_data_area(tls) + 15) & !15
    }

    /// Offset of a CMIF request's `SFCI` header in the TLS buffer.
    pub(crate) fn ipc_cmif_header_offset(&self, tls: u64) -> Option<u32> {
        const SFCI: u32 = 0x4943_4653;
        // The data area, or 0x10 further in for a domain request.
        let start = self.ipc_reply_start(tls);
        for candidate in [start, start.wrapping_add(0x10)] {
            if self
                .mem
                .read_u32(tls.wrapping_add(u64::from(candidate)))
                .unwrap_or(0)
                == SFCI
            {
                return Some(candidate);
            }
        }
        // Otherwise scan the whole message buffer.
        (0..0x100u32).step_by(4).find(|&i| {
            self.mem
                .read_u32(tls.wrapping_add(u64::from(i)))
                .unwrap_or(0)
                == SFCI
        })
    }

    /// The request's command id, or `None` if it isn't a recognized request.
    pub(crate) fn ipc_command_id(&self, tls: u64) -> Option<u32> {
        if self.ipc_is_tipc_request(tls) {
            return Some(self.ipc_message_type(tls) - 16);
        }
        if let Some(offset) = self.ipc_cmif_header_offset(tls) {
            return self
                .mem
                .read_u32(tls.wrapping_add(u64::from(offset + 8)))
                .ok();
        }
        // Pre-CMIF sessions: {type=2, object_id, cmd_id, ...} with no SFCI magic.
        let start = self.ipc_reply_start(tls);
        if self
            .mem
            .read_u32(tls.wrapping_add(u64::from(start)))
            .unwrap_or(0)
            == 2
        {
            return self
                .mem
                .read_u32(tls.wrapping_add(u64::from(start + 8)))
                .ok();
        }
        None
    }

    /// Address of a request's payload, past the `CmifInHeader` and any domain header.
    pub(crate) fn ipc_request_data(&self, tls: u64) -> u64 {
        if self.ipc_is_tipc_request(tls) {
            return tls.wrapping_add(u64::from(self.ipc_data_area(tls)));
        }
        match self.ipc_cmif_header_offset(tls) {
            Some(offset) => tls.wrapping_add(u64::from(offset + 0x10)),
            None => tls.wrapping_add(u64::from(self.ipc_reply_start(tls) + 0x10)),
        }
    }

    /// The `u8` argument at `offset` bytes into a request's payload.
    pub(crate) fn ipc_arg_u8(&self, tls: u64, offset: u32) -> u8 {
        let data = self.ipc_request_data(tls);
        self.mem
            .read_u8(data.wrapping_add(u64::from(offset)))
            .unwrap_or(0)
    }

    /// The `u32` argument at `offset` bytes into a request's payload.
    pub(crate) fn ipc_arg_u32(&self, tls: u64, offset: u32) -> u32 {
        let data = self.ipc_request_data(tls);
        self.mem
            .read_u32(data.wrapping_add(u64::from(offset)))
            .unwrap_or(0)
    }

    /// The `u64` argument at `offset` bytes into a request's payload.
    pub(crate) fn ipc_arg_u64(&self, tls: u64, offset: u32) -> u64 {
        let data = self.ipc_request_data(tls);
        self.mem
            .read_u64(data.wrapping_add(u64::from(offset)))
            .unwrap_or(0)
    }

    /// The `f32` argument at `offset` bytes into a request's payload.
    pub(crate) fn ipc_arg_f32(&self, tls: u64, offset: u32) -> f32 {
        let data = self.ipc_request_data(tls);
        f32::from_bits(
            self.mem
                .read_u32(data.wrapping_add(u64::from(offset)))
                .unwrap_or(0),
        )
    }

    /// The `slot`-th map-alias descriptor (send, recv, then exchange). A size of 4 GiB or
    /// more, which no service could hold, reads as `u32::MAX`.
    fn ipc_map_descriptor(&self, tls: u64, slot: u32) -> (u64, u32) {
        let at = self.ipc_descriptor_start(tls) + 8 * self.ipc_header(tls).send_statics + 12 * slot;
        let word = |offset: u32| {
            self.mem
                .read_u32(tls.wrapping_add(u64::from(at + offset)))
                .unwrap_or(0)
        };
        let (size_low, address_low, packed) = (word(0), word(4), word(8));
        // `HipcBufferDescriptor`: mode:2, address bits 36..58, size bits 32..36,
        // address bits 32..36.
        let address = u64::from(address_low)
            | (u64::from((packed >> 28) & 0xF) << 32)
            | (u64::from((packed >> 2) & 0x3F_FFFF) << 36);
        let size = if (packed >> 24) & 0xF != 0 {
            u32::MAX
        } else {
            size_low
        };
        (address, size)
    }

    /// The `index`-th map-alias send buffer.
    pub(crate) fn ipc_send_buffer(&self, tls: u64, index: u32) -> Option<(u64, u32)> {
        (index < self.ipc_header(tls).send_buffers).then(|| self.ipc_map_descriptor(tls, index))
    }

    /// The `index`-th map-alias receive buffer.
    pub(crate) fn ipc_recv_buffer(&self, tls: u64, index: u32) -> Option<(u64, u32)> {
        let header = self.ipc_header(tls);
        (index < header.recv_buffers)
            .then(|| self.ipc_map_descriptor(tls, header.send_buffers + index))
    }

    /// The send-static ("pointer") buffers, as `(address, size)`.
    pub(crate) fn ipc_static_buffers(&self, tls: u64) -> Vec<(u64, u32)> {
        let start = self.ipc_descriptor_start(tls);
        (0..self.ipc_header(tls).send_statics)
            .map(|index| {
                let at = start + 8 * index;
                let packed = self
                    .mem
                    .read_u32(tls.wrapping_add(u64::from(at)))
                    .unwrap_or(0);
                let low = self
                    .mem
                    .read_u32(tls.wrapping_add(u64::from(at + 4)))
                    .unwrap_or(0);
                // `HipcStaticDescriptor`: index:6, address bits 36..42, bits 32..36, size:16.
                let address = u64::from(low)
                    | (u64::from((packed >> 12) & 0xF) << 32)
                    | (u64::from((packed >> 6) & 0x3F) << 36);
                (address, packed >> 16)
            })
            .collect()
    }

    /// The receive-static output buffers, which sit after the raw data.
    pub(crate) fn ipc_recv_static_buffers(&self, tls: u64) -> Vec<(u64, u32)> {
        let header = self.ipc_header(tls);
        let start = self.ipc_data_area(tls) + 4 * header.data_words;
        (0..header.recv_statics)
            .map(|index| {
                let at = start + 8 * index;
                let low = self
                    .mem
                    .read_u32(tls.wrapping_add(u64::from(at)))
                    .unwrap_or(0);
                let packed = self
                    .mem
                    .read_u32(tls.wrapping_add(u64::from(at + 4)))
                    .unwrap_or(0);
                // `HipcRecvListEntry`: address bits 32..48, then the size.
                let address = u64::from(low) | (u64::from(packed & 0xFFFF) << 32);
                (address, packed >> 16)
            })
            .collect()
    }

    /// The `index`-th input buffer, sent as either a pointer or a map-alias buffer.
    pub(crate) fn ipc_input_buffer(&self, tls: u64, index: u32) -> Option<(u64, u32)> {
        ipc_pick_buffer(
            self.ipc_send_buffer(tls, index),
            self.ipc_static_buffers(tls).get(index as usize).copied(),
        )
    }

    /// The `index`-th output buffer, either a map-alias or a receive-static buffer.
    pub(crate) fn ipc_output_buffer(&self, tls: u64, index: u32) -> Option<(u64, u32)> {
        ipc_pick_buffer(
            self.ipc_recv_buffer(tls, index),
            self.ipc_recv_static_buffers(tls)
                .get(index as usize)
                .copied(),
        )
    }

    /// Address of the `index`-th output buffer.
    pub(crate) fn ipc_output_buffer_addr(&self, tls: u64, index: u32) -> Option<u64> {
        self.ipc_output_buffer(tls, index)
            .map(|(address, _)| address)
    }

    /// Every input and output buffer a request carries.
    pub(crate) fn ipc_buffers(&self, tls: u64) -> (Buffers, Buffers) {
        let header = self.ipc_header(tls);
        let send = (0..header.send_buffers.max(header.send_statics))
            .filter_map(|index| self.ipc_input_buffer(tls, index))
            .collect();
        let recv = (0..header.recv_buffers.max(header.recv_statics))
            .filter_map(|index| self.ipc_output_buffer(tls, index))
            .collect();
        (send, recv)
    }

    /// The path in the first static buffer, normalized (`sdmc:/switch/` becomes `/switch`).
    pub(crate) fn ipc_request_path(&self, tls: u64) -> String {
        let raw = match self.ipc_static_buffers(tls).first() {
            Some(&(addr, size)) => self.read_string(addr, size.min(0x301)),
            None => return String::new(),
        };
        let without_device = match raw.split_once(":/") {
            Some((_, rest)) => rest,
            None => raw.trim_start_matches('/'),
        };
        let trimmed = without_device.trim_matches('/');
        if trimmed.is_empty() {
            "/".to_owned()
        } else {
            format!("/{}", trimmed)
        }
    }

    /// Read `len` bytes of guest memory, stopping at the first fault.
    pub(crate) fn read_bytes(&self, addr: u64, len: u32) -> Vec<u8> {
        let mut out = Vec::with_capacity(len as usize);
        for i in 0..len {
            match self.mem.read_u8(addr.wrapping_add(u64::from(i))) {
                Ok(byte) => out.push(byte),
                Err(_) => break,
            }
        }
        out
    }

    pub(crate) fn read_string(&self, addr: u64, len: u32) -> String {
        let bytes = self.read_bytes(addr, len);
        let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
        String::from_utf8_lossy(&bytes[..end]).into_owned()
    }

    /// Fill the `index`-th output buffer with zeros.
    pub(crate) fn zero_output_buffer(&mut self, tls: u64, index: u32) {
        let Some((addr, size)) = self.ipc_output_buffer(tls, index) else {
            return;
        };
        for offset in 0..size {
            let _ = self.mem.write_u8(addr.wrapping_add(u64::from(offset)), 0);
        }
    }

    /// Write `bytes` into the `index`-th output buffer, truncated; returns bytes written.
    pub(crate) fn write_output_buffer(&mut self, tls: u64, index: u32, bytes: &[u8]) -> u32 {
        let Some((addr, size)) = self.ipc_output_buffer(tls, index) else {
            return 0;
        };
        let written = bytes.len().min(size as usize);
        for (offset, &byte) in bytes.iter().take(written).enumerate() {
            let _ = self.mem.write_u8(addr.wrapping_add(offset as u64), byte);
        }
        written as u32
    }

    /// Write a HIPC response; `domain_objects` makes it a domain reply.
    pub(crate) fn write_ipc_response(
        &mut self,
        tls: u64,
        result: u32,
        move_handles: &[u64],
        raw_data: &[u8],
        domain_objects: &[u32],
    ) -> Result<()> {
        self.write_ipc_reply(tls, result, &[], move_handles, raw_data, domain_objects)
    }

    /// [`Cpu::write_ipc_response`] with copy handles as well as move handles.
    pub(crate) fn write_ipc_reply(
        &mut self,
        tls: u64,
        result: u32,
        copy_handles: &[u64],
        move_handles: &[u64],
        raw_data: &[u8],
        domain_objects: &[u32],
    ) -> Result<()> {
        self.last_ipc_result = Some(result);
        for &handle in copy_handles.iter().chain(move_handles) {
            self.grant_handle(handle);
        }
        if result != 0 && crate::trace::enabled(crate::trace::Trace::Ipc) {
            let module = result & 0x1FF;
            let description = (result >> 9) & 0x1FFF;
            crate::traceln!(
                "[ipc] error {result:#x} (module {module}, description {description}) from {:?} cmd={:?}",
                self.service_name(self.read_zr(0)),
                self.ipc_command_id(tls)
            );
        }
        if self.ipc_is_tipc_request(tls) {
            return self.write_tipc_reply(tls, result, copy_handles, move_handles, raw_data);
        }
        let is_domain = self.ipc_is_domain_request(tls);
        // Reply type is 0; libtransistor rejects anything but 0 or 4.
        self.mem.write_u32(tls, 0)?;
        let has_handles = !copy_handles.is_empty() || !move_handles.is_empty();
        // { send_pid:1, num_copy:4, num_move:4 }
        let handle_desc = ((copy_handles.len() as u32) << 1) | ((move_handles.len() as u32) << 5);
        let raw_data_words = (raw_data.len() as u32).div_ceil(4);
        let object_words = ((domain_objects.len() as u32) * 4).div_ceil(4);
        // SFCO header + raw data + padding, plus the domain header and objects.
        let mut raw_section_words = 4 + raw_data_words + 4;
        if is_domain {
            raw_section_words += 4 + object_words;
        }
        let mut header1 = raw_section_words;
        if has_handles {
            header1 |= 1 << 31;
        }
        self.mem.write_u32(tls.wrapping_add(4), header1)?;
        let mut off = 8u32;
        if has_handles {
            self.mem
                .write_u32(tls.wrapping_add(u64::from(off)), handle_desc)?;
            off += 4;
            // Copy handles come first, then move handles.
            for &h in copy_handles.iter().chain(move_handles) {
                self.mem
                    .write_u32(tls.wrapping_add(u64::from(off)), h as u32)?;
                off += 4;
            }
        }
        // Align to 16 bytes.
        let pre = (16 - (off % 16)) % 16;
        off += pre;
        // Zero the declared section so unwritten out parameters don't leak request bytes.
        for i in 0..raw_section_words * 4 {
            self.mem.write_u8(tls.wrapping_add(u64::from(off + i)), 0)?;
        }
        if is_domain {
            self.mem.write_u32(
                tls.wrapping_add(u64::from(off)),
                domain_objects.len() as u32,
            )?;
            self.mem
                .write_u32(tls.wrapping_add(u64::from(off + 4)), 0)?;
            self.mem
                .write_u32(tls.wrapping_add(u64::from(off + 8)), 0)?;
            self.mem
                .write_u32(tls.wrapping_add(u64::from(off + 12)), 0)?;
            off += 16;
        }
        // SFCO header.
        self.mem
            .write_u32(tls.wrapping_add(u64::from(off)), 0x4F43_4653)?;
        self.mem
            .write_u32(tls.wrapping_add(u64::from(off + 4)), 0)?;
        self.mem
            .write_u32(tls.wrapping_add(u64::from(off + 8)), result)?;
        self.mem
            .write_u32(tls.wrapping_add(u64::from(off + 12)), 0)?;
        off += 16;
        for (i, &b) in raw_data.iter().enumerate() {
            self.mem
                .write_u8(tls.wrapping_add(u64::from(off + i as u32)), b)?;
        }
        off += raw_data_words * 4;
        // Domain object ids.
        for (i, &obj) in domain_objects.iter().enumerate() {
            self.mem
                .write_u32(tls.wrapping_add(u64::from(off + (i as u32) * 4)), obj)?;
        }
        Ok(())
    }

    /// A TIPC reply: the data words start with the `Result`, no SFCO header or alignment.
    fn write_tipc_reply(
        &mut self,
        tls: u64,
        result: u32,
        copy_handles: &[u64],
        move_handles: &[u64],
        raw_data: &[u8],
    ) -> Result<()> {
        let raw_words = 1 + raw_data.len().div_ceil(4) as u32;
        let has_handles = !copy_handles.is_empty() || !move_handles.is_empty();
        self.mem.write_u32(tls, 0)?;
        let mut header1 = raw_words;
        if has_handles {
            header1 |= 1 << 31;
        }
        self.mem.write_u32(tls.wrapping_add(4), header1)?;
        let mut off = 8u32;
        if has_handles {
            let desc = ((copy_handles.len() as u32) << 1) | ((move_handles.len() as u32) << 5);
            self.mem.write_u32(tls.wrapping_add(u64::from(off)), desc)?;
            off += 4;
            for &h in copy_handles.iter().chain(move_handles) {
                self.mem
                    .write_u32(tls.wrapping_add(u64::from(off)), h as u32)?;
                off += 4;
            }
        }
        // Clear before filling, as in the CMIF path.
        for i in 0..raw_words * 4 {
            self.mem.write_u8(tls.wrapping_add(u64::from(off + i)), 0)?;
        }
        self.mem
            .write_u32(tls.wrapping_add(u64::from(off)), result)?;
        off += 4;
        for (i, &b) in raw_data.iter().enumerate() {
            self.mem
                .write_u8(tls.wrapping_add(u64::from(off + i as u32)), b)?;
        }
        Ok(())
    }

    /// Hand back a sub-interface as a domain object or a moved session handle.
    /// Returns the key its state is filed under.
    pub(crate) fn reply_with_interface(
        &mut self,
        tls: u64,
        handle: u64,
        name: &str,
    ) -> Result<u64> {
        if self.ipc_is_domain_request(tls) {
            let obj = self.alloc_domain_object();
            self.record_domain_object(handle, obj, name);
            self.write_ipc_response(tls, 0, &[], &[], &[obj])?;
            Ok(Self::object_key(handle, obj))
        } else {
            let sub = self.alloc_handle();
            self.record_handle(sub, name);
            self.write_ipc_response(tls, 0, &[sub], &[], &[])?;
            Ok(Self::object_key(sub, 0))
        }
    }

    pub(crate) fn alloc_handle(&mut self) -> u64 {
        let h = self.next_handle as u64;
        self.next_handle = self.next_handle.wrapping_add(1);
        h
    }

    pub(crate) fn record_handle(&mut self, handle: u64, name: &str) {
        self.service_handles.insert(handle, name.to_owned());
    }

    /// Close one session. A clone only stops aliasing its owner; the owner's
    /// state goes once it and every clone of it are closed.
    pub(crate) fn close_session(&mut self, session: u64) {
        let owner = self.session_owners.remove(&session);
        if owner.is_some() {
            self.service_handles.remove(&session);
        }
        let owner = owner.unwrap_or(session);
        if self.session_owners.values().any(|&o| o == owner) {
            if owner == session {
                self.closed_owners.insert(owner);
            }
            return;
        }
        if owner == session || self.closed_owners.remove(&owner) {
            self.forget_handle(owner);
        }
    }

    /// Drop everything recorded for a closed session.
    pub(crate) fn forget_handle(&mut self, handle: u64) {
        self.service_handles.remove(&handle);
        self.domain_objects.retain(|&(owner, _), _| owner != handle);
        self.vi_ifaces.remove(&handle);
        self.fabricated_objects
            .retain(|&(session, _), _| session != handle);
        // Kept events are filed by session or by `object_key` on it.
        self.service_events
            .retain(|&(_, object), _| object != handle && object >> 32 != handle);
        let session = handle << 32;
        self.process_mut()
            .fs_files
            .retain(|&key, _| key & !0xFFFF_FFFF != session);
        self.process_mut()
            .fs_dirs
            .retain(|&key, _| key & !0xFFFF_FFFF != session);
        self.process_mut()
            .acc_profiles
            .retain(|&key, _| key & !0xFFFF_FFFF != session);
        self.process_mut()
            .erpt_readers
            .retain(|&key, _| key & !0xFFFF_FFFF != session);
        self.process_mut()
            .opus_decoders
            .retain(|&key, _| key & !0xFFFF_FFFF != session);
        self.process_mut()
            .nifm_requests
            .retain(|&key, _| key & !0xFFFF_FFFF != session);
        self.process_mut()
            .ldn_sessions
            .retain(|&key, _| key & !0xFFFF_FFFF != session);
        self.ssl_forget_session(session);
    }

    pub(crate) fn service_name(&self, handle: u64) -> Option<&str> {
        self.service_handles.get(&handle).map(|s| s.as_str())
    }

    pub(crate) fn read_port_name(&self, ptr: u64) -> String {
        let mut name = Vec::new();
        for i in 0..16u32 {
            match self.mem.read_u8(ptr.wrapping_add(u64::from(i))) {
                Ok(0) | Err(_) => break,
                Ok(b) => name.push(b),
            }
        }
        String::from_utf8_lossy(&name).into_owned()
    }

    pub(crate) fn u64_to_service_name(&self, value: u64) -> String {
        let bytes = value.to_le_bytes();
        let len = bytes.iter().position(|&b| b == 0).unwrap_or(8);
        String::from_utf8_lossy(&bytes[..len]).into_owned()
    }

    /// The interface a request is addressed to, by domain object or session handle,
    /// or `root` if nothing named it.
    pub(crate) fn ipc_interface(&self, tls: u64, handle: u64, root: &'static str) -> String {
        if self.ipc_is_domain_request(tls) {
            let object_id = self.ipc_domain_object_id(tls);
            self.domain_interface(handle, object_id)
                .unwrap_or(root)
                .to_owned()
        } else {
            self.service_name(handle).unwrap_or(root).to_owned()
        }
    }

    /// Key for the per-object state maps: `handle:object_id`.
    pub(crate) fn object_key(handle: u64, object_id: u32) -> u64 {
        (handle << 32) | u64::from(object_id)
    }

    /// The state key of this request's object, as [`Cpu::reply_with_interface`] returned it.
    pub(crate) fn ipc_object_key(&self, tls: u64, handle: u64) -> u64 {
        if self.ipc_is_domain_request(tls) {
            Self::object_key(handle, self.ipc_domain_object_id(tls))
        } else {
            Self::object_key(handle, 0)
        }
    }

    /// The key of the `index`-th object a request sends: a domain in-object or a moved session.
    pub(crate) fn ipc_input_object_key(&self, tls: u64, handle: u64, index: u32) -> Option<u64> {
        if self.ipc_is_domain_request(tls) {
            let start = self.ipc_reply_start(tls);
            let count = self
                .mem
                .read_u8(tls.wrapping_add(u64::from(start + 1)))
                .ok()?;
            if index >= u32::from(count) {
                return None;
            }
            let data_size = u32::from(
                self.mem
                    .read_u16(tls.wrapping_add(u64::from(start + 2)))
                    .ok()?,
            );
            let at = start + 0x10 + data_size + 4 * index;
            let object_id = self.mem.read_u32(tls.wrapping_add(u64::from(at))).ok()?;
            Some(Self::object_key(handle, object_id))
        } else {
            if self.mem.read_u32(tls.wrapping_add(4)).ok()? >> 31 == 0 {
                return None;
            }
            let special = self.mem.read_u32(tls.wrapping_add(8)).ok()?;
            let copies = (special >> 1) & 0xf;
            let moves = (special >> 5) & 0xf;
            if index >= moves {
                return None;
            }
            let mut at = 12;
            if special & 1 != 0 {
                at += 8; // pid
            }
            let session = self
                .mem
                .read_u32(tls.wrapping_add(u64::from(at + 4 * (copies + index))))
                .ok()?;
            Some(Self::object_key(u64::from(session), 0))
        }
    }

    /// Whether the request is a control message (type 5, or 7 with context).
    pub(crate) fn ipc_is_control_request(&self, tls: u64) -> bool {
        matches!(self.ipc_message_type(tls), 5 | 7)
    }

    /// Whether the request is a domain message (domain header type byte 1).
    pub(crate) fn ipc_is_domain_request(&self, tls: u64) -> bool {
        if self.ipc_is_tipc_request(tls) {
            return false;
        }
        let start = self.ipc_reply_start(tls);
        self.mem
            .read_u8(tls.wrapping_add(u64::from(start)))
            .unwrap_or(0)
            == 1
    }

    /// Whether the request is a domain close (type byte 2), which has no `CmifInHeader`.
    pub(crate) fn ipc_is_domain_close(&self, tls: u64) -> bool {
        if self.ipc_is_tipc_request(tls) {
            return false;
        }
        self.mem
            .read_u8(tls.wrapping_add(u64::from(self.ipc_reply_start(tls))))
            .unwrap_or(0)
            == 2
    }

    /// Forget one object and acknowledge the close.
    pub(crate) fn close_domain_object(
        &mut self,
        tls: u64,
        handle: u64,
        object_id: u32,
    ) -> Result<()> {
        // Closes never reach `ssl_request`, so its context count drops here.
        if self.domain_interface(handle, object_id) == Some("ssl:context") {
            self.process_mut().ssl_contexts = self.process().ssl_contexts.saturating_sub(1);
        }
        self.process_mut()
            .opus_decoders
            .remove(&Self::object_key(handle, object_id));
        self.domain_objects.remove(&(handle, object_id));
        self.write_ipc_response(tls, 0, &[], &[], &[])
    }

    pub(crate) fn ipc_domain_object_id(&self, tls: u64) -> u32 {
        let start = self.ipc_reply_start(tls);
        self.mem
            .read_u32(tls.wrapping_add(u64::from(start + 4)))
            .unwrap_or(0xFFFFFFFF)
    }

    pub(crate) fn alloc_domain_object(&mut self) -> u32 {
        let id = self.next_domain_object_id;
        self.next_domain_object_id = id.wrapping_add(1);
        if id == 0 {
            1
        } else {
            id
        }
    }

    pub(crate) fn record_domain_object(&mut self, handle: u64, object_id: u32, name: &str) {
        self.domain_objects
            .insert((handle, object_id), name.to_owned());
    }

    pub(crate) fn domain_interface(&self, handle: u64, object_id: u32) -> Option<&str> {
        self.domain_objects
            .get(&(handle, object_id))
            .map(|s| s.as_str())
    }

    /// Answer a control message (`ConvertToDomain` and the rest); returns whether it was one.
    pub(crate) fn ipc_answer_control(
        &mut self,
        tls: u64,
        handle: u64,
        name: &str,
        cmd_id: Option<u32>,
    ) -> Result<bool> {
        const CONVERT_TO_DOMAIN: u32 = 0;
        if !self.ipc_is_control_request(tls) {
            return Ok(false);
        }
        match cmd_id {
            Some(CONVERT_TO_DOMAIN) => {
                let obj = self.alloc_domain_object();
                self.record_domain_object(handle, obj, name);
                self.write_ipc_response(tls, 0, &[], &obj.to_le_bytes(), &[])?;
            }
            _ => self.write_ipc_response(tls, 0, &[], &POINTER_BUFFER_SIZE.to_le_bytes(), &[])?,
        }
        Ok(true)
    }

    /// An event a service object hands out, allocated on first request and reused.
    pub(crate) fn kept_event(&mut self, purpose: &'static str, object: u64) -> u64 {
        if let Some(&event) = self.service_events.get(&(purpose, object)) {
            return event;
        }
        let event = self.alloc_event(purpose, false);
        self.service_events.insert((purpose, object), event);
        event
    }

    /// Refuse a command with `cmif`'s unknown-command-id result, warning once.
    pub(crate) fn unimplemented_command(
        &mut self,
        tls: u64,
        iface: &str,
        cmd_id: Option<u32>,
    ) -> Result<()> {
        /// `cmif` module 10, description 221.
        const UNKNOWN_COMMAND_ID: u32 = 10 | (221 << 9);
        self.count_gap(GapKind::Refused, iface, cmd_id);
        if self.unimplemented_ipc.insert((iface.to_string(), cmd_id)) {
            let pc = self.pc;
            // Log the request's shape: data words and buffers.
            let hdr1 = self.mem.read_u32(tls).unwrap_or(0);
            let hdr2 = self.mem.read_u32(tls.wrapping_add(4)).unwrap_or(0);
            let statics = (hdr1 >> 16) & 0xf;
            let send = (hdr1 >> 20) & 0xf;
            let recv = (hdr1 >> 24) & 0xf;
            let recv_static = matches!((hdr2 >> 10) & 0xf, 2..) as u32;
            let words = hdr2 & 0x3ff;
            self.log(
                Level::Warn,
                &format!(
                    "[ipc] unimplemented: {iface} cmd={cmd_id:?} (pc={pc:#x}, {words} data words, \
                 buffers: {statics} static/{send} send/{recv} recv/{recv_static} recv-static)"
                ),
            );
        }
        self.write_ipc_response(tls, UNKNOWN_COMMAND_ID, &[], &[], &[])
    }

    /// Answer an unimplemented command with success, a reused sub-session or domain
    /// object, and an event nothing signals.
    pub(crate) fn reply_with_fabricated_object(
        &mut self,
        tls: u64,
        handle: u64,
        name: &str,
        cmd_id: Option<u32>,
    ) -> Result<()> {
        self.warn_stub(
            name,
            cmd_id,
            "a fabricated out-object and an event nothing signals",
        );
        let key = (handle, cmd_id.unwrap_or(u32::MAX));
        let (object_id, sub, event) = match self.fabricated_objects.get(&key) {
            Some(&triple) => triple,
            None => {
                let object_id = self.next_object_id;
                self.next_object_id = object_id.wrapping_add(1);
                let sub = self.alloc_handle();
                let event = self.alloc_event("ipc:fabricated", true);
                self.fabricated_objects.insert(key, (object_id, sub, event));
                (object_id, sub, event)
            }
        };
        if self.ipc_is_domain_request(tls) {
            self.record_domain_object(handle, object_id, name);
            self.write_ipc_reply(
                tls,
                0,
                &[event],
                &[],
                &object_id.to_le_bytes(),
                &[object_id],
            )
        } else {
            self.record_handle(sub, name);
            self.write_ipc_reply(tls, 0, &[event], &[sub], &object_id.to_le_bytes(), &[])
        }
    }

    /// Warn once that a service has no implementation at all.
    pub(crate) fn warn_no_implementation(&mut self, service: &str, cmd_id: Option<u32>) {
        self.count_gap(GapKind::Missing, service, cmd_id);
        if self.unimplemented_ipc.insert((service.to_string(), cmd_id)) {
            self.log(
                Level::Warn,
                &format!("[ipc] no implementation: {service} cmd={cmd_id:?}"),
            );
        }
    }

    /// Warn once that a command was answered with an invented value or an unsignalled event.
    pub(crate) fn warn_stub(&mut self, iface: &str, cmd_id: Option<u32>, what: &str) {
        self.count_gap(GapKind::Stub, iface, cmd_id);
        if self.stubbed_ipc.insert((iface.to_string(), cmd_id)) {
            self.log(
                Level::Warn,
                &format!("[ipc] stub: {iface} cmd={cmd_id:?} ({what})"),
            );
        }
    }

    /// Count one call towards the next [`Cpu::take_service_gaps`].
    pub(crate) fn count_gap(&mut self, kind: GapKind, name: &str, command: Option<u32>) {
        // Look up first so an already-counted pair doesn't allocate.
        if let Some(calls) = self
            .gap_calls
            .iter_mut()
            .find(|((k, n, c), _)| *k == kind && n == name && *c == command)
            .map(|(_, calls)| calls)
        {
            *calls += 1;
            return;
        }
        if self.gap_calls.len() < GAP_CAP {
            self.gap_calls.insert((kind, name.to_owned(), command), 1);
        }
    }

    /// Every gap counted since the last call, in kind and name order.
    pub fn take_service_gaps(&mut self) -> Vec<ServiceGap> {
        std::mem::take(&mut self.gap_calls)
            .into_iter()
            .map(|((kind, name, command), calls)| ServiceGap {
                kind,
                name,
                command,
                calls,
            })
            .collect()
    }

    pub(crate) fn sm_request(&mut self, tls: u64, cmd_id: Option<u32>, _handle: u64) -> Result<()> {
        match cmd_id {
            Some(0) => self.write_ipc_response(tls, 0, &[], &[], &[]),
            Some(1) => {
                // GetService: raw data is the 8-byte service name.
                let name_raw = self.mem.read_u64(self.ipc_request_data(tls)).unwrap_or(0);
                let name = self.u64_to_service_name(name_raw);
                let handle = self.alloc_handle();
                self.record_handle(handle, &name);
                self.write_ipc_response(tls, 0, &[handle], &[], &[])
            }
            // RegisterService(name, is_light, max_sessions) -> port. Homebrew probes for a
            // running service by trying to take its name, so a taken name must fail.
            Some(2) => {
                let name = self.sm_request_name(tls);
                if self.sm_has_service(&name) {
                    return self.write_ipc_response(tls, SM_ALREADY_REGISTERED, &[], &[], &[]);
                }
                self.guest_services.insert(name);
                let handle = self.alloc_handle();
                self.write_ipc_response(tls, 0, &[handle], &[], &[])
            }
            // UnregisterService(name): only the guest's own registrations can go.
            Some(3) => {
                let name = self.sm_request_name(tls);
                let result = if self.guest_services.remove(&name) {
                    0
                } else if SM_SERVICES.contains(&name.as_str()) {
                    SM_NOT_ALLOWED
                } else {
                    SM_NOT_REGISTERED
                };
                self.write_ipc_response(tls, result, &[], &[], &[])
            }
            // Atmosphère's HasService(name) -> bool.
            Some(65100) => {
                let name = self.sm_request_name(tls);
                let known = self.sm_has_service(&name);
                self.write_ipc_response(tls, 0, &[], &[u8::from(known)], &[])
            }
            _ if self.ipc_is_control_request(tls) => self.write_ipc_response(tls, 0, &[], &[], &[]),
            _ => self.unimplemented_command(tls, "sm:", cmd_id),
        }
    }

    /// The service name an `sm` request carries in its first eight bytes.
    fn sm_request_name(&self, tls: u64) -> String {
        let name_raw = self.mem.read_u64(self.ipc_request_data(tls)).unwrap_or(0);
        self.u64_to_service_name(name_raw)
    }

    /// Whether `name` is hosted, by this emulator or by a guest `RegisterService`.
    fn sm_has_service(&self, name: &str) -> bool {
        SM_SERVICES.contains(&name) || self.guest_services.contains(name)
    }

    /// `csrng`: pseudo-random bytes (splitmix64 seeded from the emulated clock).
    pub(crate) fn csrng_request(&mut self, tls: u64, cmd_id: Option<u32>) -> Result<()> {
        if self.ipc_is_control_request(tls) {
            return self.write_ipc_response(tls, 0, &[], &0u16.to_le_bytes(), &[]);
        }
        match cmd_id {
            // GenerateRandomBytes -> the bytes, in an output buffer.
            Some(0) => {
                if let Some((addr, size)) = self.ipc_output_buffer(tls, 0) {
                    if addr != 0 {
                        let mut offset = 0u32;
                        while offset < size {
                            let word = self.next_random_u64().to_le_bytes();
                            for &byte in word.iter().take((size - offset).min(8) as usize) {
                                self.mem
                                    .write_u8(addr.wrapping_add(u64::from(offset)), byte)?;
                                offset += 1;
                            }
                        }
                    }
                }
                self.write_ipc_response(tls, 0, &[], &[], &[])
            }
            _ => self.unimplemented_command(tls, "csrng", cmd_id),
        }
    }

    /// `spl:`: only `GetConfig`, answered as an Icosa retail unit.
    pub(crate) fn spl_request(&mut self, tls: u64, cmd_id: Option<u32>) -> Result<()> {
        if self.ipc_is_control_request(tls) {
            return self.write_ipc_response(tls, 0, &[], &0u16.to_le_bytes(), &[]);
        }
        match cmd_id {
            // GetConfig(u32 ConfigItem) -> u64.
            Some(0) => {
                let item = self.mem.read_u32(self.ipc_request_data(tls)).unwrap_or(0);
                let value: u64 = match item {
                    // DisableProgramVerification: verification is on.
                    0 => 0,
                    // DramId.
                    1 => 0,
                    // HardwareType: Icosa, the original console.
                    4 => 0,
                    // HardwareState: Production, not a development unit.
                    5 => 1,
                    // IsRecoveryBoot: this booted normally.
                    6 => 0,
                    // DeviceId: a fixed placeholder.
                    7 => SPL_DEVICE_ID,
                    // MemoryArrange: the standard 4 GiB layout.
                    9 => 0,
                    // IsDebugMode: no.
                    10 => 0,
                    // Everything else, including Atmosphère's 65000+ extensions, reads as zero.
                    _ => 0,
                };
                self.write_ipc_response(tls, 0, &[], &value.to_le_bytes(), &[])
            }
            _ => self.unimplemented_command(tls, "spl:", cmd_id),
        }
    }

    /// The application's process id, or ProcessNotFound when homebrew booted in its place:
    /// hbmenu runs as an applet, so no application is running alongside it.
    fn reply_application_process_id(&mut self, tls: u64) -> Result<()> {
        let homebrew = self.processes.get(&ROOT_PID).is_some_and(|root| {
            root.module_names
                .iter()
                .any(|(_, _, name)| name == "homebrew")
        });
        if homebrew {
            return self.write_ipc_response(tls, PM_PROCESS_NOT_FOUND, &[], &[], &[]);
        }
        self.write_ipc_response(tls, 0, &[], &PROCESS_ID.to_le_bytes(), &[])
    }

    /// `pm:*`: the process manager, answering for the single application process.
    pub(crate) fn pm_request(&mut self, tls: u64, handle: u64, cmd_id: Option<u32>) -> Result<()> {
        if self.ipc_is_control_request(tls) {
            return self.write_ipc_response(tls, 0, &[], &0u16.to_le_bytes(), &[]);
        }
        let iface = self.service_name(handle).unwrap_or("pm:shell").to_string();
        match iface.as_str() {
            // IDebugMonitorInterface.
            "pm:dmnt" => match cmd_id {
                // GetJitDebugProcessIdList -> 0.
                Some(0) => self.write_ipc_response(tls, 0, &[], &0i32.to_le_bytes(), &[]),
                // GetProcessId(program_id) -> this process.
                Some(2) => self.write_ipc_response(tls, 0, &[], &PROCESS_ID.to_le_bytes(), &[]),
                Some(4) => self.reply_application_process_id(tls),
                _ => self.unimplemented_command(tls, &iface, cmd_id),
            },
            // IInformationInterface::GetProgramId(u64 pid) -> u64 program_id.
            "pm:info" => match cmd_id {
                Some(0) if self.ipc_arg_u64(tls, 0) != PROCESS_ID => {
                    self.write_ipc_response(tls, PM_PROCESS_NOT_FOUND, &[], &[], &[])
                }
                Some(0) => {
                    let program_id = self.process().program_id;
                    self.write_ipc_response(tls, 0, &[], &program_id.to_le_bytes(), &[])
                }
                _ => self.unimplemented_command(tls, &iface, cmd_id),
            },
            // IBootModeInterface::GetBootMode -> Normal.
            "pm:bm" => match cmd_id {
                Some(0) => self.write_ipc_response(tls, 0, &[], &0u32.to_le_bytes(), &[]),
                _ => self.unimplemented_command(tls, &iface, cmd_id),
            },
            // IShellInterface: NotifyBootFinished, GetApplicationProcessIdForShell.
            _ => match cmd_id {
                Some(7) => self.write_ipc_response(tls, 0, &[], &[], &[]),
                Some(8) => self.reply_application_process_id(tls),
                _ => self.unimplemented_command(tls, &iface, cmd_id),
            },
        }
    }

    /// `btm:sys` and its `IBtmSystemCore`: no radio, and nothing ever pairs.
    pub(crate) fn btm_request(&mut self, tls: u64, handle: u64, cmd_id: Option<u32>) -> Result<()> {
        if self.ipc_answer_control(tls, handle, "btm:sys", cmd_id)? {
            return Ok(());
        }
        let iface = self.ipc_interface(tls, handle, "btm:sys");
        match iface.as_str() {
            "btm:core" => match cmd_id {
                // StartGamepadPairing / CancelGamepadPairing.
                Some(0) | Some(1) => {
                    self.bt_gamepad_pairing = cmd_id == Some(0);
                    self.write_ipc_response(tls, 0, &[], &[], &[])
                }
                // ClearGamepadPairingDatabase: already empty.
                Some(2) => self.write_ipc_response(tls, 0, &[], &[], &[]),
                // GetPairedGamepadCount -> u8.
                Some(3) => self.write_ipc_response(tls, 0, &[], &[0u8], &[]),
                // EnableRadio / DisableRadio / IsRadioEnabled, backed by the system setting.
                Some(4) | Some(5) => {
                    let on = cmd_id == Some(4);
                    self.store_system_settings(|settings| settings.bluetooth_enable = on);
                    self.write_ipc_response(tls, 0, &[], &[], &[])
                }
                Some(6) => {
                    let enabled = u8::from(self.system_settings().bluetooth_enable);
                    self.write_ipc_response(tls, 0, &[], &[enabled], &[])
                }
                // AcquireRadioEvent / AcquireGamepadPairingEvent / AcquireAudioDeviceConnectionEvent
                // -> (acquired, event).
                Some(7) | Some(8) | Some(14) => {
                    let purpose = match cmd_id {
                        Some(7) => "btm:radio",
                        Some(8) => "btm:gamepad-pairing",
                        _ => "btm:audio-device-connection",
                    };
                    let event = self.kept_event(purpose, handle);
                    self.write_ipc_reply(tls, 0, &[event], &[], &[1u8], &[])
                }
                // IsGamepadPairingStarted -> bool.
                Some(9) => {
                    let started = u8::from(self.bt_gamepad_pairing);
                    self.write_ipc_response(tls, 0, &[], &[started], &[])
                }
                // GetConnectedAudioDevices / GetPairedAudioDevices -> count: no Bluetooth audio device.
                Some(17) | Some(20) => {
                    self.write_ipc_response(tls, 0, &[], &0i32.to_le_bytes(), &[])
                }
                // Request/CancelAudioDeviceConnectionRejection: no connection to reject.
                Some(22) | Some(23) => self.write_ipc_response(tls, 0, &[], &[], &[]),
                _ => self.unimplemented_command(tls, &iface, cmd_id),
            },
            // IBtmSystem: GetCore.
            _ => match cmd_id {
                Some(0) => {
                    self.reply_with_interface(tls, handle, "btm:core")?;
                    Ok(())
                }
                _ => self.unimplemented_command(tls, &iface, cmd_id),
            },
        }
    }

    /// `nfc:sys` and its `ISystem`: no reader attached; the enabled flag is a setting.
    pub(crate) fn nfc_request(&mut self, tls: u64, handle: u64, cmd_id: Option<u32>) -> Result<()> {
        /// `nn::nfc::State`.
        const STATE_NON_INITIALIZED: u32 = 0;
        const STATE_INITIALIZED: u32 = 1;
        if self.ipc_answer_control(tls, handle, "nfc:sys", cmd_id)? {
            return Ok(());
        }
        let iface = self.ipc_interface(tls, handle, "nfc:sys");
        match iface.as_str() {
            "nfc:system" => match cmd_id {
                // Initialize / Finalize, and the 4.0.0+ System variants.
                Some(0) | Some(400) => {
                    self.nfc_initialized = true;
                    self.write_ipc_response(tls, 0, &[], &[], &[])
                }
                Some(1) | Some(401) => {
                    self.nfc_initialized = false;
                    self.write_ipc_response(tls, 0, &[], &[], &[])
                }
                // GetStateOld / GetState -> nn::nfc::State.
                Some(2) | Some(402) => {
                    let state = if self.nfc_initialized {
                        STATE_INITIALIZED
                    } else {
                        STATE_NON_INITIALIZED
                    };
                    self.write_ipc_response(tls, 0, &[], &state.to_le_bytes(), &[])
                }
                // IsNfcEnabledOld / IsNfcEnabled -> bool.
                Some(3) | Some(403) => {
                    let enabled = u8::from(self.system_settings().nfc_enable);
                    self.write_ipc_response(tls, 0, &[], &[enabled], &[])
                }
                // SetNfcEnabledOld / SetNfcEnabled(bool).
                Some(100) | Some(500) => {
                    let on = self.ipc_arg_u8(tls, 0) != 0;
                    self.store_system_settings(|settings| settings.nfc_enable = on);
                    self.write_ipc_response(tls, 0, &[], &[], &[])
                }
                // ListDevices: none.
                Some(404) => self.write_ipc_response(tls, 0, &[], &0i32.to_le_bytes(), &[]),
                // AttachAvailabilityChangeEvent: never signalled.
                Some(407) => {
                    let event = self.kept_event("nfc:availability", handle);
                    self.write_ipc_reply(tls, 0, &[event], &[], &[], &[])
                }
                // Everything else names a device, and there are none.
                _ => self.unimplemented_command(tls, &iface, cmd_id),
            },
            // ISystemManager: CreateSystemInterface.
            _ => match cmd_id {
                Some(0) => {
                    self.reply_with_interface(tls, handle, "nfc:system")?;
                    Ok(())
                }
                _ => self.unimplemented_command(tls, &iface, cmd_id),
            },
        }
    }

    /// `nfp:sys` and `nfp:user`, the amiibo service, and their `ISystem` and `IUser`:
    /// no reader attached.
    pub(crate) fn nfp_request(&mut self, tls: u64, handle: u64, cmd_id: Option<u32>) -> Result<()> {
        /// `nn::nfc::State`.
        const STATE_NON_INITIALIZED: u32 = 0;
        const STATE_INITIALIZED: u32 = 1;
        /// `nfp` module 115, description 64.
        const DEVICE_NOT_FOUND: u32 = 115 | (64 << 9);

        let (root, session) = match self.service_name(handle) {
            Some("nfp:user") | Some("nfp:iuser") => ("nfp:user", "nfp:iuser"),
            _ => ("nfp:sys", "nfp:system"),
        };
        if self.ipc_answer_control(tls, handle, root, cmd_id)? {
            return Ok(());
        }
        let iface = self.ipc_interface(tls, handle, root);
        if iface != session {
            // ISystemManager::CreateSystemInterface / IUserManager::CreateUserInterface.
            return match cmd_id {
                Some(0) => self.reply_with_interface(tls, handle, session).map(drop),
                _ => self.unimplemented_command(tls, &iface, cmd_id),
            };
        }
        let user = session == "nfp:iuser";
        match cmd_id {
            // Initialize / Finalize, and ISystem's InitializeSystem / FinalizeSystem.
            Some(0) | Some(1) => {
                let on = cmd_id == Some(0);
                if user {
                    self.nfp_user_initialized = on;
                } else {
                    self.nfp_initialized = on;
                }
                self.write_ipc_response(tls, 0, &[], &[], &[])
            }
            // ListDevices: none.
            Some(2) => self.write_ipc_response(tls, 0, &[], &0i32.to_le_bytes(), &[]),
            Some(19) => {
                let initialized = if user {
                    self.nfp_user_initialized
                } else {
                    self.nfp_initialized
                };
                let state = if initialized {
                    STATE_INITIALIZED
                } else {
                    STATE_NON_INITIALIZED
                };
                self.write_ipc_response(tls, 0, &[], &state.to_le_bytes(), &[])
            }
            // AttachAvailabilityChangeEvent: never signalled.
            Some(23) => {
                let event = self.kept_event("nfp:availability", handle);
                self.write_ipc_reply(tls, 0, &[event], &[], &[], &[])
            }
            // The commands that name a device, and there are none.
            Some(3..=18 | 20..=22 | 24) => {
                self.write_ipc_response(tls, DEVICE_NOT_FOUND, &[], &[], &[])
            }
            _ => self.unimplemented_command(tls, &iface, cmd_id),
        }
    }

    /// `ngc:u` and `ngct:u`, the profanity filter: nothing is profane.
    pub(crate) fn ngc_request(&mut self, tls: u64, handle: u64, cmd_id: Option<u32>) -> Result<()> {
        /// Nonzero, though there is no word list.
        const CONTENT_VERSION: u32 = 1;
        const NOTHING_PROFANE: u32 = 0;

        let root = match self.service_name(handle) {
            Some("ngct:u") | Some("ngct:s") => "ngct:u",
            _ => "ngc:u",
        };
        if self.ipc_answer_control(tls, handle, root, cmd_id)? {
            return Ok(());
        }
        if root == "ngct:u" {
            return match cmd_id {
                // Match(text) -> false.
                Some(0) => self.write_ipc_response(tls, 0, &[], &[0u8], &[]),
                // Filter(text) -> the text unchanged.
                Some(1) => {
                    let text = self.input_text(tls);
                    self.write_output_buffer(tls, 0, &text);
                    self.write_ipc_response(tls, 0, &[], &[], &[])
                }
                _ => self.unimplemented_command(tls, root, cmd_id),
            };
        }
        match cmd_id {
            // GetContentVersion -> u32.
            Some(0) => self.write_ipc_response(tls, 0, &[], &CONTENT_VERSION.to_le_bytes(), &[]),
            // Check / Check2 -> no flags.
            Some(1) | Some(4) => {
                self.write_ipc_response(tls, 0, &[], &NOTHING_PROFANE.to_le_bytes(), &[])
            }
            // Mask / Mask2 -> no flags, and the text written back unchanged.
            Some(2) | Some(5) => {
                let text = self.input_text(tls);
                self.write_output_buffer(tls, 0, &text);
                self.write_ipc_response(tls, 0, &[], &NOTHING_PROFANE.to_le_bytes(), &[])
            }
            // Reload: re-read the word list from system data. There is none.
            Some(3) => self.write_ipc_response(tls, 0, &[], &[], &[]),
            _ => self.unimplemented_command(tls, root, cmd_id),
        }
    }

    /// The text a request carries in its first input buffer, as bytes.
    fn input_text(&self, tls: u64) -> Vec<u8> {
        match self.ipc_input_buffer(tls, 0) {
            Some((addr, size)) if addr != 0 => self.read_bytes(addr, size),
            _ => Vec::new(),
        }
    }

    /// `npns:s` / `npns:u`, the push-notification client: never connected.
    pub(crate) fn npns_request(
        &mut self,
        tls: u64,
        handle: u64,
        cmd_id: Option<u32>,
    ) -> Result<()> {
        /// `nn::npns::State`.
        const STATE_NOT_CONNECTED: u32 = 0;

        let root = match self.service_name(handle) {
            Some("npns:u") => "npns:u",
            _ => "npns:s",
        };
        if self.ipc_answer_control(tls, handle, root, cmd_id)? {
            return Ok(());
        }
        match cmd_id {
            // ListenAll / ListenTo / ListenToByName / ListenToMyApplicationId.
            Some(1) | Some(2) | Some(8) | Some(26) => {
                self.write_ipc_response(tls, 0, &[], &[], &[])
            }
            // GetReceiveEvent / GetStateChangeEvent / GetRequestChangeStateCancelEvent: never signalled.
            Some(5) | Some(7) | Some(161) => {
                let purpose = match cmd_id {
                    Some(5) => "npns:receive",
                    Some(7) => "npns:state-change",
                    _ => "npns:request-change-state-cancel",
                };
                let event = self.kept_event(purpose, handle);
                self.write_ipc_reply(tls, 0, &[event], &[], &[], &[])
            }
            // GetState -> u32.
            Some(103) => {
                self.write_ipc_response(tls, 0, &[], &STATE_NOT_CONNECTED.to_le_bytes(), &[])
            }
            // GetLastNotifiedTime -> 0.
            Some(106) => self.write_ipc_response(tls, 0, &[], &0i64.to_le_bytes(), &[]),
            // Suspend / Resume: there is no session to suspend.
            Some(101) | Some(102) => self.write_ipc_response(tls, 0, &[], &[], &[]),
            // Receive / ReceiveRaw are refused: the empty-queue error is undocumented.
            _ => self.unimplemented_command(tls, root, cmd_id),
        }
    }
}

/// Request builders shared by service tests.
#[cfg(test)]
pub(crate) mod testing {
    use super::Cpu;

    pub(crate) const TLS: u64 = 0x2000;
    pub(crate) const SFCI: u32 = 0x4943_4653;

    /// The three words of a map-alias descriptor for `size` bytes at `address`.
    pub(crate) fn map_descriptor(address: u64, size: u32) -> [u32; 3] {
        let packed = ((((address >> 36) as u32) & 0x3F_FFFF) << 2)
            | ((((address >> 32) as u32) & 0xF) << 28);
        [size, address as u32, packed]
    }

    /// The two words of a send-static descriptor for `size` bytes at `address`.
    pub(crate) fn static_descriptor(address: u64, size: u32) -> [u32; 2] {
        let packed = (size << 16)
            | ((((address >> 32) as u32) & 0xF) << 12)
            | ((((address >> 36) as u32) & 0x3F) << 6);
        [packed, address as u32]
    }

    /// The two words of a receive-static entry for `size` bytes at `address`.
    pub(crate) fn recv_static_entry(address: u64, size: u32) -> [u32; 2] {
        [
            address as u32,
            (size << 16) | (((address >> 32) as u32) & 0xFFFF),
        ]
    }

    /// A CMIF request with no buffer descriptors, optionally on a domain.
    pub(crate) fn request(domain: bool, command_id: u32, payload: &[u8]) -> Cpu {
        let mut cpu = Cpu::new();
        cpu.mem.map_zero(TLS, 0x200).unwrap();
        marshal(&mut cpu, domain, command_id, payload);
        cpu
    }

    /// Marshal a request into the TLS buffer.
    pub(crate) fn marshal(cpu: &mut Cpu, domain: bool, command_id: u32, payload: &[u8]) {
        for i in (0..0x200u64).step_by(4) {
            cpu.mem.write_u32(TLS + i, 0).unwrap();
        }
        cpu.mem.write_u32(TLS, 4).unwrap(); // CmifCommandType_Request
        cpu.mem.write_u32(TLS + 4, 8).unwrap(); // num_data_words
        let mut at = TLS + 0x10; // the aligned data area
        if domain {
            cpu.mem.write_u8(at, 1).unwrap(); // CmifDomainRequestType_SendMessage
            cpu.mem.write_u32(at + 4, 7).unwrap(); // object id
            at += 0x10;
        }
        cpu.mem.write_u32(at, SFCI).unwrap();
        cpu.mem.write_u32(at + 8, command_id).unwrap();
        at += 0x10;
        for (i, &byte) in payload.iter().enumerate() {
            cpu.mem.write_u8(at + i as u64, byte).unwrap();
        }
    }

    #[test]
    fn request_payload_skips_the_domain_header() {
        // fsFileRead's payload is { u32 option, u32 pad, s64 offset, u64 size }.
        let mut payload = [0u8; 0x18];
        payload[8..16].copy_from_slice(&0x10u64.to_le_bytes());
        payload[16..24].copy_from_slice(&0x70u64.to_le_bytes());

        let plain = request(false, 0, &payload);
        assert_eq!(plain.ipc_request_data(TLS), TLS + 0x20);
        assert_eq!(plain.ipc_command_id(TLS), Some(0));
        assert!(!plain.ipc_is_domain_request(TLS));

        // A domain header pushes the payload 16 bytes further in.
        let domain = request(true, 0, &payload);
        assert_eq!(domain.ipc_request_data(TLS), TLS + 0x30);
        assert_eq!(domain.ipc_command_id(TLS), Some(0));
        assert!(domain.ipc_is_domain_request(TLS));
        assert_eq!(domain.ipc_domain_object_id(TLS), 7);

        let data = domain.ipc_request_data(TLS);
        assert_eq!(domain.mem.read_u64(data + 8).unwrap(), 0x10);
        assert_eq!(domain.mem.read_u64(data + 0x10).unwrap(), 0x70);
    }

    #[test]
    fn the_cmif_header_is_found_past_the_buffer_descriptors() {
        // Buffer descriptors push the CMIF header further in.
        let cpu = Cpu::new();
        cpu.mem.map_zero(TLS, 0x200).unwrap();
        // type 4, 0 statics, 2 send buffers, 1 recv buffer → the data area is
        // 8 + 3*12 = 44 bytes in, rounded up to 0x30.
        cpu.mem.write_u32(TLS, 4 | (2 << 20) | (1 << 24)).unwrap();
        cpu.mem.write_u32(TLS + 4, 8).unwrap();
        let data_area = cpu.ipc_reply_start(TLS);
        assert_eq!(data_area, 0x30);
        let data_area = u64::from(data_area);
        cpu.mem.write_u32(TLS + data_area, SFCI).unwrap();
        cpu.mem.write_u32(TLS + data_area + 8, 0x1b).unwrap();
        assert_eq!(cpu.ipc_command_id(TLS), Some(0x1b));
        assert_eq!(cpu.ipc_request_data(TLS), TLS + data_area + 0x10);

        // And when the descriptor walk doesn't land exactly on it (0x40 here),
        // the scan of the message buffer still finds it.
        let cpu = Cpu::new();
        cpu.mem.map_zero(TLS, 0x200).unwrap();
        cpu.mem.write_u32(TLS, 4).unwrap();
        cpu.mem.write_u32(TLS + 4, 8).unwrap();
        cpu.mem.write_u32(TLS + 0x40, SFCI).unwrap();
        cpu.mem.write_u32(TLS + 0x48, 0x1b).unwrap();
        assert_eq!(cpu.ipc_command_id(TLS), Some(0x1b));
        assert_eq!(cpu.ipc_request_data(TLS), TLS + 0x50);
    }

    #[test]
    fn reply_header_type_is_zero_and_carries_the_move_handle() {
        let mut cpu = request(false, 1, &[]);
        cpu.write_ipc_response(TLS, 0, &[0x1234], &7u32.to_le_bytes(), &[])
            .unwrap();

        // Reply type is 0 (libtransistor rejects anything but 0 or 4).
        assert_eq!(cpu.mem.read_u32(TLS).unwrap() & 0xFFFF, 0);
        // Word 1: the raw-data word count with bit 31 set for the handle
        // descriptor that follows.
        let header1 = cpu.mem.read_u32(TLS + 4).unwrap();
        assert_eq!(header1 >> 31, 1);
        assert_eq!(header1 & 0x1FF, 4 + 1 + 4); // SFCO + one word + padding
        assert_eq!(cpu.mem.read_u32(TLS + 8).unwrap(), 1 << 5);
        assert_eq!(cpu.mem.read_u32(TLS + 12).unwrap(), 0x1234);
        // The data section is 16-byte aligned: SFCO, version, result, token,
        // then the payload.
        assert_eq!(cpu.mem.read_u32(TLS + 0x10).unwrap(), 0x4F43_4653);
        assert_eq!(cpu.mem.read_u32(TLS + 0x18).unwrap(), 0);
        assert_eq!(cpu.mem.read_u32(TLS + 0x20).unwrap(), 7);
    }

    #[test]
    fn an_auto_select_buffer_is_found_in_whichever_form_it_arrived() {
        // AutoSelect fills both descriptor forms and nulls the unused one, above 4 GiB too.
        const SIZE: u32 = 0x40;
        for buffer in [0x3000, 0x20_1234_5000] {
            auto_select_finds(buffer, SIZE);
        }
    }

    fn auto_select_finds(buffer: u64, size: u32) {
        for through_pointer in [true, false] {
            let cpu = auto_select_request(1, &[], buffer, size, through_pointer);
            assert_eq!(
                cpu.ipc_input_buffer(TLS, 0),
                Some((buffer, size)),
                "input at {buffer:#x}, through_pointer={through_pointer}"
            );
            assert_eq!(
                cpu.ipc_output_buffer(TLS, 0),
                Some((buffer, size)),
                "output at {buffer:#x}, through_pointer={through_pointer}"
            );
            assert_eq!(
                cpu.ipc_buffers(TLS),
                (vec![(buffer, size)], vec![(buffer, size)]),
                "both at {buffer:#x}, through_pointer={through_pointer}"
            );
        }
    }

    #[test]
    fn a_static_buffer_is_found_past_the_handles_a_special_header_carries() {
        // The static descriptor sits past the special header's copy and move handles.
        const PATH: u64 = 0x10_8765_3000;

        let cpu = Cpu::new();
        cpu.mem.map_zero(TLS, 0x200).unwrap();
        cpu.mem.map_zero(PATH, 0x100).unwrap();
        for (i, &byte) in b"/save/data.bin\0".iter().enumerate() {
            cpu.mem.write_u8(PATH + i as u64, byte).unwrap();
        }

        // A Request with one send-static, and a special header carrying two
        // copy handles and one move handle ahead of the descriptors.
        cpu.mem.write_u32(TLS, 4 | (1 << 16)).unwrap();
        cpu.mem.write_u32(TLS + 4, 8 | (1 << 31)).unwrap();
        cpu.mem.write_u32(TLS + 8, (2 << 1) | (1 << 5)).unwrap();
        for slot in 0..3u32 {
            cpu.mem
                .write_u32(TLS + 12 + u64::from(slot) * 4, 0xDEAD_0000 + slot)
                .unwrap();
        }
        let descriptor = TLS + 12 + 3 * 4;
        let [packed, low] = static_descriptor(PATH, 0x10);
        cpu.mem.write_u32(descriptor, packed).unwrap();
        cpu.mem.write_u32(descriptor + 4, low).unwrap();

        assert_eq!(cpu.ipc_static_buffers(TLS), vec![(PATH, 0x10)]);
        assert_eq!(cpu.ipc_request_path(TLS), "/save/data.bin");
    }

    /// A CMIF request whose first send-static buffer carries a path.
    pub(crate) fn request_with_path(command_id: u32, path: &str, payload: &[u8]) -> Cpu {
        let mut cpu = Cpu::new();
        cpu.mem.map_zero(TLS, 0x200).unwrap();
        cpu.mem.map_zero(PATH_AT, 0x400).unwrap();
        write_path_request(&mut cpu, command_id, path, payload);
        cpu
    }

    /// Where [`write_path_request`] parks the path it hands the service.
    const PATH_AT: u64 = 0x3800;

    /// [`request_with_path`] into an existing `Cpu`.
    pub(crate) fn write_path_request(cpu: &mut Cpu, command_id: u32, path: &str, payload: &[u8]) {
        for offset in (0..0x100u64).step_by(4) {
            cpu.mem.write_u32(TLS + offset, 0).unwrap();
        }
        for (i, &byte) in path.as_bytes().iter().enumerate() {
            cpu.mem.write_u8(PATH_AT + i as u64, byte).unwrap();
        }
        cpu.mem.write_u8(PATH_AT + path.len() as u64, 0).unwrap();
        cpu.mem.write_u32(TLS, 4 | (1 << 16)).unwrap(); // one send-static
        cpu.mem.write_u32(TLS + 4, 12).unwrap();
        let [packed, low] = static_descriptor(PATH_AT, path.len() as u32 + 1);
        cpu.mem.write_u32(TLS + 8, packed).unwrap();
        cpu.mem.write_u32(TLS + 12, low).unwrap();
        let at = TLS + 0x20;
        cpu.mem.write_u32(at, SFCI).unwrap();
        cpu.mem.write_u32(at + 8, command_id).unwrap();
        for (i, &byte) in payload.iter().enumerate() {
            cpu.mem.write_u8(at + 0x10 + i as u64, byte).unwrap();
        }
    }

    #[test]
    fn a_closed_session_forgets_its_recorded_state() {
        let mut cpu = Cpu::new();
        cpu.record_handle(9, "fsp-srv");
        cpu.record_domain_object(9, 1, "fsp-srv-fs");
        cpu.process_mut()
            .fs_files
            .insert(Cpu::object_key(9, 1), "/a.txt".to_owned());
        cpu.record_handle(10, "vi:m");
        cpu.forget_handle(9);
        assert!(cpu.service_name(9).is_none());
        assert!(cpu.domain_interface(9, 1).is_none());
        assert!(cpu.process().fs_files.is_empty());
        assert_eq!(cpu.service_name(10), Some("vi:m"));
    }

    /// Overwrite the TLS buffer with a fresh request, clearing it first.
    pub(crate) fn write_request(cpu: &mut Cpu, command_id: u32, payload: &[u8]) {
        for offset in (0..0x100u64).step_by(4) {
            cpu.mem.write_u32(TLS + offset, 0).unwrap();
        }
        cpu.mem.write_u32(TLS, 4).unwrap();
        cpu.mem.write_u32(TLS + 4, 8).unwrap();
        let at = TLS + 0x10;
        cpu.mem.write_u32(at, SFCI).unwrap();
        cpu.mem.write_u32(at + 8, command_id).unwrap();
        for (index, &byte) in payload.iter().enumerate() {
            cpu.mem.write_u8(at + 0x10 + index as u64, byte).unwrap();
        }
    }

    /// A CMIF request carrying one map-alias receive buffer.
    pub(crate) fn request_with_recv_buffer(
        command_id: u32,
        payload: &[u8],
        buffer: u64,
        size: u32,
    ) -> Cpu {
        let mut cpu = Cpu::new();
        cpu.mem.map_zero(TLS, 0x200).unwrap();
        write_map_buffer_request(&mut cpu, command_id, payload, buffer, size, false);
        cpu
    }

    /// Write a request carrying one map-alias send or receive buffer.
    pub(crate) fn write_map_buffer_request(
        cpu: &mut Cpu,
        command_id: u32,
        payload: &[u8],
        buffer: u64,
        size: u32,
        send: bool,
    ) {
        let one = [(buffer, size)];
        let (send, recv) = if send {
            (&one[..], &[][..])
        } else {
            (&[][..], &one[..])
        };
        write_buffer_request(cpu, command_id, payload, send, recv);
    }

    /// Marshal a request carrying map-alias send and receive buffers.
    pub(crate) fn write_buffer_request(
        cpu: &mut Cpu,
        command_id: u32,
        payload: &[u8],
        send: &[(u64, u32)],
        recv: &[(u64, u32)],
    ) {
        for offset in (0..0x200u64).step_by(4) {
            cpu.mem.write_u32(TLS + offset, 0).unwrap();
        }
        let counts = ((send.len() as u32) << 20) | ((recv.len() as u32) << 24);
        cpu.mem.write_u32(TLS, 4 | counts).unwrap();
        cpu.mem.write_u32(TLS + 4, 16).unwrap();
        // Each descriptor: size, low address word, packed high bits.
        for (index, &(address, size)) in send.iter().chain(recv).enumerate() {
            let at = TLS + 8 + 12 * index as u64;
            for (word, value) in map_descriptor(address, size).into_iter().enumerate() {
                cpu.mem.write_u32(at + 4 * word as u64, value).unwrap();
            }
        }
        let descriptors = 8 + 12 * (send.len() + recv.len()) as u64;
        let at = TLS + descriptors.div_ceil(16) * 16;
        cpu.mem.write_u32(at, SFCI).unwrap();
        cpu.mem.write_u32(at + 8, command_id).unwrap();
        for (index, &byte) in payload.iter().enumerate() {
            cpu.mem.write_u8(at + 0x10 + index as u64, byte).unwrap();
        }
    }

    /// A CMIF request offering one receive-static output buffer, after the data words.
    pub(crate) fn request_with_recv_static(
        command_id: u32,
        payload: &[u8],
        buffer: u64,
        size: u32,
    ) -> Cpu {
        let cpu = request(false, command_id, payload);
        // Padding, the CmifInHeader, then the payload.
        let data_words = 2 + 4 + payload.len().div_ceil(4) as u32;
        // recv_static_mode = 2 + one buffer.
        cpu.mem.write_u32(TLS + 4, data_words | (3 << 10)).unwrap();
        let at = TLS + 8 + 4 * u64::from(data_words);
        let [low, packed] = recv_static_entry(buffer, size);
        cpu.mem.write_u32(at, low).unwrap();
        cpu.mem.write_u32(at + 4, packed).unwrap();
        cpu
    }

    /// A CMIF request with one AutoSelect buffer; `through_pointer` picks which form is real.
    pub(crate) fn auto_select_request(
        command_id: u32,
        payload: &[u8],
        buffer: u64,
        size: u32,
        through_pointer: bool,
    ) -> Cpu {
        let cpu = Cpu::new();
        cpu.mem.map_zero(TLS, 0x200).unwrap();
        for offset in (0..0x200u64).step_by(4) {
            cpu.mem.write_u32(TLS + offset, 0).unwrap();
        }
        let (pointer, alias) = if through_pointer {
            ((buffer, size), (0, 0))
        } else {
            ((0, 0), (buffer, size))
        };
        // One send-static, one send and one receive buffer.
        cpu.mem
            .write_u32(TLS, 4 | (1 << 16) | (1 << 20) | (1 << 24))
            .unwrap();
        let [packed, low] = static_descriptor(pointer.0, pointer.1);
        cpu.mem.write_u32(TLS + 8, packed).unwrap();
        cpu.mem.write_u32(TLS + 12, low).unwrap();
        for (index, &(address, len)) in [alias, alias].iter().enumerate() {
            let at = TLS + 16 + 12 * index as u64;
            for (word, value) in map_descriptor(address, len).into_iter().enumerate() {
                cpu.mem.write_u32(at + 4 * word as u64, value).unwrap();
            }
        }
        // Padding, the CmifInHeader, then the payload.
        let data_words = 2 + 4 + payload.len().div_ceil(4) as u32;
        cpu.mem.write_u32(TLS + 4, data_words | (3 << 10)).unwrap();
        let data_area = TLS + 40;
        cpu.mem.write_u32(data_area + 8, SFCI).unwrap();
        cpu.mem.write_u32(data_area + 16, command_id).unwrap();
        for (index, &byte) in payload.iter().enumerate() {
            cpu.mem
                .write_u8(data_area + 24 + index as u64, byte)
                .unwrap();
        }
        let recv_list = data_area + 4 * u64::from(data_words);
        let [low, packed] = recv_static_entry(pointer.0, pointer.1);
        cpu.mem.write_u32(recv_list, low).unwrap();
        cpu.mem.write_u32(recv_list + 4, packed).unwrap();
        cpu
    }

    /// Marshal a request carrying map-alias send buffers.
    pub(crate) fn write_send_buffer_request(
        cpu: &mut Cpu,
        command_id: u32,
        payload: &[u8],
        buffers: &[(u64, u32)],
    ) {
        write_buffer_request(cpu, command_id, payload, buffers, &[]);
    }

    #[test]
    fn csrng_fills_the_buffer_with_bytes_that_differ() {
        const BUFFER: u64 = 0x20_0000_4000;
        let mut cpu = request_with_recv_buffer(0, &[], BUFFER, 0x20);
        cpu.mem.map_zero(BUFFER, 0x100).unwrap();
        cpu.set_unix_time(1_700_000_000);
        cpu.csrng_request(TLS, Some(0)).unwrap();
        let first = cpu.read_bytes(BUFFER, 0x20);
        assert_ne!(first, vec![0u8; 0x20], "the buffer was written");
        assert!(
            first.windows(8).any(|w| w != &first[..8]),
            "not one value repeated"
        );

        write_map_buffer_request(&mut cpu, 0, &[], BUFFER, 0x20, false);
        cpu.csrng_request(TLS, Some(0)).unwrap();
        assert_ne!(cpu.read_bytes(BUFFER, 0x20), first, "a second call differs");
    }

    #[test]
    fn sm_has_service_answers_only_for_services_it_implements() {
        for (name, expected) in [
            (&b"fsp-srv\0"[..], 1u8),
            (b"fsp-usb\0", 0),
            (b"tx\0\0\0\0\0\0", 0),
        ] {
            let mut cpu = request(false, 65100, name);
            cpu.sm_request(TLS, Some(65100), 0).unwrap();
            assert_eq!(cpu.mem.read_u32(TLS + 0x18).unwrap(), 0, "result");
            assert_eq!(cpu.mem.read_u8(TLS + 0x20).unwrap(), expected, "{name:?}");
        }
    }

    /// Send `sm` command `cmd` naming `name` on `cpu`, returning the result code.
    fn sm_call(cpu: &mut Cpu, cmd: u32, name: &[u8; 8]) -> u32 {
        marshal(cpu, false, cmd, name);
        cpu.sm_request(TLS, Some(cmd), 0).unwrap();
        cpu.mem.read_u32(TLS + 0x18).unwrap()
    }

    #[test]
    fn sm_refuses_to_register_a_name_already_taken() {
        let mut cpu = request(false, 0, &[]);
        assert_eq!(
            sm_call(&mut cpu, 2, b"dmnt:cht"),
            super::SM_ALREADY_REGISTERED
        );
        assert_eq!(
            sm_call(&mut cpu, 2, b"fsp-srv\0"),
            super::SM_ALREADY_REGISTERED
        );

        // A free name can be taken once, then is hosted until given back.
        assert_eq!(sm_call(&mut cpu, 2, b"myhb\0\0\0\0"), 0);
        assert_eq!(
            sm_call(&mut cpu, 2, b"myhb\0\0\0\0"),
            super::SM_ALREADY_REGISTERED
        );
        assert_eq!(sm_call(&mut cpu, 65100, b"myhb\0\0\0\0"), 0);
        assert_eq!(
            cpu.mem.read_u8(TLS + 0x20).unwrap(),
            1,
            "listed by HasService"
        );
        assert_eq!(sm_call(&mut cpu, 3, b"myhb\0\0\0\0"), 0);
        assert_eq!(sm_call(&mut cpu, 2, b"myhb\0\0\0\0"), 0, "free again");
    }

    #[test]
    fn sm_unregisters_only_the_guests_own_names() {
        let mut cpu = request(false, 0, &[]);
        assert_eq!(sm_call(&mut cpu, 3, b"fsp-srv\0"), super::SM_NOT_ALLOWED);
        assert_eq!(
            sm_call(&mut cpu, 3, b"nobody\0\0"),
            super::SM_NOT_REGISTERED
        );
    }

    #[test]
    fn spl_reports_a_retail_console() {
        // 4: HardwareType (Icosa), 5: HardwareState (Production), 10: IsDebugMode.
        for (item, expected) in [(4u32, 0u64), (5, 1), (10, 0)] {
            let mut cpu = request(false, 0, &item.to_le_bytes());
            cpu.spl_request(TLS, Some(0)).unwrap();
            assert_eq!(
                cpu.mem.read_u64(TLS + 0x20).unwrap(),
                expected,
                "config item {item}"
            );
        }
        // The device id is fixed and nonzero.
        let mut cpu = request(false, 0, &7u32.to_le_bytes());
        cpu.spl_request(TLS, Some(0)).unwrap();
        assert_eq!(cpu.mem.read_u64(TLS + 0x20).unwrap(), super::SPL_DEVICE_ID);
    }

    /// A CMIF control request (message type 5).
    pub(crate) fn control_request(command_id: u32) -> Cpu {
        let cpu = Cpu::new();
        cpu.mem.map_zero(TLS, 0x200).unwrap();
        cpu.mem.write_u32(TLS, 5).unwrap(); // CmifCommandType_Control
        cpu.mem.write_u32(TLS + 4, 8).unwrap();
        cpu.mem.write_u32(TLS + 0x10, SFCI).unwrap();
        cpu.mem.write_u32(TLS + 0x18, command_id).unwrap();
        cpu
    }

    #[test]
    fn pm_agrees_with_the_kernel_about_which_process_this_is() {
        let mut cpu = request(false, 4, &[]);
        cpu.register_service_handle(9, "pm:dmnt");
        cpu.pm_request(TLS, 9, Some(4)).unwrap();
        assert_eq!(cpu.mem.read_u64(TLS + 0x20).unwrap(), super::PROCESS_ID);

        // pm:info maps it to the program id.
        let mut cpu = request(false, 0, &super::PROCESS_ID.to_le_bytes());
        cpu.register_service_handle(9, "pm:info");
        cpu.set_program_id(0x0100_4890_117B_2000);
        cpu.pm_request(TLS, 9, Some(0)).unwrap();
        assert_eq!(cpu.mem.read_u64(TLS + 0x20).unwrap(), 0x0100_4890_117B_2000);
    }

    #[test]
    fn no_application_runs_beside_homebrew() {
        for (iface, cmd) in [("pm:dmnt", 4), ("pm:shell", 8)] {
            let mut cpu = request(false, cmd, &[]);
            cpu.record_module_name(0x0800_0000, 0x0900_0000, "homebrew");
            cpu.register_service_handle(9, iface);
            cpu.pm_request(TLS, 9, Some(cmd)).unwrap();
            assert_eq!(
                cpu.mem.read_u32(TLS + 0x18).unwrap(),
                super::PM_PROCESS_NOT_FOUND,
                "{iface}"
            );
        }
    }

    #[test]
    fn pm_info_knows_no_other_process() {
        let mut cpu = request(false, 0, &0u64.to_le_bytes());
        cpu.register_service_handle(9, "pm:info");
        cpu.pm_request(TLS, 9, Some(0)).unwrap();
        assert_eq!(
            cpu.mem.read_u32(TLS + 0x18).unwrap(),
            super::PM_PROCESS_NOT_FOUND
        );
    }
}

#[cfg(test)]
mod tests {
    use super::testing::*;

    #[test]
    fn a_stub_is_logged_once_per_interface_and_command() {
        let mut cpu = request(false, 0, &[]);
        cpu.warn_stub("am:self-controller", Some(230), "invented");
        cpu.warn_stub("am:self-controller", Some(230), "invented");
        cpu.warn_stub("am:self-controller", Some(231), "invented");
        let trace = String::from_utf8_lossy(&cpu.trace).into_owned();
        assert_eq!(
            trace
                .matches("[ipc] stub: am:self-controller cmd=Some(230)")
                .count(),
            1,
            "{trace}"
        );
        assert_eq!(
            trace
                .matches("[ipc] stub: am:self-controller cmd=Some(231)")
                .count(),
            1,
            "{trace}"
        );
    }

    #[test]
    fn ngc_writes_the_masked_text_back_rather_than_leaving_the_buffer() {
        const IN: u64 = 0x4000;
        const OUT: u64 = 0x5000;
        const TEXT: &[u8] = b"a perfectly ordinary console name";

        let mut cpu = request(false, 2, &[]);
        cpu.mem.map_zero(IN, 0x200).unwrap();
        cpu.mem.map_zero(OUT, 0x200).unwrap();
        for (index, &byte) in TEXT.iter().enumerate() {
            cpu.mem.write_u8(IN + index as u64, byte).unwrap();
        }
        cpu.register_service_handle(9, "ngc:u");
        write_buffer_request(&mut cpu, 2, &[], &[(IN, TEXT.len() as u32)], &[(OUT, 0x80)]);
        cpu.ngc_request(TLS, 9, Some(2)).unwrap();
        assert_eq!(cpu.mem.read_u32(TLS + 0x18).unwrap(), 0, "result");
        assert_eq!(cpu.mem.read_u32(TLS + 0x20).unwrap(), 0, "nothing masked");
        assert_eq!(cpu.read_bytes(OUT, TEXT.len() as u32), TEXT);
    }

    #[test]
    fn ngct_matches_nothing_and_filters_nothing() {
        // Match is a bool, and Filter writes its buffer like Mask.
        const IN: u64 = 0x4000;
        const OUT: u64 = 0x5000;
        const TEXT: &[u8] = b"still ordinary";

        let mut cpu = request(false, 0, &[]);
        cpu.mem.map_zero(IN, 0x200).unwrap();
        cpu.mem.map_zero(OUT, 0x200).unwrap();
        for (index, &byte) in TEXT.iter().enumerate() {
            cpu.mem.write_u8(IN + index as u64, byte).unwrap();
        }
        cpu.register_service_handle(9, "ngct:u");
        cpu.ngc_request(TLS, 9, Some(0)).unwrap();
        assert_eq!(cpu.mem.read_u32(TLS + 0x18).unwrap(), 0, "result");
        assert_eq!(
            cpu.mem.read_u32(TLS + 4).unwrap() & 0x1FF,
            4 + 1 + 4,
            "one data word"
        );
        assert_eq!(cpu.mem.read_u8(TLS + 0x20).unwrap(), 0, "nothing matched");

        write_buffer_request(&mut cpu, 1, &[], &[(IN, TEXT.len() as u32)], &[(OUT, 0x80)]);
        cpu.ngc_request(TLS, 9, Some(1)).unwrap();
        assert_eq!(cpu.read_bytes(OUT, TEXT.len() as u32), TEXT);
    }

    #[test]
    fn npns_hands_back_the_same_receive_event_every_time() {
        let mut cpu = request(false, 5, &[]);
        cpu.register_service_handle(9, "npns:s");
        cpu.npns_request(TLS, 9, Some(5)).unwrap();
        assert_eq!(cpu.mem.read_u32(TLS + 0x18).unwrap(), 0, "result");
        let first = cpu.mem.read_u32(TLS + 0x0c).unwrap();
        assert_ne!(first, 0, "no event came back");

        write_request(&mut cpu, 5, &[]);
        cpu.npns_request(TLS, 9, Some(5)).unwrap();
        assert_eq!(cpu.mem.read_u32(TLS + 0x18).unwrap(), 0, "result");
        assert_eq!(cpu.mem.read_u32(TLS + 0x0c).unwrap(), first, "same event");

        write_request(&mut cpu, 161, &[]);
        cpu.npns_request(TLS, 9, Some(161)).unwrap();
        assert_eq!(
            cpu.mem.read_u32(TLS + 0x18).unwrap(),
            0,
            "cancel event result"
        );
        assert_ne!(cpu.mem.read_u32(TLS + 0x0c).unwrap(), 0, "no cancel event");
        assert_ne!(cpu.mem.read_u32(TLS + 0x0c).unwrap(), first, "own event");

        // And the state beside it: not connected, never notified.
        write_request(&mut cpu, 103, &[]);
        cpu.npns_request(TLS, 9, Some(103)).unwrap();
        assert_eq!(cpu.mem.read_u32(TLS + 0x18).unwrap(), 0, "GetState result");
        assert_eq!(cpu.mem.read_u32(TLS + 0x20).unwrap(), 0, "not connected");
        write_request(&mut cpu, 106, &[]);
        cpu.npns_request(TLS, 9, Some(106)).unwrap();
        assert_eq!(
            cpu.mem.read_u32(TLS + 0x18).unwrap(),
            0,
            "GetLastNotifiedTime result"
        );
        assert_eq!(cpu.mem.read_u64(TLS + 0x20).unwrap(), 0, "never notified");
    }

    #[test]
    fn nfp_lists_no_devices_and_reports_its_state() {
        let mut cpu = request(false, 2, &[]);
        cpu.register_service_handle(9, "nfp:system");
        cpu.nfp_request(TLS, 9, Some(2)).unwrap();
        assert_eq!(
            cpu.mem.read_u32(TLS + 0x18).unwrap(),
            0,
            "ListDevices result"
        );
        assert_eq!(cpu.mem.read_u32(TLS + 0x20).unwrap(), 0, "no devices");

        write_request(&mut cpu, 19, &[]);
        cpu.nfp_request(TLS, 9, Some(19)).unwrap();
        assert_eq!(cpu.mem.read_u32(TLS + 0x20).unwrap(), 0, "not initialized");
        write_request(&mut cpu, 0, &[]);
        cpu.nfp_request(TLS, 9, Some(0)).unwrap();
        write_request(&mut cpu, 19, &[]);
        cpu.nfp_request(TLS, 9, Some(19)).unwrap();
        assert_eq!(cpu.mem.read_u32(TLS + 0x20).unwrap(), 1, "initialized");

        write_request(&mut cpu, 21, &[]);
        cpu.nfp_request(TLS, 9, Some(21)).unwrap();
        assert_eq!(
            cpu.mem.read_u32(TLS + 0x18).unwrap(),
            0x8073,
            "GetNpadId: no device to name"
        );
    }

    #[test]
    fn nfp_user_hands_out_an_iuser_with_no_devices() {
        let mut cpu = request(false, 0, &[]);
        cpu.register_service_handle(9, "nfp:user");
        cpu.nfp_request(TLS, 9, Some(0)).unwrap();
        assert_eq!(
            cpu.mem.read_u32(TLS + 0x18).unwrap(),
            0,
            "CreateUserInterface result"
        );
        assert!(
            cpu.service_handles.values().any(|name| name == "nfp:iuser"),
            "an IUser session"
        );

        cpu.register_service_handle(10, "nfp:iuser");
        write_request(&mut cpu, 19, &[]);
        cpu.nfp_request(TLS, 10, Some(19)).unwrap();
        assert_eq!(cpu.mem.read_u32(TLS + 0x20).unwrap(), 0, "not initialized");
        write_request(&mut cpu, 0, &[]);
        cpu.nfp_request(TLS, 10, Some(0)).unwrap();
        write_request(&mut cpu, 19, &[]);
        cpu.nfp_request(TLS, 10, Some(19)).unwrap();
        assert_eq!(cpu.mem.read_u32(TLS + 0x20).unwrap(), 1, "initialized");
        assert!(!cpu.nfp_initialized, "nfp:sys keeps its own state");

        write_request(&mut cpu, 2, &[]);
        cpu.nfp_request(TLS, 10, Some(2)).unwrap();
        assert_eq!(
            cpu.mem.read_u32(TLS + 0x18).unwrap(),
            0,
            "ListDevices result"
        );
        assert_eq!(cpu.mem.read_u32(TLS + 0x20).unwrap(), 0, "no devices");
    }

    #[test]
    fn nfp_user_device_commands_find_no_device() {
        /// `nfp` module 115, description 64.
        const DEVICE_NOT_FOUND: u32 = 115 | (64 << 9);
        let mut cpu = request(false, 0, &[]);
        cpu.register_service_handle(10, "nfp:iuser");
        // GetNpadId, AttachActivateEvent, AttachDeactivateEvent, GetDeviceState, StartDetection.
        for cmd in [21, 17, 18, 20, 3] {
            write_request(&mut cpu, cmd, &0u64.to_le_bytes());
            cpu.nfp_request(TLS, 10, Some(cmd)).unwrap();
            assert_eq!(
                cpu.mem.read_u32(TLS + 0x18).unwrap(),
                DEVICE_NOT_FOUND,
                "command {cmd}"
            );
        }
        write_request(&mut cpu, 23, &[]);
        cpu.nfp_request(TLS, 10, Some(23)).unwrap();
        assert_eq!(
            cpu.mem.read_u32(TLS + 0x18).unwrap(),
            0,
            "availability event"
        );
    }

    #[test]
    fn npns_refuses_to_invent_a_notification() {
        let mut cpu = request(false, 3, &[]);
        cpu.register_service_handle(9, "npns:s");
        const UNKNOWN_COMMAND_ID: u32 = 10 | (221 << 9);
        cpu.npns_request(TLS, 9, Some(3)).unwrap();
        assert_eq!(cpu.mem.read_u32(TLS + 0x18).unwrap(), UNKNOWN_COMMAND_ID);
    }

    #[test]
    fn every_call_to_a_gap_is_counted_and_taken_once() {
        use crate::cpu::{Cpu, GapKind, ServiceGap};
        let mut cpu = Cpu::new();
        for _ in 0..3 {
            cpu.count_gap(GapKind::Stub, "am:IApplicationFunctions", Some(40));
        }
        cpu.count_gap(GapKind::Ioctl, "/dev/nvhost-gpu", Some(0x1b));
        assert_eq!(
            cpu.take_service_gaps(),
            vec![
                ServiceGap {
                    kind: GapKind::Stub,
                    name: "am:IApplicationFunctions".to_owned(),
                    command: Some(40),
                    calls: 3,
                },
                ServiceGap {
                    kind: GapKind::Ioctl,
                    name: "/dev/nvhost-gpu".to_owned(),
                    command: Some(0x1b),
                    calls: 1,
                },
            ]
        );
        assert!(cpu.take_service_gaps().is_empty(), "taken, not read");
    }

    #[test]
    fn failed_ioctls_are_counted_by_node_request_and_error() {
        let mut cpu = crate::cpu::Cpu::new();
        for _ in 0..3 {
            cpu.count_nv_error("/dev/nvhost-as-gpu", 0xC038_4106, 4);
        }
        cpu.count_nv_error("/dev/nvmap", 0xC008_0103, 4);
        assert_eq!(
            cpu.take_nv_errors(),
            vec![
                ("/dev/nvhost-as-gpu".to_owned(), 0xC038_4106, 4, 3),
                ("/dev/nvmap".to_owned(), 0xC008_0103, 4, 1),
            ]
        );
        assert!(cpu.take_nv_errors().is_empty(), "taken, not read");
    }

    #[test]
    fn gaps_past_the_cap_go_uncounted() {
        use crate::cpu::{Cpu, GapKind};
        let mut cpu = Cpu::new();
        for command in 0..super::GAP_CAP as u32 + 5 {
            cpu.count_gap(GapKind::Refused, "svc", Some(command));
        }
        assert_eq!(cpu.take_service_gaps().len(), super::GAP_CAP);
    }
}
