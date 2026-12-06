//! nvdrv: the Horizon service in front of the GPU. Device nodes are driven by
//! Linux-style ioctls with one in/out argument struct, laid out as in libnx's
//! `nvidia/ioctl` sources.

use crate::gpu::multimedia::{Engine, Submitted, Video};
use crate::gpu::syncpt::{NvFence, EVENT_COUNT};
use crate::gpu::vmm::{
    BIG_REGION_END, FLAG_FIXED_OFFSET, FLAG_REMAP_SUB_RANGE, SMALL_PAGE_SIZE, SMALL_REGION_BASE,
    SMALL_REGION_END,
};
use crate::gpu::Gpu;
use crate::mem::{AddressSpace as GuestMemory, Memory};
use crate::Result;
use std::collections::HashMap;

/// `NvError` values the driver returns in the ioctl reply.
pub const NV_OK: u32 = 0;
pub const NV_NOT_IMPLEMENTED: u32 = 1;
pub const NV_NOT_SUPPORTED: u32 = 2;
pub const NV_BAD_PARAMETER: u32 = 4;
pub const NV_INSUFFICIENT_MEMORY: u32 = 6;
pub const NV_INVALID_STATE: u32 = 8;
pub const NV_CONFIG_VAR_NOT_FOUND: u32 = 0x30006;

/// `NVGPU_ZBC_TYPE_*`. `INVALID` asks a query for the table size only.
const ZBC_TYPE_INVALID: u32 = 0;
const ZBC_TYPE_COLOR: u32 = 1;
const ZBC_TYPE_DEPTH: u32 = 2;

/// The GM20B's shader units, as `GetCharacteristics` reports them.
const GPU_NUM_GPC: u32 = 1;
const GPU_TPC_PER_GPC: u32 = 2;

/// ioctl type bytes.
const TYPE_NVHOST: u32 = 0x00;
const TYPE_NVMAP: u32 = 0x01;
const TYPE_AS_GPU: u32 = 0x41;
const TYPE_CTRL_GPU: u32 = 0x47;
const TYPE_CHANNEL: u32 = 0x48;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NvFile {
    NvMap,
    NvHostCtrl,
    NvHostCtrlGpu,
    /// `/dev/nvhost-as-gpu`, owning one GPU address space.
    AddressSpace {
        as_id: u32,
    },
    /// `/dev/nvhost-gpu`, owning one channel.
    Channel {
        channel_id: u32,
    },
    /// `/dev/nvhost-nvdec` or `/dev/nvhost-vic`.
    Multimedia {
        engine: Engine,
        channel_id: u32,
    },
    Unsupported {
        path: String,
    },
}

/// Slots per zero-bandwidth-clear table (`GK20A_ZBC_TABLE_SIZE`).
pub const ZBC_TABLE_SIZE: usize = 16;

/// One zero-bandwidth-clear table entry. Rendering ignores it; it is kept so
/// `ZbcQueryTable` can read it back.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ZbcEntry {
    pub color_ds: [u32; 4],
    pub color_l2: [u32; 4],
    pub depth: u32,
    /// Registration count, reported by `ZbcQueryTable`.
    pub ref_cnt: u32,
    pub format: u32,
}

/// One ZBC table, filled from the bottom; entries are never removed.
#[derive(Debug, Default)]
pub struct ZbcTable {
    entries: [ZbcEntry; ZBC_TABLE_SIZE],
    used: usize,
}

impl ZbcTable {
    /// Register `entry`, or reference the slot already holding it. False when full.
    fn add(&mut self, entry: ZbcEntry) -> bool {
        let same = |a: &ZbcEntry| {
            a.color_ds == entry.color_ds
                && a.color_l2 == entry.color_l2
                && a.depth == entry.depth
                && a.format == entry.format
        };
        if let Some(index) = self.entries[..self.used].iter().position(same) {
            self.entries[index].ref_cnt += 1;
            return true;
        }
        let Some(slot) = self.entries.get_mut(self.used) else {
            return false;
        };
        *slot = ZbcEntry {
            ref_cnt: 1,
            ..entry
        };
        self.used += 1;
        true
    }

    pub fn get(&self, index: usize) -> Option<&ZbcEntry> {
        self.entries.get(index)
    }

    pub fn used(&self) -> usize {
        self.used
    }
}

/// How long a call that cannot answer yet waits before it is asked again; a wait for a
/// syncpoint counts its time out in these.
pub const ASK_AGAIN_NS: i64 = 1_000_000;

/// Where a wait for a fence stands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Wait {
    Reached,
    /// No work handed out will raise the syncpoint that far, so nothing will.
    Unreserved,
    TimedOut,
    /// Work handed out will reach it: ask again.
    Waiting,
}

#[derive(Debug)]
pub struct NvDrv {
    pub gpu: Gpu,
    /// Open files by fd, each with the process that opened it.
    files: HashMap<u32, (u64, NvFile)>,
    next_fd: u32,
    pub transfer_mem_size: u32,
    /// The applet from `SetAruid`; recorded only.
    pub applet_resource_user_id: u64,
    pub initialized: bool,
    /// The color and depth ZBC tables of `/dev/nvhost-ctrl-gpu`.
    pub zbc_color: ZbcTable,
    pub zbc_depth: ZbcTable,
    pub video: Video,
    /// Set by an ioctl that cannot answer yet, to be asked again; see [`Gpu::submit`].
    pub ask_again: bool,
    /// How long each fence waited for has been waited for, in [`ASK_AGAIN_NS`] steps.
    waited: HashMap<NvFence, u32>,
    /// The kernel event `nvQueryEvent` gave for each `/dev/nvhost-ctrl` event slot.
    event_handles: [Option<u64>; EVENT_COUNT],
    /// Slots `EventWaitAsync` left waiting for their fence, whose kernel events are cleared
    /// until it passes.
    waiting_slots: Vec<usize>,
    /// Kernel events of slots just left waiting, for the caller to clear.
    to_clear: Vec<u64>,
}

impl Default for NvDrv {
    fn default() -> Self {
        NvDrv::new()
    }
}

impl NvDrv {
    pub fn new() -> NvDrv {
        NvDrv {
            gpu: Gpu::new(),
            ask_again: false,
            waited: HashMap::new(),
            event_handles: [None; EVENT_COUNT],
            waiting_slots: Vec::new(),
            to_clear: Vec::new(),
            files: HashMap::new(),
            next_fd: 1,
            transfer_mem_size: 0,
            applet_resource_user_id: 0,
            initialized: false,
            zbc_color: ZbcTable::default(),
            zbc_depth: ZbcTable::default(),
            video: Video::default(),
        }
    }

    pub fn file(&self, fd: u32) -> Option<&NvFile> {
        self.files.get(&fd).map(|(_, file)| file)
    }

    /// The device node `fd` was opened on, for diagnostics.
    pub fn device_name(&self, fd: u32) -> &str {
        match self.file(fd) {
            Some(NvFile::NvMap) => "/dev/nvmap",
            Some(NvFile::NvHostCtrl) => "/dev/nvhost-ctrl",
            Some(NvFile::NvHostCtrlGpu) => "/dev/nvhost-ctrl-gpu",
            Some(NvFile::AddressSpace { .. }) => "/dev/nvhost-as-gpu",
            Some(NvFile::Channel { .. }) => "/dev/nvhost-gpu",
            Some(NvFile::Multimedia { engine, .. }) => engine.node(),
            Some(NvFile::Unsupported { path }) => path,
            None => "(closed)",
        }
    }

    /// `nvOpen` from process `owner`. Returns `(fd, error)`.
    pub fn open(&mut self, owner: u64, path: &str) -> Result<(u32, u32)> {
        let file = match path {
            "/dev/nvmap" => NvFile::NvMap,
            "/dev/nvhost-ctrl" => NvFile::NvHostCtrl,
            "/dev/nvhost-ctrl-gpu" => NvFile::NvHostCtrlGpu,
            "/dev/nvhost-as-gpu" => NvFile::AddressSpace {
                as_id: self.gpu.create_address_space(),
            },
            "/dev/nvhost-gpu" => NvFile::Channel {
                channel_id: self.gpu.create_channel(owner)?,
            },
            other => match Engine::from_node(other) {
                Some(engine) => NvFile::Multimedia {
                    engine,
                    channel_id: self.video.open(engine, &mut self.gpu.host1x)?,
                },
                None => NvFile::Unsupported {
                    path: other.to_owned(),
                },
            },
        };
        let unsupported = matches!(file, NvFile::Unsupported { .. });
        let fd = self.next_fd;
        self.next_fd += 1;
        self.files.insert(fd, (owner, file));
        if crate::trace::enabled(crate::trace::Trace::Nv) {
            crate::traceln!(
                "[nv] open {} -> fd {}{}",
                path,
                fd,
                if unsupported { " (unsupported)" } else { "" }
            );
        }
        Ok((fd, if unsupported { NV_NOT_SUPPORTED } else { NV_OK }))
    }

    /// `nvClose` from process `owner`; another process's fd is not its to close.
    pub fn close(&mut self, owner: u64, fd: u32) -> u32 {
        if self
            .files
            .get(&fd)
            .is_none_or(|&(opener, _)| opener != owner)
        {
            return NV_BAD_PARAMETER;
        }
        match self.files.remove(&fd).map(|(_, file)| file) {
            Some(NvFile::AddressSpace { as_id }) => {
                self.gpu.close_address_space(as_id);
                NV_OK
            }
            Some(NvFile::Channel { channel_id }) => {
                self.gpu.close_channel(channel_id);
                NV_OK
            }
            Some(NvFile::Multimedia { channel_id, .. }) => {
                self.video.close(channel_id, &mut self.gpu.host1x);
                NV_OK
            }
            Some(_) => NV_OK,
            None => NV_BAD_PARAMETER,
        }
    }

    /// Close every file process `owner` left open, as its exit does.
    pub fn close_process(&mut self, owner: u64) {
        let fds: Vec<u32> = self
            .files
            .iter()
            .filter(|(_, (opener, _))| *opener == owner)
            .map(|(&fd, _)| fd)
            .collect();
        for fd in fds {
            self.close(owner, fd);
        }
    }

    /// `nvIoctl` / `nvIoctl2` / `nvIoctl3`. `data` is the argument struct (plus trailing
    /// records for video `SUBMIT`), `inline_in` is `nvIoctl2`'s extra input and
    /// `inline_out` receives `nvIoctl3`'s extra output, which `nnSdk` reads payloads from.
    pub fn ioctl(
        &mut self,
        owner: u64,
        mem: &GuestMemory,
        fd: u32,
        request: u32,
        data: &mut [u8],
        inline_in: &[u8],
        inline_out: &mut Vec<u8>,
    ) -> Result<u32> {
        let ioc_type = (request >> 8) & 0xFF;
        let nr = request & 0xFF;
        let file = match self.files.get(&fd) {
            Some((opener, file)) if *opener == owner => file.clone(),
            _ => return Ok(NV_BAD_PARAMETER),
        };
        if crate::trace::enabled(crate::trace::Trace::Nv) {
            crate::traceln!(
                "[nv] ioctl fd={} {:?} type={:#04x} nr={:#04x} size={} ({} bytes in)",
                fd,
                file,
                ioc_type,
                nr,
                (request >> 16) & 0x3FFF,
                data.len()
            );
        }
        let outcome = match (&file, ioc_type) {
            (NvFile::NvMap, TYPE_NVMAP) => self.nvmap_ioctl(nr, data),
            (NvFile::NvHostCtrl, TYPE_NVHOST) => self.nvhost_ctrl_ioctl(nr, data),
            (NvFile::NvHostCtrlGpu, TYPE_CTRL_GPU) => self.ctrl_gpu_ioctl(nr, data, inline_out),
            (NvFile::AddressSpace { as_id }, TYPE_AS_GPU) => self.as_gpu_ioctl(*as_id, nr, data),
            (NvFile::Channel { channel_id }, _) => {
                self.channel_ioctl(mem, *channel_id, ioc_type, nr, data, inline_in)
            }
            (NvFile::Multimedia { channel_id, .. }, _) => {
                self.multimedia_ioctl(mem, *channel_id, ioc_type, nr, data)
            }
            (NvFile::Unsupported { .. }, _) => Ok(NV_NOT_SUPPORTED),
            _ => Ok(NV_NOT_IMPLEMENTED),
        };
        // Failed ioctls are always traced; missing handlers are reported by `Cpu::nvdrv_request`.
        match &outcome {
            Ok(code)
                if !matches!(
                    *code,
                    NV_OK | NV_NOT_IMPLEMENTED | NV_NOT_SUPPORTED | NV_CONFIG_VAR_NOT_FOUND
                ) =>
            {
                crate::traceln!(
                    "[nv] FAILED {file:?} type={ioc_type:#04x} nr={nr:#04x} -> {code:#x}"
                )
            }
            Err(error) => {
                crate::traceln!("[nv] ERROR {file:?} type={ioc_type:#04x} nr={nr:#04x}: {error}")
            }
            _ => {}
        }
        outcome
    }

    /// `nvQueryEvent`. Work retires synchronously, so the event is always signalled.
    pub fn query_event(&mut self, fd: u32, event_id: u32) -> u32 {
        if self.files.contains_key(&fd) {
            let _ = self.gpu.host1x.register_event(event_id.min(63));
            NV_OK
        } else {
            NV_BAD_PARAMETER
        }
    }

    /// Remember the kernel event `nvQueryEvent` made for `event_id` on a `/dev/nvhost-ctrl`
    /// fd, so the slot can signal it once a fence it waits for passes.
    pub fn set_event_handle(&mut self, fd: u32, event_id: u32, handle: u64) {
        if matches!(self.file(fd), Some(NvFile::NvHostCtrl)) {
            self.event_handles[event_id.min(63) as usize] = Some(handle);
        }
    }

    /// Kernel events of slots just left waiting for a fence, which must read unsignalled.
    pub fn take_events_to_clear(&mut self) -> Vec<u64> {
        std::mem::take(&mut self.to_clear)
    }

    /// Kernel events of the waiting slots whose fences have passed, now signalled.
    pub fn take_reached_events(&mut self) -> Vec<u64> {
        if self.waiting_slots.is_empty() {
            return Vec::new();
        }
        let host1x = &mut self.gpu.host1x;
        let mut reached = Vec::new();
        self.waiting_slots.retain(|&slot| {
            let fence = host1x.events[slot].fence;
            let passed = host1x.is_expired(fence.id, fence.value).unwrap_or(true);
            if passed {
                host1x.events[slot].signalled = true;
                reached.extend(self.event_handles[slot]);
            }
            !passed
        });
        reached
    }

    /// Whether any of `handles` is the kernel event of a slot still waiting for its fence.
    pub fn waits_on_gpu(&self, handles: &[u64]) -> bool {
        self.waiting_slots
            .iter()
            .any(|&slot| self.event_handles[slot].is_some_and(|h| handles.contains(&h)))
    }

    /// Where a wait of at most `timeout_ms` (`u32::MAX`: no limit) for `fence` stands, asking
    /// for the call again while work handed out has yet to reach it.
    fn wait_for(&mut self, fence: NvFence, timeout_ms: u32) -> Result<Wait> {
        let host1x = &self.gpu.host1x;
        if host1x.is_expired(fence.id, fence.value)? {
            self.waited.remove(&fence);
            return Ok(Wait::Reached);
        }
        if !host1x.is_outstanding(fence.id, fence.value)? {
            self.waited.remove(&fence);
            return Ok(Wait::Unreserved);
        }
        let waited = self.waited.entry(fence).or_insert(0);
        let step_ms = (ASK_AGAIN_NS / 1_000_000) as u32;
        if timeout_ms != u32::MAX && *waited >= timeout_ms {
            self.waited.remove(&fence);
            return Ok(Wait::TimedOut);
        }
        *waited = waited.saturating_add(step_ms);
        self.ask_again = true;
        Ok(Wait::Waiting)
    }

    // -- /dev/nvmap ------------------------------------------------------

    fn nvmap_ioctl(&mut self, nr: u32, data: &mut [u8]) -> Result<u32> {
        match nr {
            // Create { in u32 size; out u32 handle; }
            0x01 => {
                let size = read_u32(data, 0);
                let handle = self.gpu.nvmap.create(size);
                write_u32(data, 4, handle);
                Ok(NV_OK)
            }
            // FromId { in u32 id; out u32 handle; }
            0x03 => match self.gpu.nvmap.from_id(read_u32(data, 0)) {
                Some(handle) => {
                    write_u32(data, 4, handle);
                    Ok(NV_OK)
                }
                None => Ok(NV_BAD_PARAMETER),
            },
            // Alloc { handle, heapmask, flags, align, u8 kind, pad[7], u64 addr }
            0x04 => {
                let handle = read_u32(data, 0);
                let heap_mask = read_u32(data, 4);
                let flags = read_u32(data, 8);
                let align = read_u32(data, 0x0C);
                let kind = data.get(0x10).copied().unwrap_or(0);
                let addr = read_u64(data, 0x18);
                if crate::trace::enabled(crate::trace::Trace::Nv) {
                    let was = self
                        .gpu
                        .nvmap
                        .get(handle)
                        .map(|h| (h.cpu_addr, h.allocated));
                    crate::traceln!(
                        "[nv] nvmap alloc handle={handle} addr={:#x} (was {was:x?})",
                        addr
                    );
                }
                self.gpu
                    .nvmap
                    .alloc(handle, heap_mask, flags, align, kind, addr)?;
                Ok(NV_OK)
            }
            // Free { in handle; pad; out u64 refcount; out u32 size; out u32 flags }
            0x05 => {
                let handle = read_u32(data, 0);
                match self.gpu.nvmap.free(handle) {
                    Some(h) => {
                        if h.refcount == 0 {
                            self.gpu.forget_buffer(h.id);
                        }
                        write_u64(data, 8, h.refcount as u64);
                        write_u32(data, 0x10, h.size);
                        write_u32(data, 0x14, if h.refcount > 0 { 1 } else { 0 });
                        Ok(NV_OK)
                    }
                    None => Ok(NV_BAD_PARAMETER),
                }
            }
            // Param { in handle; in param; out result }
            0x09 => {
                let handle = read_u32(data, 0);
                let param = read_u32(data, 4);
                match self.gpu.nvmap.param(handle, param) {
                    Ok(value) => {
                        write_u32(data, 8, value);
                        Ok(NV_OK)
                    }
                    Err(_) => Ok(NV_BAD_PARAMETER),
                }
            }
            // GetId { out id; in handle }
            0x0E => {
                let handle = read_u32(data, 4);
                match self.gpu.nvmap.get(handle) {
                    Some(h) => {
                        write_u32(data, 0, h.id);
                        Ok(NV_OK)
                    }
                    None => Ok(NV_BAD_PARAMETER),
                }
            }
            _ => Ok(NV_NOT_IMPLEMENTED),
        }
    }

    // -- /dev/nvhost-ctrl ------------------------------------------------

    fn nvhost_ctrl_ioctl(&mut self, nr: u32, data: &mut [u8]) -> Result<u32> {
        match nr {
            // SyncptRead { in id; out value }
            0x14 => {
                let value = self.gpu.host1x.read(read_u32(data, 0))?;
                write_u32(data, 4, value);
                Ok(NV_OK)
            }
            // SyncptIncr { in id }
            0x15 => {
                self.gpu.host1x.increment(read_u32(data, 0))?;
                Ok(NV_OK)
            }
            // SyncptWait / SyncptWaitEx { in id, threshold, timeout_ms }: waits while work
            // handed out has yet to reach the threshold; nothing else can advance it.
            0x16 | 0x19 => {
                let fence = NvFence {
                    id: read_u32(data, 0),
                    value: read_u32(data, 4),
                };
                match self.wait_for(fence, read_u32(data, 8))? {
                    Wait::Reached | Wait::Waiting => Ok(NV_OK),
                    Wait::Unreserved | Wait::TimedOut => Ok(NV_INVALID_STATE),
                }
            }
            // SyncptReadMax { in id; out value }
            0x1A => {
                let value = self.gpu.host1x.read_max(read_u32(data, 0))?;
                write_u32(data, 4, value);
                Ok(NV_OK)
            }
            // EventSignal { in u32 event_id }: force a slot signalled.
            0x1C => {
                let slot = read_u32(data, 0) as usize;
                match self.gpu.host1x.events.get_mut(slot) {
                    Some(event) => {
                        event.signalled = true;
                        Ok(NV_OK)
                    }
                    None => Ok(NV_BAD_PARAMETER),
                }
            }
            // EventRegister / EventUnregister { in event_id }
            0x1F => {
                self.gpu.host1x.register_event(read_u32(data, 0).min(63))?;
                Ok(NV_OK)
            }
            0x20 => {
                self.gpu
                    .host1x
                    .unregister_event(read_u32(data, 0).min(63))?;
                Ok(NV_OK)
            }
            // EventWait { in syncpt_id, threshold, timeout; inout value }: waits while work
            // handed out has yet to reach the threshold.
            0x1D => {
                let id = read_u32(data, 0);
                let threshold = read_u32(data, 4);
                let fence = NvFence {
                    id,
                    value: threshold,
                };
                match self.wait_for(fence, read_u32(data, 8))? {
                    Wait::Waiting => return Ok(NV_OK),
                    Wait::TimedOut => return Ok(NV_INVALID_STATE),
                    Wait::Reached | Wait::Unreserved => {}
                }
                let slot = read_u32(data, 0x0C);
                if let Some(event) = self.gpu.host1x.events.get_mut(slot.min(63) as usize) {
                    event.fence = NvFence {
                        id,
                        value: threshold,
                    };
                    event.signalled = true;
                }
                write_u32(data, 0x0C, slot);
                Ok(NV_OK)
            }
            // GetConfig { in char domain[0x41], key[0x41]; out char value[0x101] }.
            // Always `ConfigVarNotFound`: any success is read as "this override is set".
            0x1B => {
                if crate::trace::enabled(crate::trace::Trace::Nv) {
                    crate::traceln!(
                        "[nv] GetConfig {}!{} -> refused (production mode)",
                        ascii_field(data, 0, 0x41),
                        ascii_field(data, 0x41, 0x41)
                    );
                }
                Ok(NV_CONFIG_VAR_NOT_FOUND)
            }
            // EventWaitAsync { in syncpt_id, threshold, timeout, event_id }: the slot is
            // signalled once the fence passes, at once when it has or nothing will raise it.
            0x1E => {
                let fence = NvFence {
                    id: read_u32(data, 0),
                    value: read_u32(data, 4),
                };
                let slot = read_u32(data, 0x0C) as usize;
                if slot >= EVENT_COUNT {
                    return Ok(NV_BAD_PARAMETER);
                }
                // A slot no kernel event is known for is signalled at once, as nothing could
                // wake a wait on it later.
                let waits = self.event_handles[slot].is_some()
                    && self.gpu.host1x.is_outstanding(fence.id, fence.value)?;
                let event = &mut self.gpu.host1x.events[slot];
                event.fence = fence;
                event.signalled = !waits;
                if waits && !self.waiting_slots.contains(&slot) {
                    self.waiting_slots.push(slot);
                    self.to_clear.extend(self.event_handles[slot]);
                }
                Ok(NV_OK)
            }
            _ => Ok(NV_NOT_IMPLEMENTED),
        }
    }

    // -- /dev/nvhost-ctrl-gpu --------------------------------------------

    fn ctrl_gpu_ioctl(
        &mut self,
        nr: u32,
        data: &mut [u8],
        inline_out: &mut Vec<u8>,
    ) -> Result<u32> {
        match nr {
            // ZCullGetCtxSize { out u32 }
            0x01 => {
                write_u32(data, 0, 0x1000);
                Ok(NV_OK)
            }
            // ZCullGetInfo { out nvioctl_zcull_info }
            0x02 => {
                for (i, value) in [
                    0x20u32, 0x20, 0x400, 0x800, 0x20, 0x20, 0xC0, 0x20, 0x40, 0x10,
                ]
                .iter()
                .enumerate()
                {
                    write_u32(data, i * 4, *value);
                }
                Ok(NV_OK)
            }
            // ZbcSetTable { in u32 color_ds[4], color_l2[4], depth, format, type }.
            0x03 => {
                let entry = ZbcEntry {
                    color_ds: [0, 1, 2, 3].map(|i| read_u32(data, i * 4)),
                    color_l2: [0, 1, 2, 3].map(|i| read_u32(data, 0x10 + i * 4)),
                    depth: read_u32(data, 0x20),
                    ref_cnt: 0,
                    format: read_u32(data, 0x24),
                };
                let table = match read_u32(data, 0x28) {
                    ZBC_TYPE_COLOR => &mut self.zbc_color,
                    ZBC_TYPE_DEPTH => &mut self.zbc_depth,
                    _ => return Ok(NV_BAD_PARAMETER),
                };
                if table.add(entry) {
                    Ok(NV_OK)
                } else {
                    Ok(NV_INSUFFICIENT_MEMORY)
                }
            }
            // ZbcQueryTable { inout nvioctl_zbc_entry }: `type` selects a table, the trailing
            // field carries the index in and the size out. Type 0 asks for the size only.
            0x04 => {
                let index = read_u32(data, 0x30) as usize;
                let table = match read_u32(data, 0x2C) {
                    ZBC_TYPE_INVALID => {
                        write_u32(data, 0x30, ZBC_TABLE_SIZE as u32);
                        return Ok(NV_OK);
                    }
                    ZBC_TYPE_COLOR => &self.zbc_color,
                    ZBC_TYPE_DEPTH => &self.zbc_depth,
                    _ => return Ok(NV_BAD_PARAMETER),
                };
                let Some(entry) = table.get(index) else {
                    return Ok(NV_BAD_PARAMETER);
                };
                for (i, value) in entry.color_ds.iter().enumerate() {
                    write_u32(data, i * 4, *value);
                }
                for (i, value) in entry.color_l2.iter().enumerate() {
                    write_u32(data, 0x10 + i * 4, *value);
                }
                write_u32(data, 0x20, entry.depth);
                write_u32(data, 0x24, entry.ref_cnt);
                write_u32(data, 0x28, entry.format);
                write_u32(data, 0x30, ZBC_TABLE_SIZE as u32);
                Ok(NV_OK)
            }
            // GetCharacteristics { in u64 buf_size, buf_addr; out gc }, written both inline
            // and to the inline output.
            0x05 => {
                write_u64(data, 0, GPU_CHARACTERISTICS.len() as u64);
                for (i, byte) in GPU_CHARACTERISTICS.iter().enumerate() {
                    if let Some(slot) = data.get_mut(0x10 + i) {
                        *slot = *byte;
                    }
                }
                inline_out.clear();
                inline_out.extend_from_slice(&GPU_CHARACTERISTICS);
                Ok(NV_OK)
            }
            // GetTpcMasks { in bufsize, pad, bufaddr; out u8[8] }, same two destinations.
            0x06 => {
                let mask = (1u32 << GPU_TPC_PER_GPC) - 1; // the TPCs present in GPC 0
                write_u32(data, 0x10, mask);
                write_u32(data, 0x14, 0);
                inline_out.clear();
                inline_out.extend_from_slice(&mask.to_le_bytes());
                inline_out.extend_from_slice(&0u32.to_le_bytes());
                Ok(NV_OK)
            }
            // ZbcGetActiveSlotMask { out slot, mask }
            0x14 => {
                write_u32(data, 0, 0x07);
                write_u32(data, 4, 0x01);
                Ok(NV_OK)
            }
            // GetGpuTime { out u64 timestamp, u64 reserved }
            0x1C => {
                write_u64(data, 0, self.gpu.stats().submissions * 1_000_000);
                write_u64(data, 8, 0);
                Ok(NV_OK)
            }
            // VsmsMapping { in u64 vsms_map_buf_addr }: upstream's `nvgpu_gpu_vsms_mapping_args`,
            // one `{ u8 gpc_index, u8 tpc_index }` entry per TPC in the out-of-line buffer.
            0x13 => {
                inline_out.clear();
                for gpc in 0..GPU_NUM_GPC {
                    for tpc in 0..GPU_TPC_PER_GPC {
                        inline_out.push(gpc as u8);
                        inline_out.push(tpc as u8);
                    }
                }
                Ok(NV_OK)
            }
            _ => Ok(NV_NOT_IMPLEMENTED),
        }
    }

    // -- /dev/nvhost-as-gpu ----------------------------------------------

    fn as_gpu_ioctl(&mut self, as_id: u32, nr: u32, data: &mut [u8]) -> Result<u32> {
        // FreeSpace, UnmapBuffer, MapBufferEx and Remap wait for a parked submission, which
        // the hardware would have run before they came.
        if matches!(nr, 0x03 | 0x05 | 0x06 | 0x14) && self.gpu.parked_in(as_id) {
            self.ask_again = true;
            return Ok(NV_OK);
        }
        match nr {
            // BindChannel { in u32 fd }
            0x01 => {
                let channel_fd = read_u32(data, 0);
                match self.file(channel_fd) {
                    Some(NvFile::Channel { channel_id }) => {
                        let channel_id = *channel_id;
                        self.gpu.bind_channel(channel_id, as_id)?;
                        Ok(NV_OK)
                    }
                    _ => Ok(NV_BAD_PARAMETER),
                }
            }
            // AllocSpace { in pages, page_size, flags; pad; inout u64 offset }
            0x02 => {
                let pages = read_u32(data, 0);
                let page_size = read_u32(data, 4);
                let flags = read_u32(data, 8);
                let requested = read_u64(data, 0x10);
                let offset = self
                    .gpu
                    .address_space_mut(as_id)?
                    .alloc_space(pages, page_size, flags, requested)?;
                write_u64(data, 0x10, offset);
                Ok(NV_OK)
            }
            // FreeSpace { in u64 offset; in pages, page_size }
            0x03 => {
                let offset = read_u64(data, 0);
                let pages = read_u32(data, 8);
                let page_size = read_u32(data, 0x0C);
                self.gpu
                    .address_space_mut(as_id)?
                    .free_space(offset, pages, page_size)?;
                Ok(NV_OK)
            }
            // UnmapBuffer { in u64 offset }
            0x05 => {
                let offset = read_u64(data, 0);
                self.gpu.address_space_mut(as_id)?.unmap(offset)?;
                Ok(NV_OK)
            }
            // MapBufferEx { flags, kind, nvmap_handle, page_size,
            //               u64 buffer_offset, mapping_size; inout u64 offset }
            0x06 => {
                let flags = read_u32(data, 0);
                let kind = read_u32(data, 4);
                let nvmap_handle = read_u32(data, 8);
                let page_size = read_u32(data, 0x0C);
                let buffer_offset = read_u64(data, 0x10);
                let mapping_size = read_u64(data, 0x18);
                let requested = read_u64(data, 0x20);

                // The remap form names an existing mapping with handle 0; handle it before the lookup.
                if flags & FLAG_REMAP_SUB_RANGE != 0 {
                    let gpu_va = requested.wrapping_add(buffer_offset);
                    let kind = (kind != u32::MAX).then_some(kind as u8);
                    let space = self.gpu.address_space_mut(as_id)?;
                    return if space.remap(gpu_va, mapping_size, kind) {
                        write_u64(data, 0x20, gpu_va);
                        Ok(NV_OK)
                    } else {
                        if crate::trace::enabled(crate::trace::Trace::Nv) {
                            crate::traceln!(
                                "[nv] remap refused: {gpu_va:#x}+{mapping_size:#x} (offset \
                                 {requested:#x} + {buffer_offset:#x}) is not fully mapped"
                            );
                        }
                        Ok(NV_BAD_PARAMETER)
                    };
                }
                let handle = match self.gpu.nvmap.get(nvmap_handle) {
                    Some(h) if h.allocated => *h,
                    Some(_) => return Ok(NV_INVALID_STATE),
                    None => {
                        if crate::trace::enabled(crate::trace::Trace::Nv) {
                            crate::traceln!(
                                "[nv] map refused: nvmap handle {nvmap_handle:#x} does not \
                                 exist (flags {flags:#x}, offset {requested:#x})"
                            );
                        }
                        return Ok(NV_BAD_PARAMETER);
                    }
                };
                let size = if mapping_size != 0 {
                    mapping_size
                } else {
                    handle.size as u64
                };
                let kind = if kind == u32::MAX {
                    handle.kind
                } else {
                    kind as u8
                };
                let page_size = if page_size == 0 {
                    SMALL_PAGE_SIZE
                } else {
                    page_size as u64
                };
                let cpu_addr = handle.cpu_addr.wrapping_add(buffer_offset);
                let offset = self.gpu.address_space_mut(as_id)?.map(
                    cpu_addr,
                    size,
                    nvmap_handle,
                    kind,
                    page_size,
                    flags,
                    requested,
                )?;
                if crate::trace::enabled(crate::trace::Trace::Nv) {
                    crate::traceln!(
                        "[nv] map handle={nvmap_handle} cpu={:#x}+{buffer_offset:#x} size={size:#x} -> gpu_va={offset:#x} (obj cpu={:#x} size={:#x})",
                        cpu_addr, handle.cpu_addr, handle.size
                    );
                }
                write_u32(data, 0x0C, page_size as u32);
                write_u64(data, 0x20, offset);
                Ok(NV_OK)
            }
            // GetVARegions { u64 not_used; inout bufsize; pad; out regions[2] }
            0x08 => {
                write_u32(data, 8, 2 * 24);
                let regions = [
                    (
                        SMALL_REGION_BASE,
                        SMALL_PAGE_SIZE,
                        (SMALL_REGION_END - SMALL_REGION_BASE) / SMALL_PAGE_SIZE,
                    ),
                    (
                        SMALL_REGION_END,
                        self.gpu.address_space(as_id)?.big_page_size,
                        (BIG_REGION_END - SMALL_REGION_END)
                            / self.gpu.address_space(as_id)?.big_page_size.max(1),
                    ),
                ];
                for (i, (offset, page_size, pages)) in regions.iter().enumerate() {
                    let at = 0x10 + i * 24;
                    write_u64(data, at, *offset);
                    write_u32(data, at + 8, *page_size as u32);
                    write_u32(data, at + 12, 0);
                    write_u64(data, at + 16, *pages);
                }
                Ok(NV_OK)
            }
            // InitializeEx { flags, as_fd, big_page_size, reserved, unk0..2 }
            0x09 => {
                let big_page_size = read_u32(data, 8);
                if big_page_size != 0 {
                    self.gpu.address_space_mut(as_id)?.big_page_size = big_page_size as u64;
                }
                Ok(NV_OK)
            }
            // Remap { u16 flags, kind; u32 nvmap_handle, map_offset, gpu_offset, pages }[],
            // in big pages, at explicit GPU VAs. A zero handle leaves the range unmapped.
            0x14 => {
                const OP_SIZE: usize = 0x14;
                if data.len() < OP_SIZE || !data.len().is_multiple_of(OP_SIZE) {
                    return Ok(NV_BAD_PARAMETER);
                }
                let trace = crate::trace::enabled(crate::trace::Trace::Nv);
                for at in (0..data.len()).step_by(OP_SIZE) {
                    let kind = read_u16(data, at + 2);
                    let nvmap_handle = read_u32(data, at + 4);
                    let map_offset = u64::from(read_u32(data, at + 8)) << 16;
                    let gpu_va = u64::from(read_u32(data, at + 0x0C)) << 16;
                    let size = u64::from(read_u32(data, at + 0x10)) << 16;
                    if size == 0 {
                        return Ok(NV_BAD_PARAMETER);
                    }
                    if nvmap_handle == 0 {
                        self.gpu.address_space_mut(as_id)?.unmap_range(gpu_va, size);
                        continue;
                    }
                    let handle = match self.gpu.nvmap.get(nvmap_handle) {
                        Some(h) if h.allocated => *h,
                        Some(_) => return Ok(NV_INVALID_STATE),
                        None => return Ok(NV_BAD_PARAMETER),
                    };
                    let cpu_addr = handle.cpu_addr.wrapping_add(map_offset);
                    let space = self.gpu.address_space_mut(as_id)?;
                    let page_size = space.big_page_size;
                    space.unmap_range(gpu_va, size);
                    space.map(
                        cpu_addr,
                        size,
                        nvmap_handle,
                        kind as u8,
                        page_size,
                        FLAG_FIXED_OFFSET,
                        gpu_va,
                    )?;
                    if trace {
                        crate::traceln!(
                            "[nv] remap handle={nvmap_handle} cpu={cpu_addr:#x} \
                             size={size:#x} kind={kind:#x} -> gpu_va={gpu_va:#x}"
                        );
                    }
                }
                Ok(NV_OK)
            }
            _ => Ok(NV_NOT_IMPLEMENTED),
        }
    }

    /// `/dev/nvhost-nvdec` and `/dev/nvhost-vic`: shared host1x client channel ioctls.
    fn multimedia_ioctl(
        &mut self,
        mem: &Memory,
        channel_id: u32,
        ioc_type: u32,
        nr: u32,
        data: &mut [u8],
    ) -> Result<u32> {
        let Some((engine, syncpt)) = self.video.channel(channel_id).map(|c| (c.engine, c.syncpt))
        else {
            return Ok(NV_BAD_PARAMETER);
        };
        if crate::trace::enabled(crate::trace::Trace::Video) {
            crate::traceln!(
                "[video] {} ioctl type={ioc_type:#04x} nr={nr:#04x} ({} bytes)",
                engine.node(),
                data.len()
            );
        }
        match (ioc_type, nr) {
            // SetNvmapFd, and SetSubmitTimeout.
            (TYPE_CHANNEL, 0x01) | (TYPE_NVHOST, 0x07) => Ok(NV_OK),
            // Submit { cmdbufs, relocs, syncpt_incrs, fences; records... }
            (TYPE_NVHOST, 0x01) => {
                let submitted = self.video.submit(
                    channel_id,
                    data,
                    mem,
                    &self.gpu.nvmap,
                    &mut self.gpu.host1x,
                )?;
                Ok(match submitted {
                    Submitted::Done => NV_OK,
                    Submitted::Refused => NV_BAD_PARAMETER,
                    Submitted::Waiting => {
                        self.ask_again = true;
                        NV_OK
                    }
                })
            }
            // GetSyncpoint { in param; out value }
            (TYPE_NVHOST, 0x02) => {
                write_u32(data, 4, syncpt);
                Ok(NV_OK)
            }
            // GetWaitbase { in param; out value }: unused on this hardware.
            (TYPE_NVHOST, 0x03) => {
                write_u32(data, 4, 0);
                Ok(NV_OK)
            }
            // MapBuffer / UnmapBuffer { num_entries; reserved; attach; entries... }
            (TYPE_NVHOST, 0x09) => Ok(if self.video.map_buffer(data, &self.gpu.nvmap) {
                NV_OK
            } else {
                NV_BAD_PARAMETER
            }),
            (TYPE_NVHOST, 0x0A) => Ok(if self.video.unmap_buffer(data, &self.gpu.nvmap) {
                NV_OK
            } else {
                NV_BAD_PARAMETER
            }),
            _ => Ok(NV_NOT_IMPLEMENTED),
        }
    }

    // -- /dev/nvhost-gpu -------------------------------------------------

    fn channel_ioctl(
        &mut self,
        mem: &GuestMemory,
        channel_id: u32,
        ioc_type: u32,
        nr: u32,
        data: &mut [u8],
        inline_in: &[u8],
    ) -> Result<u32> {
        match (ioc_type, nr) {
            // SetNvmapFd / SetTimeout / ZCullBind / SetErrorNotifier / SetPriority /
            // SetUserData / SetTimeslice: accepted with no effect.
            (TYPE_CHANNEL, 0x01)
            | (TYPE_CHANNEL, 0x03)
            | (TYPE_CHANNEL, 0x0B)
            | (TYPE_CHANNEL, 0x0C)
            | (TYPE_CHANNEL, 0x0D)
            | (TYPE_CHANNEL, 0x1D)
            | (TYPE_CTRL_GPU, 0x14)
            | (TYPE_NVHOST, 0x07)
            | (TYPE_NVHOST, 0x08) => Ok(NV_OK),

            // SubmitGpfifo { u64 gpfifo; num_entries; flags; fence; entries[] }
            (TYPE_CHANNEL, 0x08) => {
                let num_entries = read_u32(data, 8);
                let mut entries = Vec::with_capacity(num_entries as usize);
                for i in 0..num_entries as usize {
                    entries.push(read_u64(data, 0x18 + i * 8));
                }
                match self.gpu.submit(channel_id, mem, &entries, 1)? {
                    Some(fence) => {
                        write_u32(data, 0x10, fence.id);
                        write_u32(data, 0x14, fence.value);
                    }
                    None => self.ask_again = true,
                }
                Ok(NV_OK)
            }

            // KickoffPb: same as SubmitGpfifo, entries in the inline buffer.
            (TYPE_CHANNEL, 0x1B) => {
                let num_entries = read_u32(data, 8) as usize;
                let mut entries = Vec::with_capacity(num_entries);
                for i in 0..num_entries {
                    entries.push(read_u64(inline_in, i * 8));
                }
                match self.gpu.submit(channel_id, mem, &entries, 1)? {
                    Some(fence) => {
                        write_u32(data, 0x10, fence.id);
                        write_u32(data, 0x14, fence.value);
                    }
                    None => self.ask_again = true,
                }
                Ok(NV_OK)
            }

            // AllocObjCtx { class_num; flags; out u64 obj_id }
            (TYPE_CHANNEL, 0x09) => {
                let class_num = read_u32(data, 0);
                write_u64(data, 8, class_num as u64);
                Ok(NV_OK)
            }

            // AllocGpfifoEx2 { num_entries; flags; unk0; out fence; unk1..3 }
            (TYPE_CHANNEL, 0x1A) => {
                let num_entries = read_u32(data, 0);
                self.gpu.set_gpfifo_entries(channel_id, num_entries)?;
                let syncpt = self.gpu.channel(channel_id)?.syncpt;
                let value = self.gpu.host1x.read(syncpt)?;
                write_u32(data, 0x0C, syncpt);
                write_u32(data, 0x10, value);
                Ok(NV_OK)
            }

            // GetErrorInfo / GetErrorNotification: no errors to report.
            (TYPE_CHANNEL, 0x16) | (TYPE_CHANNEL, 0x17) => {
                if crate::trace::enabled(crate::trace::Trace::Nv) {
                    crate::traceln!("[nv] channel {nr:#04x} in={:02x?}", data);
                }
                for byte in data.iter_mut() {
                    *byte = 0;
                }
                Ok(NV_OK)
            }

            // GetSyncpt { in module id; out syncpt }
            (TYPE_NVHOST, 0x02) => {
                let syncpt = self.gpu.channel(channel_id)?.syncpt;
                write_u32(data, 4, syncpt);
                Ok(NV_OK)
            }

            // GetModuleClockRate: report the GM20B's boost clock in kHz.
            (TYPE_NVHOST, 0x14) | (TYPE_NVHOST, 0x23) => {
                write_u32(data, 0, 768_000);
                Ok(NV_OK)
            }

            // MapCommandBuffer / UnmapCommandBuffer: unused by the GPU channel path.
            (TYPE_NVHOST, 0x09) | (TYPE_NVHOST, 0x0A) => Ok(NV_OK),

            _ => Ok(NV_NOT_IMPLEMENTED),
        }
    }
}

/// `nvioctl_gpu_characteristics` for the GM20B, as the Switch reports it.
static GPU_CHARACTERISTICS: [u8; 0xA0] = {
    let mut out = [0u8; 0xA0];
    // Each entry is (byte offset, value, width in bytes).
    macro_rules! put {
        ($out:ident, $off:expr, $value:expr, 4) => {{
            let v: u32 = $value;
            $out[$off] = v as u8;
            $out[$off + 1] = (v >> 8) as u8;
            $out[$off + 2] = (v >> 16) as u8;
            $out[$off + 3] = (v >> 24) as u8;
        }};
        ($out:ident, $off:expr, $value:expr, 8) => {{
            let v: u64 = $value;
            let mut i = 0;
            while i < 8 {
                $out[$off + i] = (v >> (8 * i)) as u8;
                i += 1;
            }
        }};
    }
    put!(out, 0x00, 0x120, 4); // arch: NVGPU_GPU_ARCH_GM200
    put!(out, 0x04, 0x0B, 4); // impl: GM20B
    put!(out, 0x08, 0xA1, 4); // rev A1
    put!(out, 0x0C, GPU_NUM_GPC, 4); // num_gpc
    put!(out, 0x10, 0x40000, 8); // L2 cache size
    put!(out, 0x18, 0, 8); // on-board video memory (none: it is system RAM)
    put!(out, 0x20, GPU_TPC_PER_GPC, 4); // num_tpc_per_gpc
    put!(out, 0x24, 0x20, 4); // bus type: AXI
    put!(out, 0x28, 0x20000, 4); // big_page_size
    put!(out, 0x2C, 0x20000, 4); // compression_page_size
    put!(out, 0x30, 0x1B, 4); // pde_coverage_bit_count
    put!(out, 0x34, 0x30000, 4); // available_big_page_sizes
    put!(out, 0x38, 1, 4); // gpc_mask
    put!(out, 0x3C, 0x503, 4); // sm_arch_sm_version
    put!(out, 0x40, 0x503, 4); // sm_arch_spa_version
    put!(out, 0x44, 0x80, 4); // sm_arch_warp_count
    put!(out, 0x48, 0x28, 4); // gpu_va_bit_count (40)
    put!(out, 0x4C, 0, 4); // reserved
    put!(out, 0x50, 0x55, 8); // flags
    put!(out, 0x58, 0x902D, 4); // twod_class
    put!(out, 0x5C, 0xB197, 4); // threed_class
    put!(out, 0x60, 0xB1C0, 4); // compute_class
    put!(out, 0x64, 0xB06F, 4); // gpfifo_class
    put!(out, 0x68, 0xA140, 4); // inline_to_memory_class
    put!(out, 0x6C, 0xB0B5, 4); // dma_copy_class
    put!(out, 0x70, 1, 4); // max_fbps_count
    put!(out, 0x74, 0, 4); // fbp_en_mask
    put!(out, 0x78, 2, 4); // max_ltc_per_fbp
    put!(out, 0x7C, 1, 4); // max_lts_per_ltc
    put!(out, 0x80, 0, 4); // max_tex_per_tpc
    put!(out, 0x84, 1, 4); // max_gpc_count
    put!(out, 0x88, 0x21D70, 4); // rop_l2_en_mask_0
    put!(out, 0x8C, 0, 4); // rop_l2_en_mask_1
    put!(out, 0x90, 0x62_3032_6D67, 8); // chipname: "gm20b"
    put!(out, 0x98, 0, 8); // gr_compbit_store_base_hw
    out
};

fn read_u32(data: &[u8], at: usize) -> u32 {
    let mut v = 0u32;
    for i in 0..4 {
        v |= (data.get(at + i).copied().unwrap_or(0) as u32) << (8 * i);
    }
    v
}

/// A fixed-width NUL-padded ASCII field.
fn ascii_field(data: &[u8], at: usize, len: usize) -> String {
    let bytes = data.get(at..at + len).unwrap_or(&[]);
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

fn read_u16(data: &[u8], at: usize) -> u16 {
    let mut v = 0u16;
    for i in 0..2 {
        v |= u16::from(data.get(at + i).copied().unwrap_or(0)) << (8 * i);
    }
    v
}

fn read_u64(data: &[u8], at: usize) -> u64 {
    (read_u32(data, at) as u64) | ((read_u32(data, at + 4) as u64) << 32)
}

fn write_u32(data: &mut [u8], at: usize, value: u32) {
    for i in 0..4 {
        if let Some(slot) = data.get_mut(at + i) {
            *slot = (value >> (8 * i)) as u8;
        }
    }
}

fn write_u64(data: &mut [u8], at: usize, value: u64) {
    write_u32(data, at, value as u32);
    write_u32(data, at + 4, (value >> 32) as u32);
}

/// Build an ioctl number as libnx's `_NV_IOC` macros do.
pub fn make_ioctl(dir: u32, ioc_type: u32, nr: u32, size: u32) -> u32 {
    (dir << 30) | ((size & 0x3FFF) << 16) | ((ioc_type & 0xFF) << 8) | (nr & 0xFF)
}

pub fn ioctl_size(request: u32) -> u32 {
    (request >> 16) & 0x3FFF
}

/// Direction bits: 1 = write (guest to driver), 2 = read (driver to guest).
pub fn ioctl_direction(request: u32) -> u32 {
    (request >> 30) & 3
}

#[cfg(test)]
mod tests {
    use super::*;

    const IOWR: u32 = 3;

    fn ioctl(
        drv: &mut NvDrv,
        mem: &GuestMemory,
        fd: u32,
        ty: u32,
        nr: u32,
        data: &mut [u8],
    ) -> u32 {
        let mut inline_out = Vec::new();
        let request = make_ioctl(IOWR, ty, nr, data.len() as u32);
        drv.ioctl(1, mem, fd, request, data, &[], &mut inline_out)
            .unwrap()
    }

    #[test]
    fn open_maps_known_device_nodes() {
        let mut drv = NvDrv::new();
        let (map_fd, err) = drv.open(1, "/dev/nvmap").unwrap();
        assert_eq!(err, NV_OK);
        assert_eq!(drv.file(map_fd), Some(&NvFile::NvMap));
        let (as_fd, err) = drv.open(1, "/dev/nvhost-as-gpu").unwrap();
        assert_eq!(err, NV_OK);
        assert!(matches!(drv.file(as_fd), Some(NvFile::AddressSpace { .. })));
        let (chan_fd, err) = drv.open(1, "/dev/nvhost-gpu").unwrap();
        assert_eq!(err, NV_OK);
        assert!(matches!(drv.file(chan_fd), Some(NvFile::Channel { .. })));
        let (dec_fd, err) = drv.open(1, "/dev/nvhost-nvdec").unwrap();
        assert_eq!(err, NV_OK);
        assert!(matches!(
            drv.file(dec_fd),
            Some(NvFile::Multimedia {
                engine: Engine::Nvdec,
                ..
            })
        ));
        let (_, err) = drv.open(1, "/dev/nvhost-nvjpg").unwrap();
        assert_eq!(err, NV_NOT_SUPPORTED);
    }

    #[test]
    fn a_file_answers_only_the_process_that_opened_it_and_goes_with_it() {
        const OTHER: u64 = 2;
        let mut drv = NvDrv::new();
        let mem = GuestMemory::new();
        let (fd, _) = drv.open(1, "/dev/nvmap").unwrap();
        let mut create = [0u8; 8];
        write_u32(&mut create, 0, 0x2000);
        let request = make_ioctl(IOWR, TYPE_NVMAP, 0x01, 8);
        let mut out = Vec::new();
        assert_eq!(
            drv.ioctl(OTHER, &mem, fd, request, &mut create, &[], &mut out)
                .unwrap(),
            NV_BAD_PARAMETER
        );
        assert_eq!(drv.close(OTHER, fd), NV_BAD_PARAMETER);
        assert_eq!(
            ioctl(&mut drv, &mem, fd, TYPE_NVMAP, 0x01, &mut create),
            NV_OK
        );

        let (channel_fd, _) = drv.open(OTHER, "/dev/nvhost-gpu").unwrap();
        drv.close_process(OTHER);
        assert_eq!(
            drv.file(channel_fd),
            None,
            "an ended process's file stayed open"
        );
        assert!(drv.gpu.channels.is_empty(), "its channel outlived it");
        assert_eq!(
            drv.file(fd),
            Some(&NvFile::NvMap),
            "another process's file closed"
        );
    }

    #[test]
    fn nvmap_create_alloc_and_param() {
        let mut drv = NvDrv::new();
        let mem = GuestMemory::new();
        let (fd, _) = drv.open(1, "/dev/nvmap").unwrap();

        let mut create = [0u8; 8];
        write_u32(&mut create, 0, 0x2000);
        assert_eq!(
            ioctl(&mut drv, &mem, fd, TYPE_NVMAP, 0x01, &mut create),
            NV_OK
        );
        let handle = read_u32(&create, 4);
        assert_ne!(handle, 0);

        let mut alloc = [0u8; 0x20];
        write_u32(&mut alloc, 0, handle);
        write_u32(&mut alloc, 0x0C, 0x1000);
        alloc[0x10] = 0xFE;
        write_u64(&mut alloc, 0x18, 0x3000_0000);
        assert_eq!(
            ioctl(&mut drv, &mem, fd, TYPE_NVMAP, 0x04, &mut alloc),
            NV_OK
        );

        let mut param = [0u8; 0x0C];
        write_u32(&mut param, 0, handle);
        write_u32(&mut param, 4, 3); // Base
        assert_eq!(
            ioctl(&mut drv, &mem, fd, TYPE_NVMAP, 0x09, &mut param),
            NV_OK
        );
        assert_eq!(read_u32(&param, 8), 0x3000_0000);
    }

    /// [`ioctl`], also returning the out-of-line reply.
    fn ioctl_out(
        drv: &mut NvDrv,
        mem: &GuestMemory,
        fd: u32,
        ty: u32,
        nr: u32,
        data: &mut [u8],
    ) -> (u32, Vec<u8>) {
        let mut inline_out = Vec::new();
        let request = make_ioctl(IOWR, ty, nr, data.len() as u32);
        let code = drv
            .ioctl(1, mem, fd, request, data, &[], &mut inline_out)
            .unwrap();
        (code, inline_out)
    }

    #[test]
    fn the_virtual_sm_map_names_a_gpc_and_a_tpc_for_every_shader_unit() {
        // The VsmsMapping buffer is sized from `GetCharacteristics`' TPC count.
        let mut drv = NvDrv::new();
        let mem = GuestMemory::new();
        let (fd, _) = drv.open(1, "/dev/nvhost-ctrl-gpu").unwrap();
        let mut arg = [0u8; 8];
        let (code, map) = ioctl_out(&mut drv, &mem, fd, TYPE_CTRL_GPU, 0x13, &mut arg);
        assert_eq!(code, NV_OK);
        assert_eq!(map, vec![0, 0, 0, 1], "a (gpc, tpc) pair per TPC of GPC 0");
        assert_eq!(
            map.len() as u32,
            2 * GPU_NUM_GPC * GPU_TPC_PER_GPC,
            "the map is sized by the counts GetCharacteristics reports"
        );

        let mut chars = [0u8; 0xB0];
        let (code, gc) = ioctl_out(&mut drv, &mem, fd, TYPE_CTRL_GPU, 0x05, &mut chars);
        assert_eq!(code, NV_OK);
        assert_eq!(read_u32(&gc, 0x0C), GPU_NUM_GPC, "num_gpc");
        assert_eq!(read_u32(&gc, 0x20), GPU_TPC_PER_GPC, "num_tpc_per_gpc");
        let mut masks = [0u8; 0x18];
        let (code, tpc) = ioctl_out(&mut drv, &mem, fd, TYPE_CTRL_GPU, 0x06, &mut masks);
        assert_eq!(code, NV_OK);
        assert_eq!(
            read_u32(&tpc, 0).count_ones(),
            GPU_TPC_PER_GPC,
            "a bit per TPC"
        );
    }

    #[test]
    fn the_zbc_table_hands_back_the_clear_values_it_was_given() {
        let mut drv = NvDrv::new();
        let mem = GuestMemory::new();
        let (fd, _) = drv.open(1, "/dev/nvhost-ctrl-gpu").unwrap();

        // ZbcSetTable { color_ds[4], color_l2[4], depth, format, type }.
        let mut set = [0u8; 0x2C];
        for i in 0..4 {
            write_u32(&mut set, i * 4, 0x1111_1111 * (i as u32 + 1));
            write_u32(&mut set, 0x10 + i * 4, 0x2222_2222 * (i as u32 + 1));
        }
        write_u32(&mut set, 0x20, 0x3F80_0000); // depth 1.0
        write_u32(&mut set, 0x24, 0x0A); // format
        write_u32(&mut set, 0x28, ZBC_TYPE_COLOR);
        assert_eq!(
            ioctl(&mut drv, &mem, fd, TYPE_CTRL_GPU, 0x03, &mut set),
            NV_OK
        );
        // The same value again takes a second reference, not a second slot.
        assert_eq!(
            ioctl(&mut drv, &mem, fd, TYPE_CTRL_GPU, 0x03, &mut set),
            NV_OK
        );
        assert_eq!(drv.zbc_color.used(), 1);
        assert_eq!(
            drv.zbc_depth.used(),
            0,
            "a colour entry landed in the depth table"
        );

        let mut query = [0u8; 0x34];
        write_u32(&mut query, 0x2C, ZBC_TYPE_COLOR);
        write_u32(&mut query, 0x30, 0);
        assert_eq!(
            ioctl(&mut drv, &mem, fd, TYPE_CTRL_GPU, 0x04, &mut query),
            NV_OK
        );
        assert_eq!(read_u32(&query, 0x00), 0x1111_1111);
        assert_eq!(read_u32(&query, 0x0C), 0x4444_4444);
        assert_eq!(read_u32(&query, 0x10), 0x2222_2222);
        assert_eq!(read_u32(&query, 0x20), 0x3F80_0000, "depth");
        assert_eq!(read_u32(&query, 0x24), 2, "ref count");
        assert_eq!(read_u32(&query, 0x28), 0x0A, "format");
        assert_eq!(read_u32(&query, 0x30), ZBC_TABLE_SIZE as u32, "table size");

        // Type 0 asks for the size only, as libnx's wrapper sends.
        let mut size_only = [0u8; 0x34];
        assert_eq!(
            ioctl(&mut drv, &mem, fd, TYPE_CTRL_GPU, 0x04, &mut size_only),
            NV_OK
        );
        assert_eq!(read_u32(&size_only, 0x30), ZBC_TABLE_SIZE as u32);

        // Past the end of the table is a refusal, not a zeroed entry.
        write_u32(&mut query, 0x2C, ZBC_TYPE_COLOR);
        write_u32(&mut query, 0x30, ZBC_TABLE_SIZE as u32);
        assert_eq!(
            ioctl(&mut drv, &mem, fd, TYPE_CTRL_GPU, 0x04, &mut query),
            NV_BAD_PARAMETER
        );
    }

    #[test]
    fn a_full_zbc_table_is_refused_rather_than_silently_dropping_entries() {
        let mut drv = NvDrv::new();
        let mem = GuestMemory::new();
        let (fd, _) = drv.open(1, "/dev/nvhost-ctrl-gpu").unwrap();
        let mut set = [0u8; 0x2C];
        write_u32(&mut set, 0x28, ZBC_TYPE_DEPTH);
        for i in 0..ZBC_TABLE_SIZE as u32 {
            write_u32(&mut set, 0x20, i + 1);
            assert_eq!(
                ioctl(&mut drv, &mem, fd, TYPE_CTRL_GPU, 0x03, &mut set),
                NV_OK
            );
        }
        write_u32(&mut set, 0x20, 0xFFFF);
        assert_eq!(
            ioctl(&mut drv, &mem, fd, TYPE_CTRL_GPU, 0x03, &mut set),
            NV_INSUFFICIENT_MEMORY
        );
        assert_eq!(drv.zbc_depth.used(), ZBC_TABLE_SIZE);
    }

    /// Any success is read as "this key is set", so every key is refused.
    #[test]
    fn get_config_refuses_every_key() {
        let mut drv = NvDrv::new();
        let mem = GuestMemory::new();
        let (fd, _) = drv.open(1, "/dev/nvhost-ctrl").unwrap();

        // domain[0x41], key[0x41], value[0x101].
        let mut arg = [0u8; 0x183];
        arg[..2].copy_from_slice(b"nv");
        arg[0x41..0x41 + 24].copy_from_slice(b"NVRM_GPU_NVGPU_NO_ZCULL\0");

        assert_eq!(
            ioctl(&mut drv, &mem, fd, TYPE_NVHOST, 0x1B, &mut arg),
            NV_CONFIG_VAR_NOT_FOUND
        );
        // The keys the caller asked about are left where they were.
        assert_eq!(&arg[..2], b"nv");
        assert_eq!(&arg[0x41..0x41 + 23], b"NVRM_GPU_NVGPU_NO_ZCULL");
    }

    #[test]
    fn an_event_is_signalled_by_the_ioctls_that_say_so() {
        let mut drv = NvDrv::new();
        let mem = GuestMemory::new();
        let (fd, _) = drv.open(1, "/dev/nvhost-ctrl").unwrap();

        let mut arg = [0u8; 0x10];
        write_u32(&mut arg, 0, 3); // EventRegister slot 3
        assert_eq!(
            ioctl(&mut drv, &mem, fd, TYPE_NVHOST, 0x1F, &mut arg),
            NV_OK
        );
        assert!(!drv.gpu.host1x.events[3].signalled);

        // EventWaitAsync returns the slot already signalled.
        write_u32(&mut arg, 0, 9); // syncpt
        write_u32(&mut arg, 4, 5); // threshold
        write_u32(&mut arg, 0x0C, 3); // slot
        assert_eq!(
            ioctl(&mut drv, &mem, fd, TYPE_NVHOST, 0x1E, &mut arg),
            NV_OK
        );
        assert!(drv.gpu.host1x.events[3].signalled);
        assert_eq!(drv.gpu.host1x.events[3].fence, NvFence { id: 9, value: 5 });

        // EventSignal on a nonexistent slot is refused.
        let mut signal = [0u8; 4];
        write_u32(&mut signal, 0, 64);
        assert_eq!(
            ioctl(&mut drv, &mem, fd, TYPE_NVHOST, 0x1C, &mut signal),
            NV_BAD_PARAMETER
        );
        write_u32(&mut signal, 0, 7);
        assert_eq!(
            ioctl(&mut drv, &mem, fd, TYPE_NVHOST, 0x1C, &mut signal),
            NV_OK
        );
        assert!(drv.gpu.host1x.events[7].signalled);
    }

    /// A `/dev/nvhost-ctrl` fd and a syncpoint with one increment handed out and not done.
    fn outstanding_fence(drv: &mut NvDrv) -> (u32, NvFence) {
        let (fd, _) = drv.open(1, "/dev/nvhost-ctrl").unwrap();
        let id = drv.gpu.host1x.allocate().unwrap();
        let value = drv.gpu.host1x.incr_max(id, 1).unwrap();
        (fd, NvFence { id, value })
    }

    fn wait_args(fence: NvFence, timeout_ms: u32, slot: u32) -> [u8; 0x10] {
        let mut arg = [0u8; 0x10];
        write_u32(&mut arg, 0, fence.id);
        write_u32(&mut arg, 4, fence.value);
        write_u32(&mut arg, 8, timeout_ms);
        write_u32(&mut arg, 0x0C, slot);
        arg
    }

    #[test]
    fn a_syncpoint_wait_is_asked_again_until_the_work_before_it_finishes() {
        let mut drv = NvDrv::new();
        let mem = GuestMemory::new();
        let (fd, fence) = outstanding_fence(&mut drv);
        for nr in [0x16, 0x1D] {
            let mut arg = wait_args(fence, u32::MAX, 2);
            assert_eq!(ioctl(&mut drv, &mem, fd, TYPE_NVHOST, nr, &mut arg), NV_OK);
            assert!(std::mem::take(&mut drv.ask_again), "{nr:#x} answered early");
        }
        drv.gpu.host1x.points().set(fence.id, fence.value).unwrap();
        for nr in [0x16, 0x1D] {
            let mut arg = wait_args(fence, u32::MAX, 2);
            assert_eq!(ioctl(&mut drv, &mem, fd, TYPE_NVHOST, nr, &mut arg), NV_OK);
            assert!(!drv.ask_again, "{nr:#x} still waits");
        }
        assert!(drv.gpu.host1x.events[2].signalled);
    }

    #[test]
    fn a_syncpoint_wait_times_out_once_its_timeout_has_gone() {
        let mut drv = NvDrv::new();
        let mem = GuestMemory::new();
        let (fd, fence) = outstanding_fence(&mut drv);
        let timeout_ms = 3;
        let mut asked = 0;
        let answer = loop {
            let mut arg = wait_args(fence, timeout_ms, 0);
            let answer = ioctl(&mut drv, &mem, fd, TYPE_NVHOST, 0x16, &mut arg);
            if !std::mem::take(&mut drv.ask_again) {
                break answer;
            }
            asked += 1;
            assert!(asked <= timeout_ms, "the wait outlived its timeout");
        };
        assert_eq!(answer, NV_INVALID_STATE);
        assert_eq!(u64::from(asked) * ASK_AGAIN_NS as u64, 3_000_000);
    }

    /// Nothing handed out will raise the syncpoint that far, so waiting would only time out.
    #[test]
    fn a_wait_past_every_reserved_increment_answers_at_once() {
        let mut drv = NvDrv::new();
        let mem = GuestMemory::new();
        let (fd, fence) = outstanding_fence(&mut drv);
        let beyond = NvFence {
            value: fence.value + 1,
            ..fence
        };
        let mut arg = wait_args(beyond, u32::MAX, 0);
        assert_eq!(
            ioctl(&mut drv, &mem, fd, TYPE_NVHOST, 0x16, &mut arg),
            NV_INVALID_STATE
        );
        assert!(!drv.ask_again);
    }

    #[test]
    fn an_async_wait_holds_its_event_until_the_fence_passes() {
        let mut drv = NvDrv::new();
        let mem = GuestMemory::new();
        let (fd, fence) = outstanding_fence(&mut drv);
        const SLOT: u32 = 4;
        const HANDLE: u64 = 0x77;
        drv.query_event(fd, SLOT);
        drv.set_event_handle(fd, SLOT, HANDLE);
        let mut arg = wait_args(fence, u32::MAX, SLOT);
        assert_eq!(
            ioctl(&mut drv, &mem, fd, TYPE_NVHOST, 0x1E, &mut arg),
            NV_OK
        );
        assert!(!drv.ask_again, "an async wait does not block");
        assert!(!drv.gpu.host1x.events[SLOT as usize].signalled);
        assert_eq!(drv.take_events_to_clear(), vec![HANDLE]);
        assert!(drv.waits_on_gpu(&[HANDLE]));
        assert!(drv.take_reached_events().is_empty());

        drv.gpu.host1x.points().increment(fence.id).unwrap();
        assert_eq!(drv.take_reached_events(), vec![HANDLE]);
        assert!(drv.gpu.host1x.events[SLOT as usize].signalled);
        assert!(!drv.waits_on_gpu(&[HANDLE]));
    }

    #[test]
    fn remap_fills_a_reserved_range_and_a_zero_handle_clears_it() {
        // `REMAP` names the GPU VA outright and counts in big pages.
        let mut drv = NvDrv::new();
        let mem = GuestMemory::new();
        mem.map_zero(0x3000_0000, 0x2_0000).unwrap();
        let (map_fd, _) = drv.open(1, "/dev/nvmap").unwrap();
        let (as_fd, _) = drv.open(1, "/dev/nvhost-as-gpu").unwrap();

        let mut create = [0u8; 8];
        write_u32(&mut create, 0, 0x2_0000);
        ioctl(&mut drv, &mem, map_fd, TYPE_NVMAP, 0x01, &mut create);
        let handle = read_u32(&create, 4);
        let mut alloc = [0u8; 0x20];
        write_u32(&mut alloc, 0, handle);
        write_u64(&mut alloc, 0x18, 0x3000_0000);
        ioctl(&mut drv, &mem, map_fd, TYPE_NVMAP, 0x04, &mut alloc);

        // One op: the handle's second big page at GPU VA 0x8_0000, kind 0xFE.
        let mut op = [0u8; 0x14];
        write_u32(&mut op, 0, 0x00FE_0000); // flags 0, kind 0xFE
        write_u32(&mut op, 4, handle);
        write_u32(&mut op, 8, 1); // map offset: one big page in
        write_u32(&mut op, 0x0C, 8); // gpu offset
        write_u32(&mut op, 0x10, 1); // one big page
        assert_eq!(
            ioctl(&mut drv, &mem, as_fd, TYPE_AS_GPU, 0x14, &mut op),
            NV_OK
        );

        let as_id = match drv.file(as_fd) {
            Some(NvFile::AddressSpace { as_id }) => *as_id,
            other => panic!("not an address space: {other:?}"),
        };
        let space = drv.gpu.address_space_mut(as_id).unwrap();
        assert_eq!(space.translate(0x8_0000), Some((0x3001_0000, 0x1_0000)));
        assert_eq!(space.mapping_at(0x8_0000).map(|m| m.kind), Some(0xFE));

        write_u32(&mut op, 4, 0); // no handle: unmap the range again
        assert_eq!(
            ioctl(&mut drv, &mem, as_fd, TYPE_AS_GPU, 0x14, &mut op),
            NV_OK
        );
        assert_eq!(
            drv.gpu
                .address_space_mut(as_id)
                .unwrap()
                .translate(0x8_0000),
            None
        );
    }

    #[test]
    fn map_buffer_ex_remaps_a_sub_range_without_an_nvmap_handle() {
        // deko3d re-maps block-linear ranges with `MODIFY`, the existing offset and handle 0.
        let mut drv = NvDrv::new();
        let mem = GuestMemory::new();
        mem.map_zero(0x3000_0000, 0x4000).unwrap();
        let (map_fd, _) = drv.open(1, "/dev/nvmap").unwrap();
        let (as_fd, _) = drv.open(1, "/dev/nvhost-as-gpu").unwrap();

        let mut create = [0u8; 8];
        write_u32(&mut create, 0, 0x4000);
        ioctl(&mut drv, &mem, map_fd, TYPE_NVMAP, 0x01, &mut create);
        let handle = read_u32(&create, 4);
        let mut alloc = [0u8; 0x20];
        write_u32(&mut alloc, 0, handle);
        write_u64(&mut alloc, 0x18, 0x3000_0000);
        ioctl(&mut drv, &mem, map_fd, TYPE_NVMAP, 0x04, &mut alloc);

        let mut map = [0u8; 0x28];
        write_u32(&mut map, 8, handle);
        write_u64(&mut map, 0x18, 0x4000);
        assert_eq!(
            ioctl(&mut drv, &mem, as_fd, TYPE_AS_GPU, 0x06, &mut map),
            NV_OK
        );
        let gpu_va = read_u64(&map, 0x20);

        // Re-map the middle 0x1000 bytes with block-linear kind 0xdb.
        let mut remap = [0u8; 0x28];
        write_u32(&mut remap, 0, 1 << 8); // MODIFY
        write_u32(&mut remap, 4, 0xdb);
        write_u64(&mut remap, 0x10, 0x1000); // buffer_offset
        write_u64(&mut remap, 0x18, 0x1000); // mapping_size
        write_u64(&mut remap, 0x20, gpu_va);
        assert_eq!(
            ioctl(&mut drv, &mem, as_fd, TYPE_AS_GPU, 0x06, &mut remap),
            NV_OK
        );
        assert_eq!(read_u64(&remap, 0x20), gpu_va + 0x1000);

        let NvFile::AddressSpace { as_id } = *drv.file(as_fd).unwrap() else {
            panic!("expected an address-space fd");
        };
        let space = drv.gpu.address_space(as_id).unwrap();
        // The backing memory does not move across the split boundaries.
        for offset in [0u64, 0xFFF, 0x1000, 0x1FFF, 0x2000, 0x3FFF] {
            assert_eq!(
                space.translate(gpu_va + offset).map(|(cpu, _)| cpu),
                Some(0x3000_0000 + offset),
                "{offset:#x}"
            );
        }
        // Only the re-mapped range carries the new kind.
        assert_eq!(space.mapping_at(gpu_va).map(|m| m.kind), Some(0));
        assert_eq!(
            space.mapping_at(gpu_va + 0x1000).map(|m| m.kind),
            Some(0xdb)
        );
        assert_eq!(space.mapping_at(gpu_va + 0x2000).map(|m| m.kind), Some(0));

        // A range no mapping covers is refused.
        let mut orphan = [0u8; 0x28];
        write_u32(&mut orphan, 0, 1 << 8);
        write_u64(&mut orphan, 0x18, 0x1000);
        write_u64(&mut orphan, 0x20, gpu_va + 0x10_0000);
        assert_eq!(
            ioctl(&mut drv, &mem, as_fd, TYPE_AS_GPU, 0x06, &mut orphan),
            NV_BAD_PARAMETER
        );
    }

    #[test]
    fn get_characteristics_reports_the_gm20b() {
        let mut drv = NvDrv::new();
        let mem = GuestMemory::new();
        let (fd, _) = drv.open(1, "/dev/nvhost-ctrl-gpu").unwrap();
        let mut data = [0u8; 0x10 + 0xA0];
        assert_eq!(
            ioctl(&mut drv, &mem, fd, TYPE_CTRL_GPU, 0x05, &mut data),
            NV_OK
        );
        assert_eq!(read_u32(&data, 0x10), 0x120); // arch
        assert_eq!(read_u32(&data, 0x10 + 0x5C), 0xB197); // threed_class
        assert_eq!(read_u64(&data, 0x10 + 0x90), 0x62_3032_6D67); // "gm20b"
    }

    #[test]
    fn bind_channel_links_the_address_space() {
        let mut drv = NvDrv::new();
        let mem = GuestMemory::new();
        drv.open(1, "/dev/nvhost-as-gpu").unwrap();
        let (as_fd, _) = drv.open(1, "/dev/nvhost-as-gpu").unwrap();
        let (chan_fd, _) = drv.open(1, "/dev/nvhost-gpu").unwrap();

        let mut bind = [0u8; 4];
        write_u32(&mut bind, 0, chan_fd);
        assert_eq!(
            ioctl(&mut drv, &mem, as_fd, TYPE_AS_GPU, 0x01, &mut bind),
            NV_OK
        );

        let NvFile::Channel { channel_id } = *drv.file(chan_fd).unwrap() else {
            panic!("expected a channel fd");
        };
        let NvFile::AddressSpace { as_id } = *drv.file(as_fd).unwrap() else {
            panic!("expected an address-space fd");
        };
        assert_eq!(
            drv.gpu.channel(channel_id).unwrap().as_id,
            Some(as_id),
            "the second of two address spaces"
        );
    }

    /// A frame unmapped while the copy out of it waits for readbacks, a wait the hardware never
    /// has: the unmap waits for the copy instead.
    #[test]
    fn an_unmap_waits_for_the_parked_submission_that_reads_the_mapping() {
        use crate::gpu::engine::copy::{LAUNCH_DMA, LINE_LENGTH_IN, OFFSET_IN};
        use crate::gpu::engine::CLASS_COPY;
        let header = |mode: u32, arg: u32, subchannel: u32, method: u32| {
            method | (subchannel << 13) | (arg << 16) | (mode << 29)
        };
        let mut drv = NvDrv::new();
        let mem = GuestMemory::new();
        mem.map_zero(0x3000_0000, 0x3000).unwrap();
        let (map_fd, _) = drv.open(1, "/dev/nvmap").unwrap();
        let (as_fd, _) = drv.open(1, "/dev/nvhost-as-gpu").unwrap();
        let (chan_fd, _) = drv.open(1, "/dev/nvhost-gpu").unwrap();
        let map_page = |drv: &mut NvDrv, addr: u64| {
            let mut create = [0u8; 8];
            write_u32(&mut create, 0, 0x1000);
            ioctl(drv, &mem, map_fd, TYPE_NVMAP, 0x01, &mut create);
            let handle = read_u32(&create, 4);
            let mut alloc = [0u8; 0x20];
            write_u32(&mut alloc, 0, handle);
            write_u64(&mut alloc, 0x18, addr);
            ioctl(drv, &mem, map_fd, TYPE_NVMAP, 0x04, &mut alloc);
            let mut map = [0u8; 0x28];
            write_u32(&mut map, 8, handle);
            write_u64(&mut map, 0x18, 0x1000);
            ioctl(drv, &mem, as_fd, TYPE_AS_GPU, 0x06, &mut map);
            read_u64(&map, 0x20)
        };
        let commands = map_page(&mut drv, 0x3000_0000);
        let src = map_page(&mut drv, 0x3000_1000);
        let dst = map_page(&mut drv, 0x3000_2000);
        let mut bind = [0u8; 4];
        write_u32(&mut bind, 0, chan_fd);
        ioctl(&mut drv, &mem, as_fd, TYPE_AS_GPU, 0x01, &mut bind);
        mem.write_u32(0x3000_1000, 0xAABB_CCDD).unwrap();
        let words = [
            header(1, 1, 1, 0),
            CLASS_COPY,
            header(1, 4, 1, OFFSET_IN),
            (src >> 32) as u32,
            src as u32,
            (dst >> 32) as u32,
            dst as u32,
            header(1, 1, 1, LINE_LENGTH_IN),
            4,
            header(1, 1, 1, LAUNCH_DMA),
            2 | (1 << 7) | (1 << 8),
        ];
        for (i, &word) in words.iter().enumerate() {
            mem.write_u32(u64::from(0x3000_0000 + i as u32 * 4), word)
                .unwrap();
        }
        drv.gpu
            .set_renderer(Box::new(crate::gpu::tests::Landing { left: 1 }));
        let mut submit = vec![0u8; 0x18 + 8];
        write_u32(&mut submit, 8, 1);
        write_u64(&mut submit, 0x18, commands | ((words.len() as u64) << 42));
        let mut unmap = [0u8; 8];
        write_u64(&mut unmap, 0, src);

        ioctl(&mut drv, &mem, chan_fd, TYPE_CHANNEL, 0x08, &mut submit);
        assert!(std::mem::take(&mut drv.ask_again), "the copy did not wait");
        ioctl(&mut drv, &mem, as_fd, TYPE_AS_GPU, 0x05, &mut unmap);
        assert!(
            std::mem::take(&mut drv.ask_again),
            "the unmap went ahead of the copy"
        );
        ioctl(&mut drv, &mem, chan_fd, TYPE_CHANNEL, 0x08, &mut submit);
        assert!(!drv.ask_again, "the copy is still waiting");
        assert_eq!(mem.read_u32(0x3000_2000).unwrap(), 0xAABB_CCDD);
        ioctl(&mut drv, &mem, as_fd, TYPE_AS_GPU, 0x05, &mut unmap);
        assert!(!drv.ask_again, "the unmap waited with nothing parked");
    }

    /// The executor keeps its own copy of each address space, so a mapping the guest moves
    /// between two submissions has to reach it before the second one runs.
    #[test]
    fn a_mapping_moved_between_submissions_is_what_the_next_one_reads() {
        let mut drv = NvDrv::new();
        let mem = GuestMemory::new();
        mem.map_zero(0x3000_0000, 0x2000).unwrap();
        let (map_fd, _) = drv.open(1, "/dev/nvmap").unwrap();
        let (as_fd, _) = drv.open(1, "/dev/nvhost-as-gpu").unwrap();
        let (chan_fd, _) = drv.open(1, "/dev/nvhost-gpu").unwrap();
        let mut bind = [0u8; 4];
        write_u32(&mut bind, 0, chan_fd);
        ioctl(&mut drv, &mem, as_fd, TYPE_AS_GPU, 0x01, &mut bind);

        // Two pushbuffers that write different clear-colour words, each in its own object.
        let handles: Vec<u32> = [(0x3000_0000u64, 0x55u32), (0x3000_1000, 0x66)]
            .into_iter()
            .map(|(cpu, value)| {
                let mut create = [0u8; 8];
                write_u32(&mut create, 0, 0x1000);
                ioctl(&mut drv, &mem, map_fd, TYPE_NVMAP, 0x01, &mut create);
                let handle = read_u32(&create, 4);
                let mut alloc = [0u8; 0x20];
                write_u32(&mut alloc, 0, handle);
                write_u64(&mut alloc, 0x18, cpu);
                ioctl(&mut drv, &mem, map_fd, TYPE_NVMAP, 0x04, &mut alloc);
                let words = [
                    (1 << 16) | (3 << 29), // NonIncreasing SetObject
                    0xB197u32,
                    0x360 | (value << 16) | (4 << 29), // Inline write
                ];
                for (i, word) in words.iter().enumerate() {
                    mem.write_u32(cpu + (i * 4) as u64, *word).unwrap();
                }
                handle
            })
            .collect();
        let map_at = |drv: &mut NvDrv, handle: u32, gpu_va: u64| {
            let mut map = [0u8; 0x28];
            write_u32(&mut map, 0, FLAG_FIXED_OFFSET);
            write_u32(&mut map, 8, handle);
            write_u64(&mut map, 0x18, 0x1000);
            write_u64(&mut map, 0x20, gpu_va);
            assert_eq!(ioctl(drv, &mem, as_fd, TYPE_AS_GPU, 0x06, &mut map), NV_OK);
            read_u64(&map, 0x20)
        };
        let gpu_va = map_at(&mut drv, handles[0], 0x10_0000);
        let NvFile::Channel { channel_id } = *drv.file(chan_fd).unwrap() else {
            panic!("expected a channel fd");
        };
        let mut submit = vec![0u8; 0x18 + 8];
        write_u32(&mut submit, 8, 1);
        write_u64(&mut submit, 0x18, gpu_va | (3 << 42));
        let clear_word = |drv: &NvDrv| {
            drv.gpu
                .executor()
                .channel(channel_id)
                .unwrap()
                .three_d
                .regs
                .get(0x360)
        };

        ioctl(&mut drv, &mem, chan_fd, TYPE_CHANNEL, 0x08, &mut submit);
        assert_eq!(clear_word(&drv), 0x55);
        let mut unmap = [0u8; 8];
        write_u64(&mut unmap, 0, gpu_va);
        ioctl(&mut drv, &mem, as_fd, TYPE_AS_GPU, 0x05, &mut unmap);
        assert_eq!(map_at(&mut drv, handles[1], gpu_va), gpu_va);
        ioctl(&mut drv, &mem, chan_fd, TYPE_CHANNEL, 0x08, &mut submit);
        assert_eq!(clear_word(&drv), 0x66, "the submission ran the old mapping");
    }

    #[test]
    fn a_queued_submission_reads_the_mapping_it_was_submitted_under() {
        let mut drv = NvDrv::new();
        drv.gpu.queue_work();
        let mem = GuestMemory::new();
        mem.map_zero(0x3000_0000, 0x2000).unwrap();
        let (map_fd, _) = drv.open(1, "/dev/nvmap").unwrap();
        let (as_fd, _) = drv.open(1, "/dev/nvhost-as-gpu").unwrap();
        let (chan_fd, _) = drv.open(1, "/dev/nvhost-gpu").unwrap();
        let mut bind = [0u8; 4];
        write_u32(&mut bind, 0, chan_fd);
        ioctl(&mut drv, &mem, as_fd, TYPE_AS_GPU, 0x01, &mut bind);

        // Two pushbuffers that write different clear-colour words, each in its own object.
        let handles: Vec<u32> = [(0x3000_0000u64, 0x55u32), (0x3000_1000, 0x66)]
            .into_iter()
            .map(|(cpu, value)| {
                let mut create = [0u8; 8];
                write_u32(&mut create, 0, 0x1000);
                ioctl(&mut drv, &mem, map_fd, TYPE_NVMAP, 0x01, &mut create);
                let handle = read_u32(&create, 4);
                let mut alloc = [0u8; 0x20];
                write_u32(&mut alloc, 0, handle);
                write_u64(&mut alloc, 0x18, cpu);
                ioctl(&mut drv, &mem, map_fd, TYPE_NVMAP, 0x04, &mut alloc);
                let words = [
                    (1 << 16) | (3 << 29), // NonIncreasing SetObject
                    0xB197u32,
                    0x360 | (value << 16) | (4 << 29), // Inline write
                ];
                for (i, word) in words.iter().enumerate() {
                    mem.write_u32(cpu + (i * 4) as u64, *word).unwrap();
                }
                handle
            })
            .collect();
        let map_at = |drv: &mut NvDrv, handle: u32, gpu_va: u64| {
            let mut map = [0u8; 0x28];
            write_u32(&mut map, 0, FLAG_FIXED_OFFSET);
            write_u32(&mut map, 8, handle);
            write_u64(&mut map, 0x18, 0x1000);
            write_u64(&mut map, 0x20, gpu_va);
            assert_eq!(ioctl(drv, &mem, as_fd, TYPE_AS_GPU, 0x06, &mut map), NV_OK);
            read_u64(&map, 0x20)
        };
        let gpu_va = map_at(&mut drv, handles[0], 0x10_0000);
        let NvFile::Channel { channel_id } = *drv.file(chan_fd).unwrap() else {
            panic!("expected a channel fd");
        };
        let mut submit = vec![0u8; 0x18 + 8];
        write_u32(&mut submit, 8, 1);
        write_u64(&mut submit, 0x18, gpu_va | (3 << 42));

        ioctl(&mut drv, &mem, chan_fd, TYPE_CHANNEL, 0x08, &mut submit);
        let mut unmap = [0u8; 8];
        write_u64(&mut unmap, 0, gpu_va);
        ioctl(&mut drv, &mem, as_fd, TYPE_AS_GPU, 0x05, &mut unmap);
        assert_eq!(map_at(&mut drv, handles[1], gpu_va), gpu_va);
        drv.gpu.catch_up();

        let clear_word = drv
            .gpu
            .executor()
            .channel(channel_id)
            .unwrap()
            .three_d
            .regs
            .get(0x360);
        assert_eq!(clear_word, 0x55, "the submission ran a later mapping");
    }

    #[test]
    fn submit_gpfifo_runs_the_pushbuffer_and_returns_a_fence() {
        let mut drv = NvDrv::new();
        let mem = GuestMemory::new();
        mem.map_zero(0x3000_0000, 0x1000).unwrap();

        let (map_fd, _) = drv.open(1, "/dev/nvmap").unwrap();
        let (as_fd, _) = drv.open(1, "/dev/nvhost-as-gpu").unwrap();
        let (chan_fd, _) = drv.open(1, "/dev/nvhost-gpu").unwrap();

        let mut create = [0u8; 8];
        write_u32(&mut create, 0, 0x1000);
        ioctl(&mut drv, &mem, map_fd, TYPE_NVMAP, 0x01, &mut create);
        let handle = read_u32(&create, 4);
        let mut alloc = [0u8; 0x20];
        write_u32(&mut alloc, 0, handle);
        write_u64(&mut alloc, 0x18, 0x3000_0000);
        ioctl(&mut drv, &mem, map_fd, TYPE_NVMAP, 0x04, &mut alloc);
        let mut map = [0u8; 0x28];
        write_u32(&mut map, 8, handle);
        write_u64(&mut map, 0x18, 0x1000);
        ioctl(&mut drv, &mem, as_fd, TYPE_AS_GPU, 0x06, &mut map);
        let gpu_va = read_u64(&map, 0x20);

        let mut bind = [0u8; 4];
        write_u32(&mut bind, 0, chan_fd);
        ioctl(&mut drv, &mem, as_fd, TYPE_AS_GPU, 0x01, &mut bind);

        // A pushbuffer that binds the 3D class and sets a clear-colour word.
        let words = [
            (0x0000) | (0 << 13) | (1 << 16) | (3 << 29), // NonIncreasing SetObject
            0xB197u32,
            (0x360) | (0 << 13) | (0x55 << 16) | (4 << 29), // Inline write
        ];
        for (i, w) in words.iter().enumerate() {
            mem.write_u32(u64::from(0x3000_0000 + (i * 4) as u32), *w)
                .unwrap();
        }
        let entry = (gpu_va & 0xFF_FFFF_FFFC) | ((words.len() as u64) << 42);

        let mut submit = vec![0u8; 0x18 + 8];
        write_u32(&mut submit, 8, 1); // num_entries
        write_u64(&mut submit, 0x18, entry);
        assert_eq!(
            ioctl(&mut drv, &mem, chan_fd, TYPE_CHANNEL, 0x08, &mut submit),
            NV_OK
        );

        let fence_id = read_u32(&submit, 0x10);
        let fence_value = read_u32(&submit, 0x14);
        assert!(drv.gpu.host1x.is_expired(fence_id, fence_value).unwrap());

        let NvFile::Channel { channel_id } = *drv.file(chan_fd).unwrap() else {
            panic!("expected a channel fd");
        };
        assert_eq!(
            drv.gpu
                .executor()
                .channel(channel_id)
                .unwrap()
                .three_d
                .regs
                .get(0x360),
            0x55
        );
    }

    #[test]
    fn syncpt_read_reflects_submissions() {
        let mut drv = NvDrv::new();
        let mem = GuestMemory::new();
        let (ctrl_fd, _) = drv.open(1, "/dev/nvhost-ctrl").unwrap();
        drv.gpu.host1x.set(9, 3).unwrap();
        let mut data = [0u8; 8];
        write_u32(&mut data, 0, 9);
        assert_eq!(
            ioctl(&mut drv, &mem, ctrl_fd, TYPE_NVHOST, 0x14, &mut data),
            NV_OK
        );
        assert_eq!(read_u32(&data, 4), 3);
    }

    #[test]
    fn unknown_ioctl_is_reported_not_implemented() {
        let mut drv = NvDrv::new();
        let mem = GuestMemory::new();
        let (fd, _) = drv.open(1, "/dev/nvmap").unwrap();
        let mut data = [0u8; 8];
        assert_eq!(
            ioctl(&mut drv, &mem, fd, TYPE_NVMAP, 0x7F, &mut data),
            NV_NOT_IMPLEMENTED
        );
    }

    #[test]
    fn ioctl_numbers_match_libnx() {
        // Ioctl numbers as libnx and switchbrew spell them.
        assert_eq!(make_ioctl(IOWR, TYPE_NVMAP, 0x01, 8), 0xC008_0101);
        assert_eq!(make_ioctl(IOWR, TYPE_NVMAP, 0x04, 0x20), 0xC020_0104);
        assert_eq!(make_ioctl(IOWR, TYPE_NVHOST, 0x14, 8), 0xC008_0014);
        assert_eq!(make_ioctl(1, TYPE_NVHOST, 0x15, 4), 0x4004_0015);
        assert_eq!(ioctl_size(0xC020_0104), 0x20);
        assert_eq!(ioctl_direction(0xC020_0104), 3);
        assert_eq!(ioctl_size(0x4004_0015), 4);
        assert_eq!(ioctl_direction(0x4004_0015), 1);
    }
}
