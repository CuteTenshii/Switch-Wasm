//! A GPU channel: PFIFO walks the pushbuffers that GPFIFO entries point at and routes
//! each method to the class bound to its subchannel. A channel's pushbuffers form
//! one continuous stream.

use crate::gpu::compute::joined;
use crate::gpu::engine::compute::EngineCompute;
use crate::gpu::engine::copy::EngineCopy;
use crate::gpu::engine::threed::Engine3D;
use crate::gpu::engine::twod::Engine2D;
use crate::gpu::engine::{
    field, Registers, CLASS_2D, CLASS_3D, CLASS_COMPUTE, CLASS_COPY, CLASS_GPFIFO, CLASS_INLINE,
};
use crate::gpu::exec::ExecCtx;
use crate::gpu::macro_engine::MACRO_METHODS_START;
use crate::gpu::renderer::{BlitRoute, Flush};
use crate::gpu::syncpt::NvFence;
use crate::{Error, Result};
use std::ops::Range;

/// Method 0 of every class binds that class to the header's subchannel.
const SET_OBJECT: u32 = 0x000;

pub const SUBCHANNEL_COUNT: usize = 8;

/// Subchannel of `MAXWELL_CHANNEL_GPFIFO_A`, pre-bound by nvhost at channel creation.
pub const SUBCHANNEL_GPFIFO: usize = 6;

/// Maximum pushbuffer length (in dwords) the GPFIFO entry can express.
const MAX_PUSHBUFFER_WORDS: u32 = 0x1F_FFFF;
/// Index count, instance count, first index, base vertex and base instance.
const INDIRECT_ARGUMENTS: u32 = 5;

/// Methods below this are host methods on every subchannel.
const HOST_METHOD_COUNT: u32 = 0x40;

// Host methods (MAXWELL_CHANNEL_GPFIFO_A).
const GPFIFO_SEMAPHORE_OFFSET: u32 = 0x004;
const GPFIFO_SEMAPHORE_PAYLOAD: u32 = 0x006;
const GPFIFO_SEMAPHORE: u32 = 0x007;
const GPFIFO_SEMAPHORE_ACQUIRE: u32 = 0x01A;
const GPFIFO_SEMAPHORE_RELEASE: u32 = 0x01B;
const GPFIFO_SYNCPOINT: u32 = 0x01D;

/// A `SetObject` argument may carry the engine above the class id.
const BIND_CLASS_MASK: u32 = 0xFFFF;
const BIND_ENGINE_MASK: u32 = 0x1F_0000;

/// A PFIFO header word's command. `DMA_SEC_OP` (bits 29..31) picks the form; two forms
/// sub-select with `DMA_TERT_OP` in the low two bits of the count.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Command {
    /// Start a method group: `count` data words follow the header.
    Methods {
        method: u32,
        subchannel: u32,
        count: u32,
        non_incrementing: bool,
        increment_once: bool,
    },
    /// One method write whose argument is carried in the header itself.
    Immediate {
        method: u32,
        subchannel: u32,
        arg: u32,
    },
    /// Sub-device mask bookkeeping; the single GPU is always selected.
    SubDeviceMask,
    /// Nothing after this header belongs to the stream.
    EndSegment,
}

impl Command {
    fn decode(header: u32) -> Result<Command> {
        let method = field(header, 0, 12);
        let subchannel = field(header, 13, 15);
        let count = field(header, 16, 28);
        let short_count = field(header, 18, 28);
        let tert = field(header, 16, 17);
        match field(header, 29, 31) {
            0 if tert == 0 => Ok(Command::Methods {
                method,
                subchannel,
                count: short_count,
                non_incrementing: false,
                increment_once: false,
            }),
            0 => Ok(Command::SubDeviceMask),
            1 => Ok(Command::Methods {
                method,
                subchannel,
                count,
                non_incrementing: false,
                increment_once: false,
            }),
            2 if tert == 0 => Ok(Command::Methods {
                method,
                subchannel,
                count: short_count,
                non_incrementing: true,
                increment_once: false,
            }),
            3 => Ok(Command::Methods {
                method,
                subchannel,
                count,
                non_incrementing: true,
                increment_once: false,
            }),
            4 => Ok(Command::Immediate {
                method,
                subchannel,
                arg: count,
            }),
            5 => Ok(Command::Methods {
                method,
                subchannel,
                count,
                non_incrementing: false,
                increment_once: true,
            }),
            7 => Ok(Command::EndSegment),
            op => Err(Error::Gpu(format!(
                "pfifo: unsupported submission mode {} in header {:#010x}",
                op, header
            ))),
        }
    }
}

/// The command processor's decode state, which outlives any one pushbuffer.
#[derive(Debug, Clone, Copy, Default)]
struct Pfifo {
    method: u32,
    subchannel: u32,
    /// Data words still owed to the group in flight.
    remaining: u32,
    non_incrementing: bool,
    increment_once: bool,
}

#[derive(Debug)]
pub struct Channel {
    pub id: u32,
    /// The process that opened it, whose memory its address space maps.
    pub owner: u64,
    /// The address space bound with `NVGPU_AS_IOCTL_BIND_CHANNEL`.
    pub as_id: Option<u32>,
    pub syncpt: u32,
    /// Class bound to each subchannel, 0 when unbound.
    pub subchannel_class: [u32; SUBCHANNEL_COUNT],
    pub three_d: Engine3D,
    pub two_d: Engine2D,
    pub copy: EngineCopy,
    pub compute: EngineCompute,
    /// MAXWELL_CHANNEL_GPFIFO_A's own register file.
    pub gpfifo_regs: Registers,
    pub gpfifo_entries: u32,
    pfifo: Pfifo,
    /// A submission stopped at a method waiting for the backend; see [`Channel::resume`].
    parked: Option<Parked>,
    /// Set by the method that stopped, until the submission is parked.
    resume: Option<Resume>,
    /// Set by the pushbuffer that stopped: its words and the one after the method.
    stopped_at: Option<(Vec<u32>, usize)>,
    /// What the software launch waiting on [`Resume::SyncedCompute`] has had synced: the
    /// ranges it reads and those it stores to.
    compute_synced: (Vec<Range<u64>>, Vec<Range<u64>>),
}

/// Where a submission stopped, and what it had left to run.
#[derive(Debug)]
struct Parked {
    resume: Resume,
    words: Vec<u32>,
    next: usize,
    entries: Vec<u64>,
    fence: NvFence,
}

/// The work a parked submission runs first.
#[derive(Debug, Clone, Copy)]
enum Resume {
    /// The method that stopped, from the start.
    Method {
        subchannel: u32,
        method: u32,
        arg: u32,
        last_call: bool,
    },
    /// The software dispatch of the compute launch already recorded, after a flush.
    SoftwareCompute,
    /// The same once [`Channel::compute_synced`] is synced.
    SyncedCompute,
    /// A GPFIFO entry whose words the device still held, read again once they are back.
    Entry(u64),
}

/// How far a submission got.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Submitted {
    Done,
    /// Parked at a method waiting for the backend's readbacks.
    Parked,
}

impl Channel {
    pub fn new(id: u32, syncpt: u32) -> Channel {
        let mut subchannel_class = [0; SUBCHANNEL_COUNT];
        subchannel_class[SUBCHANNEL_GPFIFO] = CLASS_GPFIFO;
        Channel {
            id,
            owner: 0,
            as_id: None,
            syncpt,
            subchannel_class,
            three_d: Engine3D::new(),
            two_d: Engine2D::new(),
            copy: EngineCopy::new(),
            compute: EngineCompute::new(),
            gpfifo_regs: Registers::new(),
            gpfifo_entries: 0,
            pfifo: Pfifo::default(),
            parked: None,
            resume: None,
            stopped_at: None,
            compute_synced: (Vec::new(), Vec::new()),
        }
    }

    /// Run every pushbuffer in `entries`, then retire the channel's syncpoint to `fence`; or
    /// park at a method waiting for the backend, for [`Channel::resume`] to finish.
    pub fn submit(
        &mut self,
        entries: &[u64],
        fence: NvFence,
        ctx: &mut ExecCtx,
    ) -> Result<Submitted> {
        ctx.stats.submissions += 1;
        self.run_entries(entries, fence, ctx)
    }

    /// Run on from where a submission parked, parking again if the backend is still not done.
    pub fn resume(&mut self, ctx: &mut ExecCtx) -> Result<Submitted> {
        let Some(parked) = self.parked.take() else {
            return Ok(Submitted::Done);
        };
        let first = match parked.resume {
            Resume::Method {
                subchannel,
                method,
                arg,
                last_call,
            } => self.method(subchannel, method, arg, last_call, ctx),
            Resume::SoftwareCompute => self.flushed_software_compute(ctx),
            Resume::SyncedCompute => self.synced_software_compute(ctx),
            Resume::Entry(entry) => self.run_gpfifo_entry(entry, ctx),
        };
        match first {
            Err(Error::GpuSyncPending) => {
                let resume = self.resume.take().unwrap_or(parked.resume);
                self.parked = Some(Parked { resume, ..parked });
                return Ok(Submitted::Parked);
            }
            other => other?,
        }
        match self.run_words(parked.words, parked.next, ctx) {
            Err(Error::GpuSyncPending) => {
                self.park(parked.entries, parked.fence, ctx);
                return Ok(Submitted::Parked);
            }
            other => other?,
        }
        self.run_entries(&parked.entries, parked.fence, ctx)
    }

    /// Whether a submission is parked.
    pub fn is_parked(&self) -> bool {
        self.parked.is_some()
    }

    fn run_entries(
        &mut self,
        entries: &[u64],
        fence: NvFence,
        ctx: &mut ExecCtx,
    ) -> Result<Submitted> {
        for (i, &entry) in entries.iter().enumerate() {
            match self.run_gpfifo_entry(entry, ctx) {
                Err(Error::GpuSyncPending) => {
                    self.park(entries[i + 1..].to_vec(), fence, ctx);
                    return Ok(Submitted::Parked);
                }
                other => other?,
            }
        }
        if fence.is_valid() {
            ctx.host1x.set(fence.id, fence.value)?;
        }
        Ok(Submitted::Done)
    }

    fn park(&mut self, entries: Vec<u64>, fence: NvFence, ctx: &mut ExecCtx) {
        ctx.stats.parks += 1;
        let (words, next) = self.stopped_at.take().unwrap_or_default();
        let resume = self
            .resume
            .take()
            .expect("a method stopped without saying how to resume");
        self.parked = Some(Parked {
            resume,
            words,
            next,
            entries,
            fence,
        });
    }

    fn run_gpfifo_entry(&mut self, entry: u64, ctx: &mut ExecCtx) -> Result<()> {
        let address = entry & 0xFF_FFFF_FFFC;
        let words = ((entry >> 42) & MAX_PUSHBUFFER_WORDS as u64) as u32;
        if words == 0 {
            return Ok(());
        }
        if ctx.trace {
            crate::traceln!("[gpu] pushbuffer {:#x} ({} words)", address, words);
        }
        // An indirect draw's arguments may be words a compute launch wrote on the device.
        let span = address..address + u64::from(words) * 4;
        if self
            .three_d
            .renderer_holds_newer(std::slice::from_ref(&span), ctx)
        {
            // The whole rest of a 3D macro's arguments: one the engine knows draws from them
            // where the backend holds them, and the entry is spent without reading them back.
            let macro_arguments = self.pfifo.remaining == words
                && self.pfifo.method >= MACRO_METHODS_START
                && (self.pfifo.method - MACRO_METHODS_START) & 1 == 1
                && self.pfifo.non_incrementing
                && self.subchannel_class.get(self.pfifo.subchannel as usize) == Some(&CLASS_3D);
            if macro_arguments
                && words == INDIRECT_ARGUMENTS
                && self.three_d.draw_held_indirect(address, ctx)?
            {
                self.pfifo.remaining = 0;
                ctx.stats.indirect_draws += 1;
                return Ok(());
            }
            ctx.stats.pushbuffer_syncs += 1;
            let synced =
                self.three_d
                    .sync_renderer_ranges(std::slice::from_ref(&span), &[], ctx)?;
            if synced == Flush::Pending {
                self.resume = Some(Resume::Entry(entry));
                return Err(Error::GpuSyncPending);
            }
        }
        let mut pushbuffer = vec![0u8; words as usize * 4];
        ctx.vmm
            .read_into(ctx.mem, address, &mut pushbuffer)
            .map_err(|e| match e {
                Error::Gpu(why) => Error::Gpu(format!("pushbuffer of {words} words: {why}")),
                other => other,
            })?;
        self.run_pushbuffer(&pushbuffer, ctx)
    }

    /// Decode and execute one pushbuffer. An unfinished group continues in the next.
    pub fn run_pushbuffer(&mut self, bytes: &[u8], ctx: &mut ExecCtx) -> Result<()> {
        let words: Vec<u32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        self.run_words(words, 0, ctx)
    }

    /// Execute `words` from `from`; a method that has to wait keeps them for the resume.
    fn run_words(&mut self, words: Vec<u32>, from: usize, ctx: &mut ExecCtx) -> Result<()> {
        for at in from..words.len() {
            match self.run_word(words[at], ctx) {
                Ok(true) => {}
                Ok(false) => break,
                Err(Error::GpuSyncPending) => {
                    self.stopped_at = Some((words, at + 1));
                    return Err(Error::GpuSyncPending);
                }
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }

    /// One pushbuffer word; `false` at the end of the segment.
    fn run_word(&mut self, word: u32, ctx: &mut ExecCtx) -> Result<bool> {
        if self.pfifo.remaining > 0 {
            self.data_word(word, ctx)?;
            return Ok(true);
        }
        if word == 0 {
            // Pushbuffer padding.
            return Ok(true);
        }
        match Command::decode(word)? {
            Command::Methods {
                method,
                subchannel,
                count,
                non_incrementing,
                increment_once,
            } => {
                self.pfifo = Pfifo {
                    method,
                    subchannel,
                    remaining: count,
                    non_incrementing,
                    increment_once,
                };
            }
            Command::Immediate {
                method,
                subchannel,
                arg,
            } => {
                self.method(subchannel, method, arg, true, ctx)?;
            }
            Command::SubDeviceMask => {}
            Command::EndSegment => return Ok(false),
        }
        Ok(true)
    }

    fn data_word(&mut self, word: u32, ctx: &mut ExecCtx) -> Result<()> {
        let method = self.pfifo.method;
        let subchannel = self.pfifo.subchannel;
        self.pfifo.remaining -= 1;
        if !self.pfifo.non_incrementing {
            self.pfifo.method += 1;
        }
        // Increase-once increments after the first word and never again.
        self.pfifo.non_incrementing |= self.pfifo.increment_once;
        let last_call = self.pfifo.remaining == 0;
        self.method(subchannel, method, word, last_call, ctx)
    }

    /// Run one method, naming it in the error if it fails.
    pub fn method(
        &mut self,
        subchannel: u32,
        method: u32,
        arg: u32,
        last_call: bool,
        ctx: &mut ExecCtx,
    ) -> Result<()> {
        self.run_method(subchannel, method, arg, last_call, ctx)
            .map_err(|e| match e {
                Error::Gpu(why) => {
                    let class = self
                        .subchannel_class
                        .get(subchannel as usize)
                        .copied()
                        .unwrap_or(0);
                    Error::Gpu(format!(
                        "class {class:#x} method {method:#x} (arg {arg:#x}): {why}"
                    ))
                }
                other => other,
            })
    }

    fn run_method(
        &mut self,
        subchannel: u32,
        method: u32,
        arg: u32,
        last_call: bool,
        ctx: &mut ExecCtx,
    ) -> Result<()> {
        ctx.stats.methods += 1;
        let slot = subchannel as usize;
        if slot >= SUBCHANNEL_COUNT {
            return Err(Error::Gpu(format!(
                "pfifo: subchannel {} out of range",
                subchannel
            )));
        }
        if method < HOST_METHOD_COUNT {
            return self.host_method(slot, method, arg, ctx);
        }
        let class = self.subchannel_class[slot];
        if ctx.trace {
            crate::traceln!(
                "[gpu] subch{} class={:#x} method={:#05x} arg={:#010x}",
                subchannel,
                class,
                method,
                arg
            );
        }
        match class {
            CLASS_3D => self.three_d.write(method, arg, last_call, ctx),
            // The standalone class shares the 3D class's register file.
            CLASS_INLINE => self.three_d.inline.write(method, arg, ctx),
            // Flush device-resident render targets before a blit reads guest memory.
            CLASS_2D => {
                if method == crate::gpu::engine::twod::Engine2D::LAUNCHES_BLIT {
                    self.two_d.regs.set(method, arg);
                    // A blit the registers cannot describe reports that from `write`.
                    let request = self.two_d.request().ok();
                    let route = match &request {
                        Some(blit) => self.three_d.blit_on_renderer(blit, ctx)?,
                        None => BlitRoute::Flush,
                    };
                    match (route, request) {
                        (BlitRoute::Done, Some(blit)) => {
                            self.two_d.note(&blit, ctx);
                            ctx.stats.copies += 1;
                            return Ok(());
                        }
                        (BlitRoute::GuestMemory, _) => {}
                        (_, Some(blit)) => {
                            let span = |s: &crate::gpu::surface::Surface| {
                                s.addr..s.addr + u64::from(s.size())
                            };
                            let synced = self.three_d.sync_renderer_ranges(
                                &[span(&blit.src)],
                                &[span(&blit.dst)],
                                ctx,
                            )?;
                            self.wait_for(synced, subchannel, method, arg, last_call)?;
                        }
                        (_, None) => {
                            let flushed = self.three_d.flush_renderer(ctx)?;
                            self.wait_for(flushed, subchannel, method, arg, last_call)?;
                        }
                    }
                }
                self.two_d.write(method, arg, ctx)
            }
            CLASS_COPY => {
                if method == crate::gpu::engine::copy::LAUNCH_DMA {
                    self.copy.regs.set(method, arg);
                    // Titles upload constants and textures this way, hundreds of copies a frame.
                    // Only what the copy reads and writes has to come back first: a full flush
                    // would also wait for readbacks asked for other reasons.
                    let synced = match self.copy.touched_ranges(arg) {
                        Some(ranges) if self.three_d.guest_memory_is_current(&ranges, ctx) => {
                            Flush::Done
                        }
                        Some([read, written]) => {
                            self.three_d
                                .sync_renderer_ranges(&[read], &[written], ctx)?
                        }
                        None => self.three_d.flush_renderer(ctx)?,
                    };
                    self.wait_for(synced, subchannel, method, arg, last_call)?;
                }
                self.copy.write(method, arg, ctx)
            }
            CLASS_COMPUTE => {
                if self.compute.write(method, arg, ctx)?
                    && !self.three_d.dispatch_on_device(&self.compute, ctx)?
                {
                    self.software_compute(ctx)?;
                }
                Ok(())
            }
            CLASS_GPFIFO => {
                self.gpfifo_regs.set(method, arg);
                Ok(())
            }
            0 => Err(Error::Gpu(format!(
                "pfifo: method {:#x} on subchannel {} before any class was bound",
                method, subchannel
            ))),
            other => Err(Error::Gpu(format!(
                "pfifo: class {:#x} bound to subchannel {} is not implemented",
                other, subchannel
            ))),
        }
    }

    /// Run a launch set aside first, so only what it touches has to be synced: a flush waits
    /// on every readback in flight, seconds in a browser even for one 32-thread launch.
    fn software_compute(&mut self, ctx: &mut ExecCtx) -> Result<()> {
        self.compute_synced = (Vec::new(), Vec::new());
        self.scouted_software_compute(ctx)
    }

    /// Commit the launch set aside once all it touched is current or synced, syncing what
    /// it touched past that and running it aside again: what it read before might have been
    /// stale, and led it elsewhere. What is synced only grows, so this ends.
    fn scouted_software_compute(&mut self, ctx: &mut ExecCtx) -> Result<()> {
        loop {
            let Some(aside) = self.compute.set_aside(ctx) else {
                return self.flushed_software_compute(ctx);
            };
            let (read, written) = &self.compute_synced;
            let either = joined(read.iter().chain(written).cloned().collect());
            let synced = covers(&either, aside.touched()) && covers(written, aside.written());
            if synced || self.three_d.guest_memory_is_current(aside.touched(), ctx) {
                self.compute.commit(aside, ctx);
                return Ok(());
            }
            let (read, written) = &mut self.compute_synced;
            *read = joined(read.iter().chain(aside.touched()).cloned().collect());
            *written = joined(written.iter().chain(aside.written()).cloned().collect());
            if self.sync_compute(ctx)? == Flush::Pending {
                self.resume = Some(Resume::SyncedCompute);
                return Err(Error::GpuSyncPending);
            }
        }
    }

    /// Wait for [`Channel::compute_synced`], then run the launch aside again.
    fn synced_software_compute(&mut self, ctx: &mut ExecCtx) -> Result<()> {
        if self.sync_compute(ctx)? == Flush::Pending {
            self.resume = Some(Resume::SyncedCompute);
            return Err(Error::GpuSyncPending);
        }
        self.scouted_software_compute(ctx)
    }

    fn sync_compute(&mut self, ctx: &mut ExecCtx) -> Result<Flush> {
        let (read, written) = &self.compute_synced;
        self.three_d.sync_renderer_ranges(read, written, ctx)
    }

    /// Device-resident memory goes back before the CPU reads guest memory for a launch.
    fn flushed_software_compute(&mut self, ctx: &mut ExecCtx) -> Result<()> {
        if self.three_d.flush_renderer(ctx)? == Flush::Pending {
            self.resume = Some(Resume::SoftwareCompute);
            return Err(Error::GpuSyncPending);
        }
        self.compute.run_software(ctx);
        Ok(())
    }

    /// Stop at this method until a sync the backend has not finished lands.
    fn wait_for(
        &mut self,
        synced: Flush,
        subchannel: u32,
        method: u32,
        arg: u32,
        last_call: bool,
    ) -> Result<()> {
        if synced == Flush::Done {
            return Ok(());
        }
        self.resume = Some(Resume::Method {
            subchannel,
            method,
            arg,
            last_call,
        });
        Err(Error::GpuSyncPending)
    }

    /// The channel's host methods, answered on any subchannel.
    fn host_method(&mut self, slot: usize, method: u32, arg: u32, ctx: &mut ExecCtx) -> Result<()> {
        self.gpfifo_regs.set(method, arg);
        match method {
            SET_OBJECT => {
                let class = if arg & !BIND_CLASS_MASK != 0
                    && arg & !(BIND_ENGINE_MASK | BIND_CLASS_MASK) == 0
                {
                    arg & BIND_CLASS_MASK
                } else {
                    arg
                };
                self.subchannel_class[slot] = class;
                if ctx.trace {
                    crate::traceln!("[gpu] subchannel {} bound to class {:#x}", slot, class);
                }
                Ok(())
            }
            GPFIFO_SEMAPHORE => {
                const OPERATION_RELEASE: u32 = 2;
                const RELEASE_SIZE_4_BYTES: u32 = 1;
                if field(arg, 0, 4) != OPERATION_RELEASE {
                    // Acquires are satisfied: a submission completes before the ioctl returns.
                    return Ok(());
                }
                let addr = self.gpfifo_regs.iova(GPFIFO_SEMAPHORE_OFFSET);
                let payload = self.gpfifo_regs.get(GPFIFO_SEMAPHORE_PAYLOAD);
                if field(arg, 24, 24) == RELEASE_SIZE_4_BYTES {
                    ctx.write_u32(addr, payload)?;
                } else {
                    ctx.write_u64(addr, payload as u64)?;
                    ctx.write_u64(addr + 8, ctx.stats.submissions)?;
                }
                Ok(())
            }
            // The long-form release, payload in the argument.
            GPFIFO_SEMAPHORE_RELEASE => {
                let addr = self.gpfifo_regs.iova(GPFIFO_SEMAPHORE_OFFSET);
                ctx.write_u32(addr, arg)
            }
            GPFIFO_SEMAPHORE_ACQUIRE => Ok(()),
            GPFIFO_SYNCPOINT => {
                const OPERATION_INCR: u32 = 1;
                let id = field(arg, 8, 15);
                if field(arg, 0, 0) == OPERATION_INCR {
                    ctx.host1x.increment(id)?;
                }
                Ok(())
            }
            // Nop, cache maintenance and reference counts.
            _ => Ok(()),
        }
    }
}

/// Whether every one of `inner` lies inside one of `outer`, which are merged.
fn covers(outer: &[Range<u64>], inner: &[Range<u64>]) -> bool {
    inner.iter().all(|range| {
        range.is_empty()
            || outer
                .iter()
                .any(|out| out.start <= range.start && range.end <= out.end)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::exec::GpuStats;
    use crate::gpu::renderer::Renderer;
    use crate::gpu::syncpt::Host1x;
    use crate::gpu::vmm::{AddressSpace, SMALL_PAGE_SIZE};
    use crate::mem::Memory;
    use std::ops::Range;

    struct Harness {
        mem: Memory,
        vmm: AddressSpace,
        host1x: Host1x,
        stats: GpuStats,
        base: u64,
    }

    impl Harness {
        fn new() -> Harness {
            let mem = Memory::new();
            mem.map_zero(0x3000_0000, 0x4000).unwrap();
            let mut vmm = AddressSpace::new();
            let base = vmm
                .map(0x3000_0000, 0x4000, 1, 0, SMALL_PAGE_SIZE, 0, 0)
                .unwrap();
            Harness {
                mem,
                vmm,
                host1x: Host1x::new(),
                stats: GpuStats::default(),
                base,
            }
        }

        fn ctx(&mut self) -> ExecCtx<'_> {
            ExecCtx {
                mem: &self.mem,
                vmm: &self.vmm,
                as_id: 0,
                host1x: &mut self.host1x,
                stats: &mut self.stats,
                trace: false,
            }
        }
    }

    fn header(mode: u32, arg: u32, subchannel: u32, method: u32) -> u32 {
        (method & 0x1FFF) | ((subchannel & 7) << 13) | ((arg & 0x1FFF) << 16) | (mode << 29)
    }

    fn pushbuffer(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    #[test]
    fn set_object_binds_a_class_to_a_subchannel() {
        let mut h = Harness::new();
        let mut chan = Channel::new(1, 8);
        let pb = pushbuffer(&[header(3, 1, 0, 0), CLASS_3D]);
        let mut ctx = h.ctx();
        chan.run_pushbuffer(&pb, &mut ctx).unwrap();
        assert_eq!(chan.subchannel_class[0], CLASS_3D);
    }

    #[test]
    fn increasing_mode_walks_consecutive_methods() {
        let mut h = Harness::new();
        let mut chan = Channel::new(1, 8);
        let pb = pushbuffer(&[
            header(3, 1, 0, 0),
            CLASS_3D,
            // Increasing write of four clear-colour registers.
            header(1, 4, 0, 0x360),
            1,
            2,
            3,
            4,
        ]);
        let mut ctx = h.ctx();
        chan.run_pushbuffer(&pb, &mut ctx).unwrap();
        assert_eq!(chan.three_d.regs.get(0x360), 1);
        assert_eq!(chan.three_d.regs.get(0x361), 2);
        assert_eq!(chan.three_d.regs.get(0x362), 3);
        assert_eq!(chan.three_d.regs.get(0x363), 4);
    }

    #[test]
    fn non_increasing_mode_rewrites_one_method() {
        let mut h = Harness::new();
        let mut chan = Channel::new(1, 8);
        let pb = pushbuffer(&[
            header(3, 1, 0, 0),
            CLASS_3D,
            header(3, 3, 0, 0x360),
            7,
            8,
            9,
        ]);
        let mut ctx = h.ctx();
        chan.run_pushbuffer(&pb, &mut ctx).unwrap();
        assert_eq!(chan.three_d.regs.get(0x360), 9);
        assert_eq!(chan.three_d.regs.get(0x361), 0);
    }

    #[test]
    fn increase_once_advances_only_after_the_first_word() {
        let mut h = Harness::new();
        let mut chan = Channel::new(1, 8);
        let pb = pushbuffer(&[
            header(3, 1, 0, 0),
            CLASS_3D,
            header(5, 3, 0, 0x360),
            7,
            8,
            9,
        ]);
        let mut ctx = h.ctx();
        chan.run_pushbuffer(&pb, &mut ctx).unwrap();
        assert_eq!(chan.three_d.regs.get(0x360), 7);
        assert_eq!(chan.three_d.regs.get(0x361), 9);
    }

    #[test]
    fn inline_mode_carries_its_argument_in_the_header() {
        let mut h = Harness::new();
        let mut chan = Channel::new(1, 8);
        let pb = pushbuffer(&[header(3, 1, 0, 0), CLASS_3D, header(4, 0x123, 0, 0x360)]);
        let mut ctx = h.ctx();
        chan.run_pushbuffer(&pb, &mut ctx).unwrap();
        assert_eq!(chan.three_d.regs.get(0x360), 0x123);
    }

    #[test]
    fn a_method_before_set_object_is_an_error() {
        let mut h = Harness::new();
        let mut chan = Channel::new(1, 8);
        let pb = pushbuffer(&[header(1, 1, 0, 0x360), 1]);
        let mut ctx = h.ctx();
        assert!(chan.run_pushbuffer(&pb, &mut ctx).is_err());
    }

    #[test]
    fn a_method_group_finishes_in_the_next_pushbuffer() {
        // The stream is continuous across GPFIFO entries.
        let mut h = Harness::new();
        let mut chan = Channel::new(1, 8);
        let mut ctx = h.ctx();
        chan.run_pushbuffer(&pushbuffer(&[header(3, 1, 0, 0), CLASS_3D]), &mut ctx)
            .unwrap();
        chan.run_pushbuffer(&pushbuffer(&[header(1, 4, 0, 0x360), 1, 2]), &mut ctx)
            .unwrap();
        assert_eq!(chan.three_d.regs.get(0x362), 0, "the group is not done yet");
        chan.run_pushbuffer(&pushbuffer(&[3, 4]), &mut ctx).unwrap();
        assert_eq!(chan.three_d.regs.get(0x360), 1);
        assert_eq!(chan.three_d.regs.get(0x361), 2);
        assert_eq!(chan.three_d.regs.get(0x362), 3);
        assert_eq!(chan.three_d.regs.get(0x363), 4);
    }

    #[test]
    fn a_split_group_keeps_its_increment_mode() {
        let mut h = Harness::new();
        let mut chan = Channel::new(1, 8);
        let mut ctx = h.ctx();
        chan.run_pushbuffer(&pushbuffer(&[header(3, 1, 0, 0), CLASS_3D]), &mut ctx)
            .unwrap();
        chan.run_pushbuffer(&pushbuffer(&[header(5, 3, 0, 0x360), 7]), &mut ctx)
            .unwrap();
        chan.run_pushbuffer(&pushbuffer(&[8, 9]), &mut ctx).unwrap();
        assert_eq!(chan.three_d.regs.get(0x360), 7);
        assert_eq!(chan.three_d.regs.get(0x361), 9);
    }

    #[test]
    fn a_data_word_is_never_read_as_a_header() {
        // A payload that looks like an end-of-segment header still reaches its method.
        let mut h = Harness::new();
        let mut chan = Channel::new(1, 8);
        let pb = pushbuffer(&[
            header(3, 1, 0, 0),
            CLASS_3D,
            header(1, 2, 0, 0x360),
            0xE000_0000,
            7,
        ]);
        let mut ctx = h.ctx();
        chan.run_pushbuffer(&pb, &mut ctx).unwrap();
        assert_eq!(chan.three_d.regs.get(0x360), 0xE000_0000);
        assert_eq!(chan.three_d.regs.get(0x361), 7);
    }

    #[test]
    fn end_of_segment_stops_the_pushbuffer() {
        let mut h = Harness::new();
        let mut chan = Channel::new(1, 8);
        let pb = pushbuffer(&[
            header(3, 1, 0, 0),
            CLASS_3D,
            header(4, 0x11, 0, 0x360),
            header(7, 0, 0, 0),
            header(4, 0x55, 0, 0x360),
        ]);
        let mut ctx = h.ctx();
        chan.run_pushbuffer(&pb, &mut ctx).unwrap();
        assert_eq!(chan.three_d.regs.get(0x360), 0x11);
    }

    #[test]
    fn the_old_method_forms_count_in_eleven_bits() {
        // Modes 0 and 2 use the low two count bits for a second opcode.
        let mut h = Harness::new();
        let mut chan = Channel::new(1, 8);
        let old_increasing = 0x360 | (2 << 18);
        let old_non_increasing = 0x360 | (2 << 18) | (2 << 29);
        let pb = pushbuffer(&[
            header(3, 1, 0, 0),
            CLASS_3D,
            old_increasing,
            1,
            2,
            old_non_increasing,
            3,
            4,
        ]);
        let mut ctx = h.ctx();
        chan.run_pushbuffer(&pb, &mut ctx).unwrap();
        assert_eq!(chan.three_d.regs.get(0x360), 4);
        assert_eq!(chan.three_d.regs.get(0x361), 2);
    }

    #[test]
    fn a_sub_device_mask_header_carries_no_data_words() {
        let mut h = Harness::new();
        let mut chan = Channel::new(1, 8);
        // `use_sub_dev_mask`, then a real command that must still be decoded.
        let pb = pushbuffer(&[
            3 << 16,
            header(3, 1, 0, 0),
            CLASS_3D,
            header(4, 0x55, 0, 0x360),
        ]);
        let mut ctx = h.ctx();
        chan.run_pushbuffer(&pb, &mut ctx).unwrap();
        assert_eq!(chan.three_d.regs.get(0x360), 0x55);
    }

    #[test]
    fn a_reserved_submission_mode_is_an_error() {
        let mut h = Harness::new();
        let mut chan = Channel::new(1, 8);
        let pb = pushbuffer(&[header(6, 1, 0, 0x360), 1]);
        let mut ctx = h.ctx();
        assert!(chan.run_pushbuffer(&pb, &mut ctx).is_err());
    }

    #[test]
    fn host_methods_are_answered_on_any_subchannel() {
        // Host methods work on the 3D subchannel too.
        let mut h = Harness::new();
        let mut chan = Channel::new(1, 8);
        let pb = pushbuffer(&[
            header(3, 1, 0, 0),
            CLASS_3D,
            header(1, 1, 0, GPFIFO_SYNCPOINT),
            1 | (9 << 8),
        ]);
        let mut ctx = h.ctx();
        chan.run_pushbuffer(&pb, &mut ctx).unwrap();
        assert_eq!(h.host1x.read(9).unwrap(), 1);
        assert_eq!(chan.three_d.regs.get(GPFIFO_SYNCPOINT), 0);
    }

    #[test]
    fn set_object_ignores_the_engine_id_above_the_class() {
        let mut h = Harness::new();
        let mut chan = Channel::new(1, 8);
        let pb = pushbuffer(&[header(3, 1, 0, 0), (1 << 16) | CLASS_3D]);
        let mut ctx = h.ctx();
        chan.run_pushbuffer(&pb, &mut ctx).unwrap();
        assert_eq!(chan.subchannel_class[0], CLASS_3D);
    }

    #[test]
    fn the_long_form_semaphore_release_writes_its_argument() {
        let mut h = Harness::new();
        let base = h.base;
        let mut chan = Channel::new(1, 8);
        let pb = pushbuffer(&[
            header(1, 2, 6, GPFIFO_SEMAPHORE_OFFSET),
            (base >> 32) as u32,
            base as u32,
            header(1, 1, 6, GPFIFO_SEMAPHORE_RELEASE),
            0x1234_5678,
        ]);
        let mut ctx = h.ctx();
        chan.run_pushbuffer(&pb, &mut ctx).unwrap();
        assert_eq!(h.mem.read_u32(0x3000_0000).unwrap(), 0x1234_5678);
    }

    #[test]
    fn gpfifo_semaphore_release_writes_memory() {
        let mut h = Harness::new();
        let base = h.base;
        let mut chan = Channel::new(1, 8);
        let pb = pushbuffer(&[
            header(3, 1, 6, 0),
            CLASS_GPFIFO,
            header(1, 3, 6, GPFIFO_SEMAPHORE_OFFSET),
            (base >> 32) as u32,
            base as u32,
            0xCAFE_F00D, // payload (method 0x006)
            header(1, 1, 6, GPFIFO_SEMAPHORE),
            2 | (1 << 24), // Release, four-byte
        ]);
        let mut ctx = h.ctx();
        chan.run_pushbuffer(&pb, &mut ctx).unwrap();
        assert_eq!(h.mem.read_u32(0x3000_0000).unwrap(), 0xCAFE_F00D);
    }

    /// A backend holding the pushbuffer's memory on the device: the words in guest memory are
    /// stale until the second sync, which lands `fresh` there.
    #[derive(Debug)]
    struct HoldsPushbuffer {
        fresh: Vec<u8>,
        syncs: u32,
    }

    impl Renderer for HoldsPushbuffer {
        fn draw(&mut self, _: &Engine3D, _: &mut ExecCtx) -> Result<()> {
            Ok(())
        }

        fn holds_newer(&mut self, _: &[Range<u64>], _: &mut ExecCtx) -> bool {
            self.syncs < 2
        }

        fn clear_color(
            &mut self,
            _: &Engine3D,
            _: &mut ExecCtx,
            _: u32,
            _: u32,
            _: [bool; 4],
        ) -> Result<()> {
            Ok(())
        }

        fn clear_depth_stencil(
            &mut self,
            _: &Engine3D,
            _: &mut ExecCtx,
            _: bool,
            _: bool,
        ) -> Result<()> {
            Ok(())
        }

        fn sync_ranges(
            &mut self,
            read: &[Range<u64>],
            _: &[Range<u64>],
            ctx: &mut ExecCtx,
        ) -> Result<Flush> {
            self.syncs += 1;
            if self.syncs == 1 {
                return Ok(Flush::Pending);
            }
            ctx.write_run(read[0].start, &self.fresh)?;
            Ok(Flush::Done)
        }
    }

    /// Nintendo's indirect draws read their arguments from words a compute launch wrote, which
    /// a backend may still hold: the entry waits for them instead of running stale ones.
    #[test]
    fn a_gpfifo_entry_the_backend_holds_runs_once_its_words_are_back() {
        let mut h = Harness::new();
        let base = h.base;
        let words = |value| pushbuffer(&[header(3, 1, 0, 0), CLASS_3D, header(4, value, 0, 0x360)]);
        let (stale, fresh) = (words(0x11), words(0x55));
        h.ctx().write_run(base, &stale).unwrap();
        let entry = (base & 0xFF_FFFF_FFFC) | ((stale.len() / 4) as u64) << 42;

        let mut chan = Channel::new(1, 8);
        chan.three_d
            .set_renderer(Box::new(HoldsPushbuffer { fresh, syncs: 0 }));
        let fence = NvFence { id: 8, value: 5 };
        let mut ctx = h.ctx();
        assert_eq!(
            chan.submit(&[entry], fence, &mut ctx).unwrap(),
            Submitted::Parked
        );
        assert_eq!(
            chan.three_d.regs.get(0x360),
            0,
            "nothing ran from the stale words"
        );
        assert_eq!(chan.resume(&mut ctx).unwrap(), Submitted::Done);
        assert_eq!(chan.three_d.regs.get(0x360), 0x55);
        assert_eq!(h.host1x.read(8).unwrap(), 5);
    }

    /// What an indirect-drawing backend was asked for: the arguments' and constants' GPU
    /// addresses and the primitive.
    type IndirectDraws = std::rc::Rc<std::cell::RefCell<Vec<(u64, u64, u32)>>>;

    /// Holds `held` newer than guest memory, and draws indirect from it when asked.
    #[derive(Debug)]
    struct DrawsIndirect {
        held: Range<u64>,
        draws: IndirectDraws,
        syncs: std::rc::Rc<std::cell::Cell<u32>>,
    }

    impl Renderer for DrawsIndirect {
        fn draw(&mut self, _: &Engine3D, _: &mut ExecCtx) -> Result<()> {
            Ok(())
        }

        fn holds_newer(&mut self, ranges: &[Range<u64>], _: &mut ExecCtx) -> bool {
            self.syncs.get() == 0
                && ranges
                    .iter()
                    .any(|r| r.start < self.held.end && self.held.start < r.end)
        }

        fn draw_indexed_indirect(
            &mut self,
            engine: &Engine3D,
            args: u64,
            constants: u64,
            _: &mut ExecCtx,
        ) -> Result<bool> {
            self.draws
                .borrow_mut()
                .push((args, constants, engine.last_draw.primitive));
            Ok(true)
        }

        fn clear_color(
            &mut self,
            _: &Engine3D,
            _: &mut ExecCtx,
            _: u32,
            _: u32,
            _: [bool; 4],
        ) -> Result<()> {
            Ok(())
        }

        fn clear_depth_stencil(
            &mut self,
            _: &Engine3D,
            _: &mut ExecCtx,
            _: bool,
            _: bool,
        ) -> Result<()> {
            Ok(())
        }

        fn sync_ranges(
            &mut self,
            _: &[Range<u64>],
            _: &[Range<u64>],
            _: &mut ExecCtx,
        ) -> Result<Flush> {
            self.syncs.set(self.syncs.get() + 1);
            Ok(Flush::Done)
        }
    }

    /// Submit a call of macro 0, a two-word program of its own, whose primitive arrives in one
    /// entry and whose five indirect arguments are a second entry the backend holds. With
    /// `known`, the engine counts the program among its indirect draw macros.
    fn held_indirect_call(known: bool) -> (Channel, Harness, IndirectDraws, u32, u64, u64) {
        let mut h = Harness::new();
        let base = h.base;
        let (args, constants) = (base + 0x100, base + 0x200);
        let call = pushbuffer(&[header(3, 1, 0, 0), CLASS_3D, header(5, 6, 0, 0xE00), 4]);
        h.ctx().write_run(base, &call).unwrap();
        h.ctx()
            .write_run(args, &pushbuffer(&[36, 2, 3, 0, 0]))
            .unwrap();
        // Left there by an earlier call, for this one to clear.
        h.ctx().write_u32(constants + 0x640, 7).unwrap();
        h.ctx().write_u32(constants + 0x644, 9).unwrap();
        let entry = |at: u64, words: usize| (at & 0xFF_FFFF_FFFC) | (words as u64) << 42;
        let entries = [entry(base, call.len() / 4), entry(args, 5)];

        let mut chan = Channel::new(1, 8);
        let engine = &mut chan.three_d;
        // An exit and its delay slot: the call's own program, if it runs.
        engine.macros.push_instruction(0x0000_0091);
        engine.macros.push_instruction(0x0000_0011);
        engine.macros.push_start_address(0);
        if known {
            let hash = engine.macros.program_hash(0, 2).unwrap();
            engine.indexed_indirect_macros.push((2, hash));
        }
        engine.regs.set(0xD1B, u32::MAX);
        // 16-bit indices from `base + 0x300`, to the top of the address space as Nintendo's
        // drivers leave it.
        let indices = base + 0x300;
        engine.regs.set(0x5F2, (indices >> 32) as u32);
        engine.regs.set(0x5F3, indices as u32);
        engine.regs.set(0x5F4, 0xFF);
        engine.regs.set(0x5F5, u32::MAX);
        engine.regs.set(0x5F6, 1);
        engine.regs.set(0x8E0, 0x1000);
        engine.regs.set(0x8E1, (constants >> 32) as u32);
        engine.regs.set(0x8E2, constants as u32);
        engine.regs.set(0x50D, 3);
        let draws = IndirectDraws::default();
        let syncs = std::rc::Rc::new(std::cell::Cell::new(0));
        engine.set_renderer(Box::new(DrawsIndirect {
            held: args..args + 20,
            draws: draws.clone(),
            syncs: syncs.clone(),
        }));
        let fence = NvFence { id: 8, value: 5 };
        let mut ctx = h.ctx();
        assert_eq!(
            chan.submit(&entries, fence, &mut ctx).unwrap(),
            Submitted::Done
        );
        let synced = syncs.get();
        (chan, h, draws, synced, args, constants)
    }

    #[test]
    fn a_known_indirect_macro_draws_from_the_arguments_the_backend_holds() {
        let (chan, mut h, draws, syncs, args, constants) = held_indirect_call(true);
        assert_eq!(*draws.borrow(), [(args, constants + 0x640, 4)]);
        assert_eq!(syncs, 0, "the arguments stayed on the backend");
        assert_eq!(chan.three_d.regs.get(0x50D), 0, "the base vertex is reset");
        let ctx = h.ctx();
        assert_eq!(ctx.read_u32(constants + 0x640).unwrap(), 0);
        assert_eq!(ctx.read_u32(constants + 0x644).unwrap(), 0);
        assert_eq!(chan.three_d.macros.pending_slot(), None);
    }

    #[test]
    fn an_unknown_macro_has_its_held_arguments_brought_back_and_runs() {
        let (chan, _h, draws, syncs, _, _) = held_indirect_call(false);
        assert!(draws.borrow().is_empty());
        assert_eq!(syncs, 1, "the arguments were synced");
        assert_eq!(chan.three_d.regs.get(0x50D), 3, "the program sets nothing");
        assert_eq!(chan.three_d.macros.pending_slot(), None, "the macro ran");
    }

    #[test]
    fn submit_runs_a_pushbuffer_through_a_gpfifo_entry() {
        let mut h = Harness::new();
        let base = h.base;
        let pb = pushbuffer(&[header(3, 1, 0, 0), CLASS_3D, header(4, 0x55, 0, 0x360)]);
        for (i, b) in pb.iter().enumerate() {
            h.mem
                .write_u8(u64::from(0x3000_0000 + i as u32), *b)
                .unwrap();
        }
        let words = (pb.len() / 4) as u64;
        let entry = (base & 0xFF_FFFF_FFFC) | (words << 42);

        let mut chan = Channel::new(1, 8);
        let fence = NvFence { id: 8, value: 5 };
        let mut ctx = h.ctx();
        chan.submit(&[entry], fence, &mut ctx).unwrap();

        assert_eq!(chan.three_d.regs.get(0x360), 0x55);
        assert_eq!(h.host1x.read(8).unwrap(), 5);
        assert_eq!(h.stats.submissions, 1);
    }
}
