//! The GPU's command processor and display: the channels' engines, the backend lent to them,
//! and the layers the screen is composited from. [`Gpu`](super::Gpu) hands it work with guest
//! addresses already resolved and its own copy of each address space, so it needs none of
//! the driver's state and can run apart from it.

use super::channel::{self, Channel};
use super::exec::{ExecCtx, GpuStats};
use super::queue::{lock, Command, Published, Queue};
use super::surface::{self, Layout};
use super::syncpt::{NvFence, Syncpoints};
use super::vmm::AddressSpace;
use super::{
    activity, buffer_layout, display_color_format, engine, pipeline, renderer, DisplayBuffer,
    Framebuffer, TRANSFORM_FLIP_H, TRANSFORM_FLIP_V, TRANSFORM_ROT_90,
};
use crate::mem::{AddressSpace as GuestMemory, Memory};
use crate::{Error, Result};
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::Ordering;
use std::sync::Arc;

/// Log work that failed where no caller is waiting for the answer.
fn report_failure(what: &str, error: &Error) {
    crate::trace::emit_at(
        crate::trace::Level::Error,
        &format!("[gpu] {what} failed: {error}"),
    );
}

/// A submission stopped at a method waiting for the backend, and the fence it retires to.
#[derive(Debug)]
struct Parked {
    channel: u32,
    entries: Vec<u64>,
    mem: GuestMemory,
    fence: NvFence,
}

/// A frame presented before the surfaces it drew into came back from the device.
#[derive(Debug)]
struct PendingPresent {
    layer: u64,
    mem: GuestMemory,
    buffer: DisplayBuffer,
    /// Where the buffer's plane is in `mem`.
    base: u64,
    /// The [`Executor::frames_landed`] generation it waits for.
    generation: u64,
}

#[derive(Debug)]
pub struct Executor {
    /// The counters work raises as it finishes, shared with the driver.
    points: Arc<Syncpoints>,
    /// What the driver reads of this side without waiting on it.
    published: Arc<Published>,
    activity: activity::GpuActivity,
    channels: HashMap<u32, Channel>,
    /// The driver's address spaces as of the last work handed over.
    spaces: HashMap<u32, AddressSpace>,
    /// The session's one backend, lent to whichever channel is executing.
    renderer: Box<dyn renderer::Renderer>,
    /// Handed to each renderer installed, so a replaced device keeps measuring.
    device_timing: renderer::DeviceTiming,
    /// Handed to each renderer installed, so a replaced device keeps filtering.
    post_filter: renderer::PostFilter,
    /// The channel the backend was last lent to, whose address space a flush uses.
    last_channel: Option<u32>,
    stats: GpuStats,
    /// The screen: every layer composited bottom to top.
    framebuffer: Arc<Framebuffer>,
    /// Each presenting process's last frame by layer, lowest first. A layer alone on
    /// screen keeps its pixels in `framebuffer` and an empty entry here.
    layers: std::collections::BTreeMap<u64, Framebuffer>,
    /// The buffer each layer's last frame was shown from, and where its plane is, for layers
    /// whose frame the backend showed straight from the device and so has no pixels on the CPU.
    device_shown: HashMap<u64, (DisplayBuffer, u64)>,
    /// The memory of each process that has presented, by layer.
    layer_mem: HashMap<u64, GuestMemory>,
    /// Frames waiting for their surfaces to come back from the device, oldest first.
    pending_present: VecDeque<PendingPresent>,
    /// Reused between frames to avoid a per-frame allocation.
    scan_out: Vec<u8>,
    parked: Option<Parked>,
}

impl Executor {
    pub fn new(points: Arc<Syncpoints>, published: Arc<Published>) -> Executor {
        Executor {
            points,
            published,
            activity: activity::GpuActivity::default(),
            channels: HashMap::new(),
            spaces: HashMap::new(),
            renderer: Box::new(renderer::Software),
            device_timing: renderer::DeviceTiming::Off,
            post_filter: renderer::PostFilter::Off,
            last_channel: None,
            stats: GpuStats::default(),
            framebuffer: Arc::default(),
            layers: std::collections::BTreeMap::new(),
            device_shown: HashMap::new(),
            layer_mem: HashMap::new(),
            pending_present: VecDeque::new(),
            scan_out: Vec::new(),
            parked: None,
        }
    }

    /// An executor for the work in `queue`, raising its syncpoints and publishing into it.
    pub fn serving(queue: &Queue) -> Executor {
        Executor::new(Arc::clone(&queue.points), Arc::clone(&queue.published))
    }

    /// A channel opened by process `owner`, signalling `syncpt`.
    pub fn open_channel(&mut self, id: u32, owner: u64, syncpt: u32) {
        let mut channel = Channel::new(id, syncpt);
        channel.owner = owner;
        self.channels.insert(id, channel);
    }

    #[cfg(test)]
    pub(crate) fn channel(&self, id: u32) -> Option<&Channel> {
        self.channels.get(&id)
    }

    pub fn close_channel(&mut self, id: u32) {
        self.channels.remove(&id);
    }

    pub fn bind_channel(&mut self, id: u32, as_id: u32) {
        if let Some(channel) = self.channels.get_mut(&id) {
            channel.as_id = Some(as_id);
        }
    }

    /// Replace this side's copy of address space `as_id`.
    pub fn set_space(&mut self, as_id: u32, space: AddressSpace) {
        self.spaces.insert(as_id, space);
    }

    /// Drop an address space and whatever the backend holds for it.
    pub fn close_space(&mut self, as_id: u32) {
        self.spaces.remove(&as_id);
        self.renderer.address_space_closed(as_id);
    }

    /// The answer to a submission while one is parked: `None` when nothing is, `Some(None)`
    /// to be asked again, `Some(Some(fence))` once the parked submission, asked again with
    /// the same channel and entries, has finished.
    pub fn resume(&mut self, channel_id: u32, entries: &[u64]) -> Result<Option<Option<NvFence>>> {
        let Some(parked) = &self.parked else {
            return Ok(None);
        };
        if !self.parked_alive() {
            self.parked = None;
            return Ok(None);
        }
        if parked.channel != channel_id || parked.entries != entries {
            return Ok(Some(None));
        }
        let fence = parked.fence;
        Ok(Some(self.resume_parked()?.then_some(fence)))
    }

    /// Whether the parked submission's channel is still open and stopped.
    fn parked_alive(&self) -> bool {
        self.parked.as_ref().is_some_and(|parked| {
            self.channels
                .get(&parked.channel)
                .is_some_and(|chan| chan.is_parked())
        })
    }

    /// Run the parked submission on from where it stopped; `true` once it has finished, or
    /// when nothing is parked.
    fn resume_parked(&mut self) -> Result<bool> {
        if !self.parked_alive() {
            self.parked = None;
            return Ok(true);
        }
        let Some(parked) = &self.parked else {
            return Ok(true);
        };
        let (channel, mem) = (parked.channel, parked.mem.clone());
        let done = self.on_channel(channel, &mem, |chan, ctx| chan.resume(ctx))?;
        if done == channel::Submitted::Parked {
            return Ok(false);
        }
        self.parked = None;
        Ok(true)
    }

    /// Run a submission that retires to `fence`; `None` when it parked, to be asked again
    /// through [`Executor::resume`].
    pub fn submit(
        &mut self,
        channel_id: u32,
        mem: &GuestMemory,
        entries: &[u64],
        fence: NvFence,
    ) -> Result<Option<NvFence>> {
        let submitted = self.on_channel(channel_id, mem, |chan, ctx| {
            chan.submit(entries, fence, ctx)
        })?;
        if submitted == channel::Submitted::Parked {
            self.parked = Some(Parked {
                channel: channel_id,
                entries: entries.to_vec(),
                mem: mem.clone(),
                fence,
            });
            return Ok(None);
        }
        Ok(Some(fence))
    }

    /// Whether a submission is parked on a channel in address space `as_id`.
    pub fn parked_in(&self, as_id: u32) -> bool {
        self.parked.as_ref().is_some_and(|parked| {
            self.channels
                .get(&parked.channel)
                .is_some_and(|chan| chan.is_parked() && chan.as_id == Some(as_id))
        })
    }

    /// Run what `queue` held when called, in order, unless a submission parks waiting for the
    /// backend; that one runs on first next time, so nothing overtakes it. What the driver
    /// queues meanwhile waits for the next drain, so a title that queues faster than its work
    /// runs cannot keep the caller from painting. Then present the frames that have landed and
    /// publish what the driver reads. `true` while work waits on the device, so the caller
    /// drains again once the device has had time to answer.
    pub fn drain(&mut self, queue: &Queue) -> bool {
        let mut budget = queue.len();
        loop {
            match self.resume_parked() {
                Ok(true) => {}
                Ok(false) => break,
                Err(e) => {
                    self.parked = None;
                    report_failure("a parked submission", &e);
                }
            }
            if budget == 0 {
                break;
            }
            let Some(command) = queue.pop() else {
                break;
            };
            budget -= 1;
            if let Err(e) = self.apply(command) {
                report_failure("queued GPU work", &e);
            }
        }
        self.complete_pending_present();
        self.publish();
        self.parked.is_some() || !self.pending_present.is_empty()
    }

    /// Carry out one command from the driver.
    pub fn apply(&mut self, command: Command) -> Result<()> {
        match command {
            Command::OpenChannel { id, owner, syncpt } => self.open_channel(id, owner, syncpt),
            Command::CloseChannel(id) => self.close_channel(id),
            Command::BindChannel { id, as_id } => self.bind_channel(id, as_id),
            Command::SetSpace { as_id, space } => self.set_space(as_id, *space),
            Command::CloseSpace(as_id) => self.close_space(as_id),
            Command::Submit {
                channel,
                mem,
                entries,
                fence,
            } => {
                self.submit(channel, &mem, &entries, fence)?;
            }
            Command::Present {
                layer,
                mem,
                buffer,
                base,
            } => self.present_when_landed(layer, &mem, &buffer, base)?,
            Command::ForgetBuffer(id) => self.forget_buffer(id),
            Command::RemoveLayer(layer) => self.remove_layer(layer),
            Command::ForceSoftware(on) => self.force_software(on),
            Command::DeviceTiming(timing) => self.set_device_timing(timing),
            Command::PostFilter(filter) => self.set_post_filter(filter),
            Command::ShowOnDevice => {
                self.show_on_device();
            }
            Command::BlankDeviceScreen => {
                self.blank_device_screen();
            }
            Command::Report => *lock(&self.published.report) = self.renderer_report(),
        }
        Ok(())
    }

    /// Make the screen, counters, activity and the device's state known to the driver.
    pub fn publish(&mut self) {
        let published = Arc::clone(&self.published);
        {
            let mut shown = lock(&published.framebuffer);
            if !Arc::ptr_eq(&shown, &self.framebuffer) {
                *shown = Arc::clone(&self.framebuffer);
            }
        }
        *lock(&published.stats) = self.stats;
        let mut activity = self.take_activity();
        lock(&published.activity).absorb(&mut activity);
        let lost = self.renderer.lost().map(str::to_owned);
        let mut published_lost = lock(&published.lost);
        if *published_lost != lost {
            *published_lost = lost;
        }
        published
            .has_screen
            .store(self.renderer.has_screen(), Ordering::Relaxed);
    }

    /// Run `f` on a channel with the backend lent to it, in the channel's address space.
    fn on_channel<T>(
        &mut self,
        channel_id: u32,
        mem: &Memory,
        f: impl FnOnce(&mut Channel, &mut ExecCtx) -> Result<T>,
    ) -> Result<T> {
        let chan = self
            .channels
            .get_mut(&channel_id)
            .ok_or_else(|| Error::Gpu(format!("gpu: submit on unknown channel {}", channel_id)))?;
        let as_id = chan.as_id.ok_or_else(|| {
            Error::Gpu(format!("gpu: channel {} has no address space", channel_id))
        })?;
        let vmm = self.spaces.get(&as_id).ok_or_else(|| {
            Error::Gpu(format!(
                "gpu: channel {} bound to missing address space {}",
                channel_id, as_id
            ))
        })?;
        let mut ctx = ExecCtx {
            mem,
            vmm,
            as_id,
            host1x: &self.points,
            stats: &mut self.stats,
            trace: crate::trace::enabled(crate::trace::Trace::Gpu),
        };
        // Lent for the submission and taken back even on a fault.
        chan.three_d.swap_renderer(&mut self.renderer);
        let result = f(chan, &mut ctx);
        chan.three_d.swap_renderer(&mut self.renderer);
        self.last_channel = Some(channel_id);
        result
    }

    /// Everything drawn, cleared, copied, presented and refused since the last call.
    pub fn take_activity(&mut self) -> activity::GpuActivity {
        let mut all = std::mem::take(&mut self.activity);
        for channel in self.channels.values_mut() {
            all.absorb(&mut channel.three_d.activity);
            all.absorb(&mut channel.three_d.inline.activity);
            all.absorb(&mut channel.two_d.activity);
            all.absorb(&mut channel.copy.activity);
            all.absorb(&mut channel.compute.activity);
            all.absorb(&mut channel.compute.inline.activity);
        }
        all
    }

    /// Replaces the default [`renderer::Software`].
    pub fn set_renderer(&mut self, renderer: Box<dyn renderer::Renderer>) {
        self.renderer = renderer;
        self.renderer.set_device_timing(self.device_timing);
        self.renderer.set_post_filter(self.post_filter);
    }

    /// See [`renderer::Renderer::force_software`].
    pub fn force_software(&mut self, on: bool) {
        self.renderer.force_software(on);
    }

    /// See [`renderer::Renderer::set_device_timing`].
    pub fn set_device_timing(&mut self, timing: renderer::DeviceTiming) {
        self.device_timing = timing;
        self.renderer.set_device_timing(timing);
    }

    /// See [`renderer::Renderer::set_post_filter`].
    pub fn set_post_filter(&mut self, filter: renderer::PostFilter) {
        self.post_filter = filter;
        self.renderer.set_post_filter(filter);
    }

    /// See [`renderer::Renderer::report`].
    pub fn renderer_report(&self) -> String {
        crate::json::object(|o| self.renderer.report(o))
    }

    /// The renderer's report fields, into an object the caller adds to.
    pub fn write_renderer_report(&self, out: &mut crate::json::Object) {
        self.renderer.report(out);
    }

    /// Why the renderer's device was lost, once it has been.
    pub fn renderer_lost(&self) -> Option<&str> {
        self.renderer.lost()
    }

    /// Process `owner`'s channel that last submitted, or any of its channels still holding
    /// an address space.
    fn flush_channel(&self, owner: u64) -> Option<u32> {
        let usable = |id: u32| {
            self.channels.get(&id).is_some_and(|channel| {
                channel.owner == owner
                    && channel
                        .as_id
                        .is_some_and(|as_id| self.spaces.contains_key(&as_id))
            })
        };
        if self.last_channel.is_some_and(usable) {
            return self.last_channel;
        }
        self.channels.keys().copied().find(|&id| usable(id))
    }

    /// Writes back what the backend holds for process `owner`, whose memory is `mem`, so
    /// the next reader of a render target sees it.
    pub fn flush_renderers(&mut self, owner: u64, mem: &Memory) -> Result<renderer::Flush> {
        self.on_flush_channel(owner, mem, renderer::Flush::Done, |three_d, ctx| {
            three_d.flush_renderer(ctx)
        })
    }

    /// Starts getting the frame process `owner` presented back from the backend, its
    /// display buffer at `scanout` when that has memory.
    pub fn submit_frame(
        &mut self,
        owner: u64,
        mem: &Memory,
        scanout: Option<u64>,
    ) -> Result<renderer::Submit> {
        self.on_flush_channel(owner, mem, renderer::Submit::Done, |three_d, ctx| {
            three_d.submit_frame(ctx, scanout)
        })
    }

    /// The newest generation of [`Executor::submit_frame`] whose surfaces are in `mem`.
    pub fn frames_landed(&mut self, owner: u64, mem: &Memory) -> Result<u64> {
        self.on_flush_channel(owner, mem, u64::MAX, |three_d, ctx| {
            three_d.frames_landed(ctx)
        })
    }

    /// Runs `f` on the 3D engine of `owner`'s flush channel, or answers `none` without one.
    fn on_flush_channel<T>(
        &mut self,
        owner: u64,
        mem: &Memory,
        none: T,
        f: impl FnOnce(&mut engine::threed::Engine3D, &mut ExecCtx) -> Result<T>,
    ) -> Result<T> {
        let Some(channel_id) = self.flush_channel(owner) else {
            return Ok(none);
        };
        let channel = self
            .channels
            .get_mut(&channel_id)
            .expect("flush_channel returns a channel that exists");
        let as_id = channel
            .as_id
            .expect("flush_channel checks the address space");
        let vmm = self
            .spaces
            .get(&as_id)
            .expect("flush_channel checks the address space");
        channel.three_d.swap_renderer(&mut self.renderer);
        let mut ctx = ExecCtx {
            mem,
            vmm,
            as_id,
            host1x: &self.points,
            stats: &mut self.stats,
            trace: crate::trace::enabled(crate::trace::Trace::Gpu),
        };
        let out = f(&mut channel.three_d, &mut ctx);
        channel.three_d.swap_renderer(&mut self.renderer);
        out
    }

    /// Scan-out: convert a display surface on `layer` to RGBA8888 and composite the screen.
    /// `base` is where the buffer's plane is in `mem`.
    pub fn present(
        &mut self,
        layer: u64,
        mem: &Memory,
        buffer: &DisplayBuffer,
        base: u64,
    ) -> Result<()> {
        self.activity.note(
            activity::Kind::Present,
            base,
            u64::from(buffer.nvmap_id),
            1,
            false,
            || {
                format!(
                    "nvmap {} at cpu {base:#x} {}x{} fmt {:#x} layout {} pitch {}",
                    buffer.nvmap_id,
                    buffer.width,
                    buffer.height,
                    buffer.color_format,
                    buffer.layout,
                    buffer.pitch
                )
            },
        );
        if crate::trace::enabled(crate::trace::Trace::Gpu)
            || crate::trace::enabled(crate::trace::Trace::Present)
        {
            crate::traceln!(
                "[gpu] present frame={} nvmap={} offset={:#x} -> cpu {:#x} {}x{} fmt={:#x} \
                 layout={} pitch={} crop={:?} transform={:#x}",
                self.frames(),
                buffer.nvmap_id,
                buffer.offset,
                base,
                buffer.width,
                buffer.height,
                buffer.color_format,
                buffer.layout,
                buffer.pitch,
                buffer.crop,
                buffer.transform
            );
        }
        let format = display_color_format(buffer.color_format)?;
        let layout = buffer_layout(buffer)?;
        let bpp = format.bytes_per_pixel;
        let width_bytes = match layout {
            Layout::Pitch { pitch } => pitch,
            Layout::BlockLinear { .. } => buffer.width * bpp,
        };

        let srgb = format.is_srgb();
        let shuffle = format.host_shuffle();
        let to8 = |v: f32| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u32;

        // The whole surface in one page-table walk, into a buffer reused between frames.
        let swizzled = layout.layer_stride(width_bytes, buffer.height) as usize;
        let mut raw_bytes = std::mem::take(&mut self.scan_out);
        raw_bytes.resize(swizzled, 0);
        let held = mem.read_into(base, &mut raw_bytes[..swizzled]).is_ok();

        let flip_v = buffer.transform & TRANSFORM_FLIP_V != 0;
        let flip_h = buffer.transform & TRANSFORM_FLIP_H != 0;
        if buffer.transform & TRANSFORM_ROT_90 != 0 {
            return Err(Error::Gpu(format!(
                "present: no rotation for queue transform {:#x}",
                buffer.transform
            )));
        }

        // Only the window the producer queued.
        let (crop_x, crop_y, out_width, out_height) =
            buffer.crop.window(buffer.width, buffer.height);

        let mut pixels = Vec::with_capacity((out_width * out_height) as usize);
        // The surface row each image row comes from.
        let surface_row = |row: u32| crop_y + if flip_v { out_height - 1 - row } else { row };

        // Fast path for 32-bit shuffle formats: row and column swizzle halves are computed once.
        let mut scanned = false;
        if let Some(shuffle) = shuffle.filter(|_| held && bpp == 4) {
            let columns: Vec<u32> = (0..out_width)
                .map(|x| layout.column_offset((crop_x + x) * bpp))
                .collect();
            let rows: Vec<u32> = (0..out_height)
                .map(|row| layout.row_offset(surface_row(row), width_bytes))
                .collect();
            let furthest = u64::from(rows.iter().copied().max().unwrap_or(0))
                + u64::from(columns.iter().copied().max().unwrap_or(0))
                + u64::from(bpp);
            if furthest <= swizzled as u64 && swizzled >= 4 {
                // `furthest` bounds every offset; the slice lets the compiler drop per-read checks.
                let scan = &raw_bytes[..swizzled];
                let last = scan.len() - 4;
                for &row_offset in &rows {
                    let row_start = pixels.len();
                    pixels.extend(columns.iter().map(|&column| {
                        let at = ((row_offset + column) as usize).min(last);
                        shuffle.apply(u32::from_le_bytes(
                            scan[at..at + 4].try_into().expect("four bytes"),
                        ))
                    }));
                    if flip_h {
                        pixels[row_start..].reverse();
                    }
                }
                scanned = true;
            }
        }

        let rows_left = if scanned { 0 } else { out_height };
        for row in 0..rows_left {
            let y = surface_row(row);
            let row_start = pixels.len();
            // Swizzled once per contiguous run rather than per pixel.
            let mut x = 0;
            while x < out_width {
                let (offset, run) = layout.run_at((crop_x + x) * bpp, y, width_bytes);
                let addr = base.wrapping_add(u64::from(offset));
                let count = (run / bpp).clamp(1, out_width - x);
                let run_bytes = offset as usize..(offset + count * bpp) as usize;
                if let Some(shuffle) = shuffle.filter(|_| held && run_bytes.end <= swizzled) {
                    // A shuffle is always 8 bits per channel.
                    pixels.extend(
                        raw_bytes[run_bytes]
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .map(|b| shuffle.apply(u32::from_le_bytes(*b))),
                    );
                    x += count;
                    continue;
                }
                for i in 0..count {
                    let at = (offset + i * bpp) as usize;
                    let raw = match (held, at + bpp as usize <= swizzled) {
                        (true, true) if bpp == 4 => u128::from(u32::from_le_bytes(
                            raw_bytes[at..at + 4].try_into().expect("four bytes"),
                        )),
                        (true, true) if bpp == 2 => u128::from(u16::from_le_bytes(
                            raw_bytes[at..at + 2].try_into().expect("two bytes"),
                        )),
                        _ => mem.read_le(addr.wrapping_add(u64::from(i * bpp)), bpp)?,
                    };
                    // Shuffle formats are already the canvas word; others decode through linear light.
                    if let Some(shuffle) = shuffle {
                        pixels.push(shuffle.apply(raw as u32));
                        continue;
                    }
                    let mut rgba = format.decode(raw)?;
                    if srgb {
                        for c in rgba.iter_mut().take(3) {
                            *c = surface::linear_to_srgb(*c);
                        }
                    }
                    pixels.push(
                        to8(rgba[0])
                            | (to8(rgba[1]) << 8)
                            | (to8(rgba[2]) << 16)
                            | (to8(rgba[3]) << 24),
                    );
                }
                x += count;
            }
            if flip_h {
                pixels[row_start..].reverse();
            }
        }
        self.scan_out = raw_bytes;
        self.device_shown.remove(&layer);
        self.show(
            layer,
            Framebuffer {
                width: out_width,
                height: out_height,
                pixels,
            },
        );
        self.count_frame();
        Ok(())
    }

    /// Present `buffer` straight from the backend when it owns the screen and holds the surface,
    /// so the frame never goes through guest memory. `false`: it has to be read from there.
    /// `base` is where the buffer's plane is in `mem`.
    pub fn present_on_device(
        &mut self,
        layer: u64,
        mem: &Memory,
        buffer: &DisplayBuffer,
        base: u64,
    ) -> Result<bool> {
        if !self.renderer.has_screen()
            || !self.layers.keys().all(|&other| other == layer)
            || buffer.transform & TRANSFORM_ROT_90 != 0
        {
            return Ok(false);
        }
        let (Ok(color), Ok(layout)) = (
            display_color_format(buffer.color_format),
            buffer_layout(buffer),
        ) else {
            return Ok(false);
        };
        let Ok(format) = pipeline::color_format(color) else {
            return Ok(false);
        };
        let crop = buffer.crop.window(buffer.width, buffer.height);
        let shot = renderer::ScanOut {
            addr: base,
            format,
            layout,
            width: buffer.width,
            height: buffer.height,
            crop,
            flip_h: buffer.transform & TRANSFORM_FLIP_H != 0,
            flip_v: buffer.transform & TRANSFORM_FLIP_V != 0,
        };
        if !self.on_flush_channel(layer, mem, false, |three_d, ctx| {
            three_d.scan_out(ctx, &shot)
        })? {
            return Ok(false);
        }
        self.layers.insert(layer, Framebuffer::default());
        self.device_shown.insert(layer, (*buffer, base));
        self.framebuffer = Arc::new(Framebuffer {
            width: crop.2,
            height: crop.3,
            pixels: Vec::new(),
        });
        self.count_frame();
        Ok(true)
    }

    /// Takes the layers other than `layer` whose last frame only the device has, with the
    /// buffer each was shown from and where its plane is: a layer drawn over them has to blend
    /// with their pixels.
    pub fn take_device_shown_below(&mut self, layer: u64) -> Vec<(u64, DisplayBuffer, u64)> {
        let below: Vec<u64> = self
            .device_shown
            .keys()
            .copied()
            .filter(|other| *other != layer)
            .collect();
        below
            .into_iter()
            .filter_map(|other| {
                let (buffer, base) = self.device_shown.remove(&other)?;
                Some((other, buffer, base))
            })
            .collect()
    }

    /// Present `buffer`, whose plane is at `base` in `mem`, on `layer` now, or once the
    /// surfaces its frame drew into have come back from the device. Frames present in the
    /// order they were submitted.
    pub fn present_when_landed(
        &mut self,
        layer: u64,
        mem: &GuestMemory,
        buffer: &DisplayBuffer,
        base: u64,
    ) -> Result<()> {
        use renderer::Submit;
        self.layer_mem.insert(layer, mem.clone());
        self.complete_pending_present();
        // A layer over one the device showed needs that one's pixels: bring its frame back first.
        for (other, shown, shown_at) in self.take_device_shown_below(layer) {
            let Some(other_mem) = self.layer_mem.get(&other).cloned() else {
                continue;
            };
            match self.submit_frame(other, &other_mem, Some(shown_at))? {
                Submit::Done => self.present(other, &other_mem, &shown, shown_at)?,
                Submit::Queued(generation) => self.pending_present.push_back(PendingPresent {
                    layer: other,
                    mem: other_mem,
                    buffer: shown,
                    base: shown_at,
                    generation,
                }),
                Submit::Full => {}
            }
        }
        if self.pending_present.is_empty() && self.present_on_device(layer, mem, buffer, base)? {
            if crate::trace::enabled(crate::trace::Trace::Nv) {
                crate::traceln!("[vi] presented frame {} on the device", self.frames());
            }
            return Ok(());
        }
        match self.submit_frame(layer, mem, Some(base))? {
            Submit::Done => {
                self.present(layer, mem, buffer, base)?;
                if crate::trace::enabled(crate::trace::Trace::Nv) {
                    crate::traceln!("[vi] presented frame {}", self.frames());
                }
            }
            Submit::Queued(generation) => self.pending_present.push_back(PendingPresent {
                layer,
                mem: mem.clone(),
                buffer: *buffer,
                base,
                generation,
            }),
            Submit::Full => {}
        }
        Ok(())
    }

    /// Present the queued frames whose surfaces have come back, oldest first.
    pub fn complete_pending_present(&mut self) {
        while let Some(pending) = self.pending_present.front() {
            let (layer, mem, generation) = (pending.layer, pending.mem.clone(), pending.generation);
            match self.frames_landed(layer, &mem) {
                Ok(landed) if landed >= generation => {
                    let pending = self.pending_present.pop_front().expect("the front entry");
                    if let Err(e) = self.present(layer, &mem, &pending.buffer, pending.base) {
                        crate::trace::emit_at(
                            crate::trace::Level::Error,
                            &format!("[vi] the deferred present failed: {e}"),
                        );
                    }
                }
                Ok(_) => return,
                Err(e) => {
                    // Drop the frame rather than stall the display.
                    self.pending_present.pop_front();
                    crate::trace::emit_at(
                        crate::trace::Level::Error,
                        &format!("[vi] the deferred readback failed: {e}"),
                    );
                }
            }
        }
    }

    /// Drop the frames waiting to present nvmap object `nvmap_id`, which the guest freed while
    /// they were in flight.
    pub fn forget_buffer(&mut self, nvmap_id: u32) {
        self.pending_present
            .retain(|pending| pending.buffer.nvmap_id != nvmap_id);
    }

    /// Show the composited frame on the backend's screen, when it has one.
    pub fn show_on_device(&mut self) -> bool {
        self.renderer.show_pixels(&self.framebuffer)
    }

    /// Blank the backend's screen, when it has one.
    pub fn blank_device_screen(&mut self) -> bool {
        self.renderer.show_pixels(&Framebuffer {
            width: 1,
            height: 1,
            pixels: vec![0xFF00_0000],
        })
    }

    /// Whether the backend owns the screen.
    pub fn device_has_screen(&self) -> bool {
        self.renderer.has_screen()
    }

    /// Frames presented since the title started.
    pub fn frames(&self) -> u64 {
        self.published.frames.load(Ordering::Acquire)
    }

    fn count_frame(&self) {
        self.published.frames.fetch_add(1, Ordering::AcqRel);
    }

    /// The screen as last composited.
    pub fn framebuffer(&self) -> &Arc<Framebuffer> {
        &self.framebuffer
    }

    pub fn stats(&self) -> &GpuStats {
        &self.stats
    }

    /// Put `frame` on `layer` and composite the screen.
    fn show(&mut self, layer: u64, frame: Framebuffer) {
        if self.layers.keys().all(|&other| other == layer) {
            self.layers.insert(layer, Framebuffer::default());
            self.framebuffer = Arc::new(frame);
            return;
        }
        if let Some(alone) = self
            .layers
            .values_mut()
            .find(|other| other.pixels.is_empty())
        {
            let mut below = Arc::unwrap_or_clone(std::mem::take(&mut self.framebuffer));
            // A frame the backend showed from the device has no pixels here to blend over.
            below
                .pixels
                .resize((below.width * below.height) as usize, 0xFF00_0000);
            *alone = below;
        }
        self.layers.insert(layer, frame);
        self.composite();
    }

    /// Take `layer` off the screen, as when its process ends.
    pub fn remove_layer(&mut self, layer: u64) {
        self.device_shown.remove(&layer);
        self.layer_mem.remove(&layer);
        self.pending_present
            .retain(|pending| pending.layer != layer);
        if self.layers.remove(&layer).is_none() {
            return;
        }
        match self.layers.len() {
            0 => {}
            1 => {
                let alone = self.layers.values_mut().next().expect("one layer");
                self.framebuffer = Arc::new(std::mem::take(alone));
            }
            _ => self.composite(),
        }
        self.count_frame();
    }

    /// Blend every layer, lowest first, over the largest one's extent.
    fn composite(&mut self) {
        let width = self.layers.values().map(|l| l.width).max().unwrap_or(0);
        let height = self.layers.values().map(|l| l.height).max().unwrap_or(0);
        let mut pixels = vec![0u32; (width * height) as usize];
        for layer in self.layers.values() {
            for y in 0..layer.height {
                let src = &layer.pixels[(y * layer.width) as usize..][..layer.width as usize];
                let dst = &mut pixels[(y * width) as usize..][..layer.width as usize];
                for (d, &s) in dst.iter_mut().zip(src) {
                    *d = blend_over(s, *d);
                }
            }
        }
        self.framebuffer = Arc::new(Framebuffer {
            width,
            height,
            pixels,
        });
    }
}

/// `src` over `dst`, RGBA8888 with red in the low byte.
fn blend_over(src: u32, dst: u32) -> u32 {
    let alpha = src >> 24;
    match alpha {
        255 => src,
        0 => dst,
        _ => {
            let channel = |shift: u32| {
                let s = (src >> shift) & 0xFF;
                let d = (dst >> shift) & 0xFF;
                ((s * alpha + d * (255 - alpha) + 127) / 255) << shift
            };
            let out_alpha = alpha + (dst >> 24) * (255 - alpha) / 255;
            channel(0) | channel(8) | channel(16) | (out_alpha << 24)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::engine::threed::Engine3D;
    use crate::gpu::{Crop, NV_LAYOUT_BLOCK_LINEAR};

    /// A frame the backend showed itself leaves a layer with dimensions and no pixels, and a
    /// second layer has to blend over something.
    #[test]
    fn a_layer_over_a_frame_shown_from_the_device_blends_over_black() {
        const RED: u32 = 0xFF00_00FF;
        let mut exec = Executor::new(Arc::default(), Arc::default());
        exec.layers.insert(1, Framebuffer::default());
        exec.framebuffer = Arc::new(Framebuffer {
            width: 16,
            height: 8,
            pixels: Vec::new(),
        });
        let mem = Memory::new();
        for y in 0..8 {
            for x in 0..16 {
                let at = 0x4000_0000 + surface::gob_offset(x * 4, y);
                mem.write_u32(u64::from(at), RED).unwrap();
            }
        }
        let buffer = DisplayBuffer {
            nvmap_id: 1,
            offset: 0,
            width: 16,
            height: 8,
            pitch: 64,
            layout: NV_LAYOUT_BLOCK_LINEAR,
            block_height_log2: 0,
            color_format: 0x0100_5321_20,
            transform: 0,
            crop: Crop::ALL,
        };
        exec.present(2, &mem, &buffer, 0x4000_0000).unwrap();
        assert_eq!(exec.framebuffer.pixels.len(), 16 * 8);
        assert!(exec.framebuffer.pixels.iter().all(|&p| p == RED));
    }

    /// A backend whose every frame shown makes the driver queue another, as a title does that
    /// presents faster than its frames are shown.
    #[derive(Debug)]
    struct Requeues {
        queue: Arc<Queue>,
        shown: Arc<std::sync::atomic::AtomicU32>,
    }

    impl renderer::Renderer for Requeues {
        fn draw(&mut self, _: &Engine3D, _: &mut ExecCtx) -> Result<()> {
            Ok(())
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

        fn show_pixels(&mut self, _: &Framebuffer) -> bool {
            self.shown.fetch_add(1, Ordering::SeqCst);
            self.queue.push(Command::ShowOnDevice);
            true
        }
    }

    #[test]
    fn a_drain_leaves_what_is_queued_while_it_runs_to_the_next() {
        let queue = Arc::new(Queue::default());
        let shown = Arc::<std::sync::atomic::AtomicU32>::default();
        let mut exec = Executor::serving(&queue);
        exec.set_renderer(Box::new(Requeues {
            queue: Arc::clone(&queue),
            shown: Arc::clone(&shown),
        }));
        queue.push(Command::ShowOnDevice);

        exec.drain(&queue);
        assert_eq!(shown.load(Ordering::SeqCst), 1);
        assert!(!queue.is_empty(), "the frame queued meanwhile ran too");

        exec.drain(&queue);
        assert_eq!(shown.load(Ordering::SeqCst), 2);
    }
}
