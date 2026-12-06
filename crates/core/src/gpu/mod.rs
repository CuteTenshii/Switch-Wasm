//! GM20B (Tegra X1 Maxwell) GPU model.
//!
//! [`nvmap`] is the memory-object table, [`vmm`] the GMMU, [`syncpt`] host1x, [`channel`] the
//! command processor with the [`engine`] classes behind it, and [`nvdrv`] the driver the guest
//! talks to. Everything the GPU touches lives in the same [`Memory`] the CPU runs from.

pub mod activity;
pub mod bcn;
pub mod channel;
pub mod compute;
pub mod engine;
pub mod exec;
pub mod macro_engine;
pub mod multimedia;
pub mod nvdrv;
pub mod nvmap;
pub mod pipeline;
pub mod qmd;
pub mod raster;
pub mod renderer;
pub mod shader;
pub mod surface;
pub mod syncpt;
pub mod testing;
pub mod texture;
pub mod upload;
pub mod vmm;

use crate::mem::Memory;
use crate::{Error, Result};
use channel::Channel;
use exec::{ExecCtx, GpuStats};
use nvmap::NvMap;
use std::collections::HashMap;
use surface::{ColorFormat, Layout};
use syncpt::{Host1x, NvFence};
use vmm::AddressSpace;

/// An image ready for display, as `0xAABBGGRR` pixels.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Framebuffer {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u32>,
}

impl Framebuffer {
    pub fn is_empty(&self) -> bool {
        self.width == 0 || self.height == 0
    }
}

/// A surface handed to the display, from an `NvGraphicBuffer` plane.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DisplayBuffer {
    /// nvmap object id, not a handle.
    pub nvmap_id: u32,
    /// Byte offset of the plane inside the nvmap object.
    pub offset: u32,
    pub width: u32,
    pub height: u32,
    /// Row stride in bytes; only meaningful for a pitch-linear buffer.
    pub pitch: u32,
    /// `NvLayout`: 1 = pitch, 3 = block-linear.
    pub layout: u32,
    pub block_height_log2: u32,
    /// Low byte of `NvColorFormat` is bits-per-pixel; the whole value selects the channel order.
    pub color_format: u64,
    /// `NATIVE_WINDOW_TRANSFORM_*` bits: how the image is stored versus shown.
    pub transform: u32,
    /// Which part of the surface is the image.
    pub crop: Crop,
}

/// The `Rect` a producer queues: the window of the surface that is the frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Crop {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

impl Crop {
    pub const ALL: Crop = Crop {
        left: 0,
        top: 0,
        right: 0,
        bottom: 0,
    };

    /// Android calls a rectangle with no area empty.
    pub fn is_empty(&self) -> bool {
        self.right <= self.left || self.bottom <= self.top
    }

    /// `(x, y, width, height)` against the surface, clamped since the rectangle is guest data.
    pub fn window(&self, width: u32, height: u32) -> (u32, u32, u32, u32) {
        if self.is_empty() {
            return (0, 0, width, height);
        }
        let x = (self.left.max(0) as u32).min(width);
        let y = (self.top.max(0) as u32).min(height);
        let right = (self.right.max(0) as u32).min(width);
        let bottom = (self.bottom.max(0) as u32).min(height);
        // Off the surface entirely: show the whole thing.
        if right <= x || bottom <= y {
            return (0, 0, width, height);
        }
        (x, y, right - x, bottom - y)
    }
}

pub const TRANSFORM_FLIP_H: u32 = 0x01;
pub const TRANSFORM_FLIP_V: u32 = 0x02;
/// Not applied: it would change the frame's shape.
pub const TRANSFORM_ROT_90: u32 = 0x04;

pub const NV_LAYOUT_PITCH: u32 = 1;
pub const NV_LAYOUT_BLOCK_LINEAR: u32 = 3;

#[derive(Debug)]
pub struct Gpu {
    activity: activity::GpuActivity,
    pub nvmap: NvMap,
    pub host1x: Host1x,
    pub address_spaces: HashMap<u32, AddressSpace>,
    pub channels: HashMap<u32, Channel>,
    /// The session's one backend, lent to whichever channel is executing.
    renderer: Box<dyn renderer::Renderer>,
    /// Handed to each renderer installed, so a replaced device keeps measuring.
    device_timing: renderer::DeviceTiming,
    /// Handed to each renderer installed, so a replaced device keeps filtering.
    post_filter: renderer::PostFilter,
    /// The channel the backend was last lent to, whose address space a flush uses.
    last_channel: Option<u32>,
    pub stats: GpuStats,
    /// The screen: every layer composited bottom to top.
    pub framebuffer: Framebuffer,
    /// Each presenting process's last frame by layer, lowest first. A layer alone on
    /// screen keeps its pixels in `framebuffer` and an empty entry here.
    layers: std::collections::BTreeMap<u64, Framebuffer>,
    /// The buffer each layer's last frame was shown from, for layers whose frame the backend
    /// showed straight from the device and so has no pixels on the CPU.
    device_shown: HashMap<u64, DisplayBuffer>,
    /// Reused between frames to avoid a per-frame allocation.
    scan_out: Vec<u8>,
    pub frames: u64,
    next_as_id: u32,
    next_channel_id: u32,
    /// The submission a channel parked, by channel and entries, and the fence it retires to.
    parked: Option<(u32, Vec<u64>, NvFence)>,
}

impl Default for Gpu {
    fn default() -> Self {
        Gpu::new()
    }
}

impl Gpu {
    pub fn new() -> Gpu {
        Gpu {
            activity: activity::GpuActivity::default(),
            nvmap: NvMap::new(),
            host1x: Host1x::new(),
            address_spaces: HashMap::new(),
            channels: HashMap::new(),
            renderer: Box::new(renderer::Software),
            device_timing: renderer::DeviceTiming::Off,
            post_filter: renderer::PostFilter::Off,
            last_channel: None,
            stats: GpuStats::default(),
            framebuffer: Framebuffer::default(),
            layers: std::collections::BTreeMap::new(),
            device_shown: HashMap::new(),
            scan_out: Vec::new(),
            frames: 0,
            next_as_id: 1,
            next_channel_id: 1,
            parked: None,
        }
    }

    pub fn create_address_space(&mut self) -> u32 {
        let id = self.next_as_id;
        self.next_as_id += 1;
        self.address_spaces.insert(id, AddressSpace::new());
        id
    }

    pub fn address_space_mut(&mut self, id: u32) -> Result<&mut AddressSpace> {
        self.address_spaces
            .get_mut(&id)
            .ok_or_else(|| Error::Gpu(format!("gpu: no address space {}", id)))
    }

    /// Create a channel with its own host1x syncpoint.
    /// Drop an address space and whatever the backend holds for it.
    pub fn close_address_space(&mut self, as_id: u32) {
        self.address_spaces.remove(&as_id);
        self.renderer.address_space_closed(as_id);
    }

    /// A channel for process `owner`.
    pub fn create_channel(&mut self, owner: u64) -> Result<u32> {
        let id = self.next_channel_id;
        self.next_channel_id += 1;
        let syncpt = self.host1x.allocate()?;
        let mut channel = Channel::new(id, syncpt);
        channel.owner = owner;
        self.channels.insert(id, channel);
        Ok(id)
    }

    pub fn channel_mut(&mut self, id: u32) -> Result<&mut Channel> {
        self.channels
            .get_mut(&id)
            .ok_or_else(|| Error::Gpu(format!("gpu: no channel {}", id)))
    }

    /// Runs the GPFIFO submission to completion, so the returned fence is already expired.
    /// Run a submission, answering its fence; `None` when it has to be asked again later, a
    /// parked submission not yet finished or another submission in its way. The same call
    /// asked again runs on from where it parked, so nothing runs twice and nothing overtakes.
    pub fn submit(
        &mut self,
        channel_id: u32,
        mem: &Memory,
        entries: &[u64],
        increments: u32,
    ) -> Result<Option<NvFence>> {
        if let Some((parked_on, parked_entries, fence)) = self.parked.clone() {
            let alive = self
                .channels
                .get(&parked_on)
                .is_some_and(|chan| chan.is_parked());
            if !alive {
                self.parked = None;
            } else if parked_on == channel_id && parked_entries == entries {
                let done = self.on_channel(channel_id, mem, |chan, ctx| chan.resume(ctx))?;
                if done == channel::Submitted::Parked {
                    return Ok(None);
                }
                self.parked = None;
                return Ok(Some(fence));
            } else {
                return Ok(None);
            }
        }
        let syncpt = {
            let chan = self.channels.get(&channel_id).ok_or_else(|| {
                Error::Gpu(format!("gpu: submit on unknown channel {}", channel_id))
            })?;
            chan.syncpt
        };
        let value = self.host1x.incr_max(syncpt, increments.max(1))?;
        let fence = NvFence { id: syncpt, value };
        let submitted = self.on_channel(channel_id, mem, |chan, ctx| {
            chan.submit(entries, fence, ctx)
        })?;
        if submitted == channel::Submitted::Parked {
            self.parked = Some((channel_id, entries.to_vec(), fence));
            return Ok(None);
        }
        Ok(Some(fence))
    }

    /// Whether a submission is parked on a channel in address space `as_id`.
    pub fn parked_in(&self, as_id: u32) -> bool {
        self.parked.as_ref().is_some_and(|(channel_id, _, _)| {
            self.channels
                .get(channel_id)
                .is_some_and(|chan| chan.is_parked() && chan.as_id == Some(as_id))
        })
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
        let vmm = self.address_spaces.get(&as_id).ok_or_else(|| {
            Error::Gpu(format!(
                "gpu: channel {} bound to missing address space {}",
                channel_id, as_id
            ))
        })?;
        let mut ctx = ExecCtx {
            mem,
            vmm,
            as_id,
            host1x: &mut self.host1x,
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
                        .is_some_and(|as_id| self.address_spaces.contains_key(&as_id))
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

    /// Starts getting the frame process `owner` presented back from the backend.
    pub fn submit_frame(
        &mut self,
        owner: u64,
        mem: &Memory,
        buffer: &DisplayBuffer,
    ) -> Result<renderer::Submit> {
        let scanout = self
            .nvmap
            .by_id(buffer.nvmap_id)
            .filter(|handle| handle.allocated)
            .map(|handle| handle.cpu_addr.wrapping_add(u64::from(buffer.offset)));
        self.on_flush_channel(owner, mem, renderer::Submit::Done, |three_d, ctx| {
            three_d.submit_frame(ctx, scanout)
        })
    }

    /// The newest generation of [`Gpu::submit_frame`] whose surfaces are in `mem`.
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
            .address_spaces
            .get(&as_id)
            .expect("flush_channel checks the address space");
        channel.three_d.swap_renderer(&mut self.renderer);
        let mut ctx = ExecCtx {
            mem,
            vmm,
            as_id,
            host1x: &mut self.host1x,
            stats: &mut self.stats,
            trace: crate::trace::enabled(crate::trace::Trace::Gpu),
        };
        let out = f(&mut channel.three_d, &mut ctx);
        channel.three_d.swap_renderer(&mut self.renderer);
        out
    }

    /// Scan-out: convert a display surface on `layer` to RGBA8888 and composite the screen.
    pub fn present(&mut self, layer: u64, mem: &Memory, buffer: &DisplayBuffer) -> Result<()> {
        let handle = self.nvmap.by_id(buffer.nvmap_id).ok_or_else(|| {
            Error::Gpu(format!(
                "present: no nvmap object with id {}",
                buffer.nvmap_id
            ))
        })?;
        if !handle.allocated {
            return Err(Error::Gpu(format!(
                "present: nvmap object {} has no memory yet",
                buffer.nvmap_id
            )));
        }
        let base = handle.cpu_addr.wrapping_add(u64::from(buffer.offset));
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
                self.frames,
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
        self.frames += 1;
        Ok(())
    }

    /// Present `buffer` straight from the backend when it owns the screen and holds the surface,
    /// so the frame never goes through guest memory. `false`: it has to be read from there.
    pub fn present_on_device(
        &mut self,
        layer: u64,
        mem: &Memory,
        buffer: &DisplayBuffer,
    ) -> Result<bool> {
        if !self.renderer.has_screen()
            || !self.layers.keys().all(|&other| other == layer)
            || buffer.transform & TRANSFORM_ROT_90 != 0
        {
            return Ok(false);
        }
        let Some(handle) = self.nvmap.by_id(buffer.nvmap_id).filter(|h| h.allocated) else {
            return Ok(false);
        };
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
            addr: handle.cpu_addr.wrapping_add(u64::from(buffer.offset)),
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
        self.device_shown.insert(layer, *buffer);
        self.framebuffer = Framebuffer {
            width: crop.2,
            height: crop.3,
            pixels: Vec::new(),
        };
        self.frames += 1;
        Ok(true)
    }

    /// Takes the layers other than `layer` whose last frame only the device has, with the
    /// buffer each was shown from: a layer drawn over them has to blend with their pixels.
    pub fn take_device_shown_below(&mut self, layer: u64) -> Vec<(u64, DisplayBuffer)> {
        let below: Vec<u64> = self
            .device_shown
            .keys()
            .copied()
            .filter(|other| *other != layer)
            .collect();
        below
            .into_iter()
            .filter_map(|other| Some((other, self.device_shown.remove(&other)?)))
            .collect()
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

    /// Put `frame` on `layer` and composite the screen.
    fn show(&mut self, layer: u64, frame: Framebuffer) {
        if self.layers.keys().all(|&other| other == layer) {
            self.layers.insert(layer, Framebuffer::default());
            self.framebuffer = frame;
            return;
        }
        if let Some(alone) = self
            .layers
            .values_mut()
            .find(|other| other.pixels.is_empty())
        {
            let mut below = std::mem::take(&mut self.framebuffer);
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
        if self.layers.remove(&layer).is_none() {
            return;
        }
        match self.layers.len() {
            0 => {}
            1 => {
                let alone = self.layers.values_mut().next().expect("one layer");
                self.framebuffer = std::mem::take(alone);
            }
            _ => self.composite(),
        }
        self.frames += 1;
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
        self.framebuffer = Framebuffer {
            width,
            height,
            pixels,
        };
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

/// How `buffer`'s texels are laid out in memory.
fn buffer_layout(buffer: &DisplayBuffer) -> Result<Layout> {
    match buffer.layout {
        NV_LAYOUT_PITCH => Ok(Layout::Pitch {
            pitch: buffer.pitch,
        }),
        NV_LAYOUT_BLOCK_LINEAR => Ok(Layout::BlockLinear {
            block_height_gobs: 1 << buffer.block_height_log2,
            block_depth_gobs: 1,
        }),
        other => Err(Error::Gpu(format!("present: unsupported NvLayout {other}"))),
    }
}

/// `NvColorFormat` to the equivalent Maxwell colour surface format.
fn display_color_format(nv_format: u64) -> Result<ColorFormat> {
    let raw = match nv_format {
        0x01_0053_2120 => 0xD5, // A8B8G8R8    -> RGBA8Unorm
        0x02_0053_2120 => 0xD6, // A8B8G8R8_sRGB
        0x01_0A53_2120 => 0xF9, // X8B8G8R8    -> RGBX8Unorm
        0x02_0A53_2120 => 0xFA, // X8B8G8R8_sRGB
        0x01_060A_2120 => 0xCF, // B8G8R8A8    -> BGRA8Unorm
        0x01_00D1_2120 => 0xCF, // A8R8G8B8
        0x01_0A0A_2120 => 0xE6, // B8G8R8X8    -> BGRX8Unorm
        0x01_0688_2120 => 0xD5, // R8G8B8A8
        0x01_0053_2020 => 0xD1, // A2B10G10R10 -> RGB10A2Unorm
        0x01_060A_2320 => 0xDF, // B10G10R10A2 -> BGR10A2Unorm
        0x01_0A88_1210 => 0xE8, // R5G6B5      -> 16-bit 565, red in the high bits
        0x01_0053_1410 => 0xE9, // A1B5G5R5    -> BGR5A1Unorm
        0x01_0A88_1810 => 0xF8, // R5G5B5X1    -> BGR5X1Unorm
        other => {
            return Err(Error::Gpu(format!(
                "present: unsupported NvColorFormat {:#x}",
                other
            )))
        }
    };
    ColorFormat::from_raw(raw)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::vmm::SMALL_PAGE_SIZE;

    #[test]
    fn channels_get_distinct_syncpoints() {
        let mut gpu = Gpu::new();
        let a = gpu.create_channel(1).unwrap();
        let b = gpu.create_channel(1).unwrap();
        let syncpt_a = gpu.channel_mut(a).unwrap().syncpt;
        let syncpt_b = gpu.channel_mut(b).unwrap().syncpt;
        assert_ne!(syncpt_a, syncpt_b);
    }

    /// A named backend that counts its flushes.
    #[derive(Debug)]
    struct Stub {
        flushes: std::rc::Rc<std::cell::Cell<u32>>,
    }

    impl renderer::Renderer for Stub {
        fn draw(
            &mut self,
            _engine: &crate::gpu::engine::threed::Engine3D,
            _ctx: &mut ExecCtx,
        ) -> Result<()> {
            Ok(())
        }

        fn clear_color(
            &mut self,
            _engine: &crate::gpu::engine::threed::Engine3D,
            _ctx: &mut ExecCtx,
            _target: u32,
            _layer: u32,
            _channels: [bool; 4],
        ) -> Result<()> {
            Ok(())
        }

        fn clear_depth_stencil(
            &mut self,
            _engine: &crate::gpu::engine::threed::Engine3D,
            _ctx: &mut ExecCtx,
            _depth: bool,
            _stencil: bool,
        ) -> Result<()> {
            Ok(())
        }

        fn flush(&mut self, _ctx: &mut ExecCtx) -> Result<renderer::Flush> {
            self.flushes.set(self.flushes.get() + 1);
            Ok(renderer::Flush::Done)
        }
    }

    /// The backend belongs to the `Gpu`, not a channel: titles open several and close them.
    #[test]
    fn the_backend_outlives_more_channels_and_a_close() {
        let mut gpu = Gpu::new();
        let first = gpu.create_channel(1).unwrap();
        gpu.set_renderer(Box::new(ScreenStub));
        for _ in 0..3 {
            gpu.create_channel(1).unwrap();
        }
        assert!(
            gpu.renderer.has_screen(),
            "three more channels do not displace the backend"
        );
        gpu.channels.remove(&first);
        assert!(
            gpu.renderer.has_screen(),
            "closing the channel it was installed on does not take it away"
        );
    }

    /// A backend that owns the screen and shows whatever it is asked to.
    #[derive(Debug)]
    struct ScreenStub;

    impl renderer::Renderer for ScreenStub {
        fn draw(
            &mut self,
            _engine: &crate::gpu::engine::threed::Engine3D,
            _ctx: &mut ExecCtx,
        ) -> Result<()> {
            Ok(())
        }

        fn clear_color(
            &mut self,
            _engine: &crate::gpu::engine::threed::Engine3D,
            _ctx: &mut ExecCtx,
            _target: u32,
            _layer: u32,
            _channels: [bool; 4],
        ) -> Result<()> {
            Ok(())
        }

        fn clear_depth_stencil(
            &mut self,
            _engine: &crate::gpu::engine::threed::Engine3D,
            _ctx: &mut ExecCtx,
            _depth: bool,
            _stencil: bool,
        ) -> Result<()> {
            Ok(())
        }

        fn has_screen(&self) -> bool {
            true
        }

        fn scan_out(&mut self, _ctx: &mut ExecCtx, _shot: &renderer::ScanOut) -> Result<bool> {
            Ok(true)
        }
    }

    /// A frame the backend shows itself is not in guest memory, so a layer drawn over it has to
    /// ask for it, once; a frame read from guest memory is nobody's to ask for.
    #[test]
    fn a_layer_shown_from_the_device_is_handed_over_once_and_forgotten_by_a_cpu_present() {
        let mut gpu = Gpu::new();
        gpu.set_renderer(Box::new(ScreenStub));
        let as_id = gpu.create_address_space();
        let channel = gpu.create_channel(1).unwrap();
        gpu.channel_mut(channel).unwrap().as_id = Some(as_id);
        let handle = gpu.nvmap.create(0x1000);
        gpu.nvmap
            .alloc(handle, 0, 0, 0x1000, 0, 0x4000_0000)
            .unwrap();
        let buffer = DisplayBuffer {
            nvmap_id: gpu.nvmap.get(handle).unwrap().id,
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
        let mem = Memory::new();
        mem.write_u32(0x4000_0000, 0).unwrap();

        assert!(gpu.present_on_device(1, &mem, &buffer).unwrap());
        assert_eq!((gpu.framebuffer.width, gpu.framebuffer.height), (16, 8));
        assert!(gpu.framebuffer.pixels.is_empty());
        assert_eq!(gpu.frames, 1);

        assert!(
            gpu.take_device_shown_below(1).is_empty(),
            "not below itself"
        );
        assert_eq!(gpu.take_device_shown_below(2), vec![(1, buffer)]);
        assert!(
            gpu.take_device_shown_below(2).is_empty(),
            "handed over once"
        );

        assert!(gpu.present_on_device(1, &mem, &buffer).unwrap());
        gpu.present(1, &mem, &buffer).unwrap();
        assert!(
            gpu.take_device_shown_below(2).is_empty(),
            "a CPU present puts the pixels on the CPU"
        );
    }

    /// A backend that runs no compute and holds `held`, counting its flushes and keeping the
    /// ranges it is asked to sync, landing each sync the second time it is asked.
    #[derive(Debug)]
    struct Holding {
        held: std::ops::Range<u64>,
        flushes: std::rc::Rc<std::cell::Cell<u32>>,
        synced: std::rc::Rc<std::cell::RefCell<Vec<SyncedRanges>>>,
    }

    type SyncedRanges = (Vec<std::ops::Range<u64>>, Vec<std::ops::Range<u64>>);

    impl renderer::Renderer for Holding {
        fn draw(
            &mut self,
            _engine: &crate::gpu::engine::threed::Engine3D,
            _ctx: &mut ExecCtx,
        ) -> Result<()> {
            Ok(())
        }

        fn clear_color(
            &mut self,
            _engine: &crate::gpu::engine::threed::Engine3D,
            _ctx: &mut ExecCtx,
            _target: u32,
            _layer: u32,
            _channels: [bool; 4],
        ) -> Result<()> {
            Ok(())
        }

        fn clear_depth_stencil(
            &mut self,
            _engine: &crate::gpu::engine::threed::Engine3D,
            _ctx: &mut ExecCtx,
            _depth: bool,
            _stencil: bool,
        ) -> Result<()> {
            Ok(())
        }

        fn guest_memory_is_current(
            &mut self,
            ranges: &[std::ops::Range<u64>],
            _ctx: &mut ExecCtx,
        ) -> bool {
            ranges
                .iter()
                .all(|r| r.end <= self.held.start || self.held.end <= r.start)
        }

        fn flush(&mut self, _ctx: &mut ExecCtx) -> Result<renderer::Flush> {
            self.flushes.set(self.flushes.get() + 1);
            Ok(renderer::Flush::Done)
        }

        fn sync_ranges(
            &mut self,
            read: &[std::ops::Range<u64>],
            written: &[std::ops::Range<u64>],
            _ctx: &mut ExecCtx,
        ) -> Result<renderer::Flush> {
            let mut synced = self.synced.borrow_mut();
            synced.push((read.to_vec(), written.to_vec()));
            Ok(if synced.len() % 2 == 1 {
                renderer::Flush::Pending
            } else {
                renderer::Flush::Done
            })
        }
    }

    /// A launch the backend leaves to the software dispatch syncs only what it reads or stores
    /// of the memory the backend holds, never flushing it whole, and stores the same either way.
    #[test]
    fn a_software_launch_syncs_only_what_it_touches_of_what_the_backend_holds() {
        use crate::gpu::engine::compute::{SEND_PCAS_A, SEND_SIGNALING_PCAS_B, SET_PROGRAM_REGION};
        use crate::gpu::engine::CLASS_COMPUTE;
        use crate::gpu::testing::{indexed_store_program, store_bank, write_launch};
        const LAUNCH_AT: u64 = 0x1000;
        const OUTPUT_AT: u64 = 0x6000;
        const CPU: u64 = 0x3000_0000;

        let run = |held: std::ops::Range<u64>| {
            let mut gpu = Gpu::new();
            let mem = Memory::new();
            mem.map_zero(CPU, 0x8000).unwrap();
            let as_id = gpu.create_address_space();
            let base = gpu
                .address_space_mut(as_id)
                .unwrap()
                .map(CPU, 0x8000, 1, 0, SMALL_PAGE_SIZE, 0, 0)
                .unwrap();
            let (launch, output) = (base + LAUNCH_AT, base + OUTPUT_AT);
            let program_region = {
                let mut host1x = crate::gpu::syncpt::Host1x::new();
                let mut stats = crate::gpu::exec::GpuStats::default();
                let mut ctx = ExecCtx {
                    mem: &mem,
                    vmm: &gpu.address_spaces[&as_id],
                    as_id,
                    host1x: &mut host1x,
                    stats: &mut stats,
                    trace: false,
                };
                let engine = write_launch(
                    &mut ctx,
                    launch,
                    &indexed_store_program(),
                    [2, 1, 1],
                    [4, 1, 1],
                    &store_bank(output, 8),
                );
                engine.program_region()
            };
            let words = [
                header(1, 1, 0, 0),
                CLASS_COMPUTE,
                header(1, 2, 0, SET_PROGRAM_REGION),
                (program_region >> 32) as u32,
                program_region as u32,
                header(1, 1, 0, SEND_PCAS_A),
                (launch >> 8) as u32,
                header(1, 1, 0, SEND_SIGNALING_PCAS_B),
                0,
            ];
            for (index, &word) in words.iter().enumerate() {
                mem.write_u32(CPU + index as u64 * 4, word).unwrap();
            }
            let flushes = std::rc::Rc::new(std::cell::Cell::new(0));
            let synced = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
            let shifted = base + held.start..base + held.end;
            gpu.set_renderer(Box::new(Holding {
                held: shifted,
                flushes: flushes.clone(),
                synced: synced.clone(),
            }));
            let id = gpu.create_channel(1).unwrap();
            gpu.channel_mut(id).unwrap().as_id = Some(as_id);
            let entry = base | ((words.len() as u64) << 42);
            let mut fence = gpu.submit(id, &mem, &[entry], 1).unwrap();
            let mut submits = 1;
            while fence.is_none() {
                submits += 1;
                assert!(submits < 10, "the launch never ran");
                fence = gpu.submit(id, &mem, &[entry], 1).unwrap();
            }
            let stored: Vec<u32> = (0..8)
                .map(|word| mem.read_u32(CPU + OUTPUT_AT + word * 4).unwrap())
                .collect();
            let synced = synced.borrow().clone();
            (flushes.get(), synced, stored, base + OUTPUT_AT)
        };

        let (flushes, synced, stored, _) = run(0x7000..0x8000);
        assert_eq!(flushes, 0, "flushed for memory the launch never touched");
        assert!(synced.is_empty(), "synced memory the backend does not hold");
        assert!(
            stored.iter().any(|&word| word != 0),
            "the launch stored nothing"
        );

        let (flushes, synced, stored_over, output) = run(OUTPUT_AT..OUTPUT_AT + 0x100);
        assert_eq!(flushes, 0, "flushed the backend whole");
        let (_, written) = synced.last().expect("a sync of what it stores to");
        assert!(
            written
                .iter()
                .any(|range| range.start <= output && output + 32 <= range.end),
            "{written:x?} does not cover the output at {output:#x}"
        );
        assert!(
            written
                .iter()
                .all(|range| range.end - range.start <= 0x1000),
            "synced more than the page it stores to: {written:x?}"
        );
        assert_eq!(stored, stored_over);
    }

    /// One pushbuffer command word, the encoding [`channel::Command`] decodes.
    fn header(mode: u32, arg: u32, subchannel: u32, method: u32) -> u32 {
        (method & 0x1FFF) | ((subchannel & 7) << 13) | ((arg & 0x1FFF) << 16) | (mode << 29)
    }

    /// A title drawing through its second channel still reaches the backend,
    /// and the backend is back on the `Gpu` afterwards.
    #[test]
    fn a_later_channel_reaches_the_backend() {
        let mut gpu = Gpu::new();
        let mem = Memory::new();
        mem.map_zero(0x3000_0000, 0x1000).unwrap();
        let as_id = gpu.create_address_space();
        let gpu_va = gpu
            .address_space_mut(as_id)
            .unwrap()
            .map(0x3000_0000, 0x1000, 1, 0, SMALL_PAGE_SIZE, 0, 0)
            .unwrap();

        // A copy flushes the 3D engine's surfaces first, so this submission must reach the backend.
        let words = [
            header(3, 1, 0, 0),
            crate::gpu::engine::CLASS_COPY,
            header(3, 1, 0, crate::gpu::engine::copy::LAUNCH_DMA),
            0,
        ];
        for (index, &word) in words.iter().enumerate() {
            mem.write_u32(u64::from(0x3000_0000 + index as u32 * 4), word)
                .unwrap();
        }

        let flushes = std::rc::Rc::new(std::cell::Cell::new(0));
        gpu.set_renderer(Box::new(Stub {
            flushes: flushes.clone(),
        }));
        let _first = gpu.create_channel(1).unwrap();
        let second = gpu.create_channel(1).unwrap();
        gpu.channel_mut(second).unwrap().as_id = Some(as_id);

        let entry = gpu_va | ((words.len() as u64) << 42);
        gpu.submit(second, &mem, &[entry], 1).unwrap();
        assert_eq!(
            flushes.get(),
            1,
            "the submission on the second channel reached the backend"
        );
        gpu.submit(second, &mem, &[entry], 1).unwrap();
        assert_eq!(
            flushes.get(),
            2,
            "the backend came back off the channel it was lent to"
        );
    }

    /// A backend whose flush lands only after it has answered `Pending` `left` times.
    #[derive(Debug)]
    pub(crate) struct Landing {
        pub(crate) left: u32,
    }

    impl renderer::Renderer for Landing {
        fn draw(
            &mut self,
            _engine: &crate::gpu::engine::threed::Engine3D,
            _ctx: &mut ExecCtx,
        ) -> Result<()> {
            Ok(())
        }

        fn clear_color(
            &mut self,
            _engine: &crate::gpu::engine::threed::Engine3D,
            _ctx: &mut ExecCtx,
            _target: u32,
            _layer: u32,
            _channels: [bool; 4],
        ) -> Result<()> {
            Ok(())
        }

        fn clear_depth_stencil(
            &mut self,
            _engine: &crate::gpu::engine::threed::Engine3D,
            _ctx: &mut ExecCtx,
            _depth: bool,
            _stencil: bool,
        ) -> Result<()> {
            Ok(())
        }

        fn flush(&mut self, _ctx: &mut ExecCtx) -> Result<renderer::Flush> {
            if self.left == 0 {
                return Ok(renderer::Flush::Done);
            }
            self.left -= 1;
            Ok(renderer::Flush::Pending)
        }
    }

    /// A copy whose flush is still landing parks its submission: what came before it ran once,
    /// nothing after it runs, and no other submission overtakes, until the same call is asked
    /// again after the readbacks land.
    #[test]
    fn a_submission_waiting_for_readbacks_runs_on_from_where_it_stopped() {
        use crate::gpu::engine::copy::{LAUNCH_DMA, LINE_LENGTH_IN, OFFSET_IN};
        use crate::gpu::engine::CLASS_COPY;
        const SYNCPOINT: u32 = 0x1D;
        let mut gpu = Gpu::new();
        let mem = Memory::new();
        mem.map_zero(0x3000_0000, 0x3000).unwrap();
        let as_id = gpu.create_address_space();
        let base = gpu
            .address_space_mut(as_id)
            .unwrap()
            .map(0x3000_0000, 0x3000, 1, 0, SMALL_PAGE_SIZE, 0, 0)
            .unwrap();
        let (src, dst) = (base + 0x1000, base + 0x2000);
        mem.write_u32(0x3000_1000, 0xAABB_CCDD).unwrap();
        let counted = gpu.host1x.allocate().unwrap();
        let increment = 1 | (counted << 8);
        let words = [
            header(1, 1, 0, SYNCPOINT),
            increment,
            header(1, 1, 1, 0),
            CLASS_COPY,
            // The source's address, then the destination's.
            header(1, 4, 1, OFFSET_IN),
            (src >> 32) as u32,
            src as u32,
            (dst >> 32) as u32,
            dst as u32,
            header(1, 1, 1, LINE_LENGTH_IN),
            4,
            // A single pitch-linear line.
            header(1, 1, 1, LAUNCH_DMA),
            // Non-pipelined.
            2 | (1 << 7) | (1 << 8),
            header(1, 1, 0, SYNCPOINT),
            increment,
        ];
        for (index, &word) in words.iter().enumerate() {
            mem.write_u32(u64::from(0x3000_0000 + index as u32 * 4), word)
                .unwrap();
        }
        gpu.set_renderer(Box::new(Landing { left: 2 }));
        let (first, second) = (
            gpu.create_channel(1).unwrap(),
            gpu.create_channel(1).unwrap(),
        );
        for id in [first, second] {
            gpu.channel_mut(id).unwrap().as_id = Some(as_id);
        }
        let entry = base | ((words.len() as u64) << 42);

        assert_eq!(gpu.submit(first, &mem, &[entry], 1).unwrap(), None);
        assert_eq!(gpu.host1x.read(counted).unwrap(), 1, "ran up to the copy");
        assert_eq!(
            mem.read_u32(0x3000_2000).unwrap(),
            0,
            "copied before it landed"
        );
        assert_eq!(
            gpu.submit(second, &mem, &[], 1).unwrap(),
            None,
            "another submission overtook it"
        );
        assert_eq!(gpu.submit(first, &mem, &[entry], 1).unwrap(), None);
        assert_eq!(gpu.host1x.read(counted).unwrap(), 1);

        let fence = gpu
            .submit(first, &mem, &[entry], 1)
            .unwrap()
            .expect("a fence");
        assert_eq!(gpu.host1x.read(counted).unwrap(), 2, "each increment once");
        assert_eq!(mem.read_u32(0x3000_2000).unwrap(), 0xAABB_CCDD);
        assert!(gpu.host1x.is_expired(fence.id, fence.value).unwrap());
        assert!(gpu.submit(second, &mem, &[], 1).unwrap().is_some());
    }

    #[test]
    fn submit_needs_an_address_space() {
        let mut gpu = Gpu::new();
        let mem = Memory::new();
        let id = gpu.create_channel(1).unwrap();
        assert!(gpu.submit(id, &mem, &[], 1).is_err());
    }

    #[test]
    fn submit_advances_the_channel_fence() {
        let mut gpu = Gpu::new();
        let mem = Memory::new();
        mem.map_zero(0x3000_0000, 0x1000).unwrap();
        let as_id = gpu.create_address_space();
        gpu.address_space_mut(as_id)
            .unwrap()
            .map(0x3000_0000, 0x1000, 1, 0, SMALL_PAGE_SIZE, 0, 0)
            .unwrap();
        let id = gpu.create_channel(1).unwrap();
        gpu.channel_mut(id).unwrap().as_id = Some(as_id);

        let fence = gpu.submit(id, &mem, &[], 1).unwrap().expect("a fence");
        assert_eq!(fence.value, 1);
        assert!(gpu.host1x.is_expired(fence.id, fence.value).unwrap());
        let second = gpu.submit(id, &mem, &[], 1).unwrap().expect("a fence");
        assert_eq!(second.value, 2);
    }

    #[test]
    fn present_deswizzles_a_block_linear_buffer() {
        let mut gpu = Gpu::new();
        let mem = Memory::new();
        mem.map_zero(0x4000_0000, 0x1000).unwrap();
        let handle = gpu.nvmap.create(0x1000);
        gpu.nvmap
            .alloc(handle, 0, 1, 0x1000, 0, 0x4000_0000)
            .unwrap();
        let id = gpu.nvmap.get(handle).unwrap().id;

        // A 16x8 RGBA8 image is exactly one GOB.
        let at = |x: u32, y: u32| 0x4000_0000 + u64::from(surface::gob_offset(x * 4, y));
        mem.write_u32(at(1, 0), 0xFF00_0000).unwrap();
        mem.write_u32(at(0, 1), 0x0000_00FF).unwrap();

        gpu.present(
            0,
            &mem,
            &DisplayBuffer {
                nvmap_id: id,
                offset: 0,
                width: 16,
                height: 8,
                pitch: 64,
                layout: NV_LAYOUT_BLOCK_LINEAR,
                block_height_log2: 0,
                color_format: 0x0100_5321_20,
                transform: 0,
                crop: Crop::ALL,
            },
        )
        .unwrap();

        assert_eq!(gpu.framebuffer.width, 16);
        assert_eq!(gpu.framebuffer.height, 8);
        assert_eq!(gpu.framebuffer.pixels[1], 0xFF00_0000);
        assert_eq!(gpu.framebuffer.pixels[16], 0x0000_00FF);
        assert_eq!(gpu.frames, 1);
    }

    /// A frame the backend showed itself leaves a layer with dimensions and no pixels, and a
    /// second layer has to blend over something.
    #[test]
    fn a_layer_over_a_frame_shown_from_the_device_blends_over_black() {
        const RED: u32 = 0xFF00_00FF;
        let mut gpu = Gpu::new();
        gpu.layers.insert(1, Framebuffer::default());
        gpu.framebuffer = Framebuffer {
            width: 16,
            height: 8,
            pixels: Vec::new(),
        };
        let mem = Memory::new();
        let handle = gpu.nvmap.create(0x1000);
        gpu.nvmap
            .alloc(handle, 0, 0, 0x1000, 0, 0x4000_0000)
            .unwrap();
        let id = gpu.nvmap.get(handle).unwrap().id;
        for y in 0..8 {
            for x in 0..16 {
                let at = 0x4000_0000 + surface::gob_offset(x * 4, y);
                mem.write_u32(u64::from(at), RED).unwrap();
            }
        }
        let buffer = DisplayBuffer {
            nvmap_id: id,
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
        gpu.present(2, &mem, &buffer).unwrap();
        assert_eq!(gpu.framebuffer.pixels.len(), 16 * 8);
        assert!(gpu.framebuffer.pixels.iter().all(|&p| p == RED));
    }

    /// Each process's frame is a layer; the screen is them blended in layer order.
    #[test]
    fn layers_composite_lowest_first_and_a_removed_layer_uncovers_the_rest() {
        const RED: u32 = 0xFF00_00FF;
        const BLUE: u32 = 0xFFFF_0000;
        let mut gpu = Gpu::new();
        let handle = gpu.nvmap.create(0x1000);
        gpu.nvmap
            .alloc(handle, 0, 0, 0x1000, 0, 0x4000_0000)
            .unwrap();
        let id = gpu.nvmap.get(handle).unwrap().id;
        let at = |x: u32, y: u32| 0x4000_0000 + u64::from(surface::gob_offset(x * 4, y));
        let buffer = DisplayBuffer {
            nvmap_id: id,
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
        // Two processes with a surface at the same address.
        let below = Memory::new();
        below.map_zero(0x4000_0000, 0x1000).unwrap();
        for y in 0..8 {
            for x in 0..16 {
                below.write_u32(at(x, y), RED).unwrap();
            }
        }
        let above = Memory::new();
        above.map_zero(0x4000_0000, 0x1000).unwrap();
        above.write_u32(at(1, 0), BLUE).unwrap();
        above.write_u32(at(2, 0), 0x80FF_0000).unwrap();

        gpu.present(1, &below, &buffer).unwrap();
        assert_eq!(gpu.framebuffer.pixels[1], RED, "a lone layer is the screen");
        gpu.present(2, &above, &buffer).unwrap();
        assert_eq!(
            gpu.framebuffer.pixels[0], RED,
            "a transparent pixel shows the layer below"
        );
        assert_eq!(gpu.framebuffer.pixels[1], BLUE, "an opaque pixel covers it");
        assert_eq!(
            gpu.framebuffer.pixels[2], 0xFF80_007F,
            "half alpha blends the two"
        );
        gpu.present(1, &below, &buffer).unwrap();
        assert_eq!(
            gpu.framebuffer.pixels[1], BLUE,
            "the lower layer presenting stays under"
        );

        gpu.remove_layer(2);
        assert_eq!(
            gpu.framebuffer.pixels[1], RED,
            "removing the top layer uncovers the rest"
        );
    }

    /// `FLIP_V` is applied at scan-out.
    #[test]
    fn a_flipped_queue_transform_turns_the_frame_over() {
        let mut gpu = Gpu::new();
        let mem = Memory::new();
        mem.map_zero(0x4000_0000, 0x1000).unwrap();
        let handle = gpu.nvmap.create(0x1000);
        gpu.nvmap
            .alloc(handle, 0, 0, 0x1000, 0, 0x4000_0000)
            .unwrap();
        let id = gpu.nvmap.get(handle).unwrap().id;
        let at = |x: u32, y: u32| 0x4000_0000 + u64::from(surface::gob_offset(x * 4, y));
        // A pixel in the top row and one in the bottom row of an 8-row image.
        mem.write_u32(at(0, 0), 0xFF00_0000).unwrap();
        mem.write_u32(at(0, 7), 0x0000_00FF).unwrap();
        let buffer = |transform| DisplayBuffer {
            nvmap_id: id,
            offset: 0,
            width: 16,
            height: 8,
            pitch: 64,
            layout: NV_LAYOUT_BLOCK_LINEAR,
            block_height_log2: 0,
            color_format: 0x0100_5321_20,
            transform,
            crop: Crop::ALL,
        };

        gpu.present(0, &mem, &buffer(0)).unwrap();
        assert_eq!(gpu.framebuffer.pixels[0], 0xFF00_0000);
        assert_eq!(gpu.framebuffer.pixels[7 * 16], 0x0000_00FF);

        gpu.present(0, &mem, &buffer(TRANSFORM_FLIP_V)).unwrap();
        assert_eq!(
            gpu.framebuffer.pixels[0], 0x0000_00FF,
            "the last row is shown first"
        );
        assert_eq!(gpu.framebuffer.pixels[7 * 16], 0xFF00_0000);

        // Left to right, about the same image.
        mem.write_u32(at(15, 0), 0x00FF_0000).unwrap();
        gpu.present(0, &mem, &buffer(TRANSFORM_FLIP_H)).unwrap();
        assert_eq!(gpu.framebuffer.pixels[15], 0xFF00_0000);
        assert_eq!(gpu.framebuffer.pixels[0], 0x00FF_0000);

        // A rotation is refused rather than shown the wrong shape.
        assert!(gpu.present(0, &mem, &buffer(TRANSFORM_ROT_90)).is_err());
    }

    /// Only the queued crop window is scanned out.
    #[test]
    fn a_queued_crop_is_the_frame() {
        let mut gpu = Gpu::new();
        let mem = Memory::new();
        mem.map_zero(0x4000_0000, 0x1000).unwrap();
        let handle = gpu.nvmap.create(0x1000);
        gpu.nvmap
            .alloc(handle, 0, 0, 0x1000, 0, 0x4000_0000)
            .unwrap();
        let id = gpu.nvmap.get(handle).unwrap().id;
        let at = |x: u32, y: u32| 0x4000_0000 + u64::from(surface::gob_offset(x * 4, y));
        // The corners of the window (4, 2)..(12, 6), and one pixel outside it.
        mem.write_u32(at(4, 2), 0xFF00_0000).unwrap();
        mem.write_u32(at(11, 5), 0x0000_00FF).unwrap();
        mem.write_u32(at(0, 0), 0x00FF_0000).unwrap();
        let buffer = |crop, transform| DisplayBuffer {
            nvmap_id: id,
            offset: 0,
            width: 16,
            height: 8,
            pitch: 64,
            layout: NV_LAYOUT_BLOCK_LINEAR,
            block_height_log2: 0,
            color_format: 0x0100_5321_20,
            transform,
            crop,
        };
        let window = Crop {
            left: 4,
            top: 2,
            right: 12,
            bottom: 6,
        };

        gpu.present(0, &mem, &buffer(window, 0)).unwrap();
        assert_eq!((gpu.framebuffer.width, gpu.framebuffer.height), (8, 4));
        assert_eq!(gpu.framebuffer.pixels[0], 0xFF00_0000);
        assert_eq!(gpu.framebuffer.pixels[3 * 8 + 7], 0x0000_00FF);
        assert!(
            !gpu.framebuffer.pixels.contains(&0x00FF_0000),
            "a pixel outside the crop is not in the frame"
        );

        // The flip is about the window, not the surface.
        gpu.present(0, &mem, &buffer(window, TRANSFORM_FLIP_V))
            .unwrap();
        assert_eq!(gpu.framebuffer.pixels[3 * 8], 0xFF00_0000);
        assert_eq!(gpu.framebuffer.pixels[7], 0x0000_00FF);

        // Empty and off-surface rectangles both mean the whole surface.
        for crop in [
            Crop::ALL,
            Crop {
                left: 9,
                top: 0,
                right: 4,
                bottom: 8,
            },
            Crop {
                left: 40,
                top: 0,
                right: 60,
                bottom: 8,
            },
        ] {
            gpu.present(0, &mem, &buffer(crop, 0)).unwrap();
            assert_eq!((gpu.framebuffer.width, gpu.framebuffer.height), (16, 8));
        }
    }

    #[test]
    fn present_of_an_unknown_buffer_is_reported() {
        let mut gpu = Gpu::new();
        let mem = Memory::new();
        let err = gpu.present(
            0,
            &mem,
            &DisplayBuffer {
                nvmap_id: 99,
                offset: 0,
                width: 4,
                height: 4,
                pitch: 16,
                layout: NV_LAYOUT_PITCH,
                block_height_log2: 0,
                color_format: 0x0100_5321_20,
                transform: 0,
                crop: Crop::ALL,
            },
        );
        assert!(err.is_err());
    }
}
