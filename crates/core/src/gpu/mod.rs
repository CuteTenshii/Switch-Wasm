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
pub mod executor;
pub mod macro_engine;
pub mod multimedia;
pub mod nvdrv;
pub mod nvmap;
pub mod pipeline;
pub mod qmd;
pub mod queue;
pub mod raster;
pub mod renderer;
pub mod shader;
pub mod surface;
pub mod syncpt;
pub mod testing;
pub mod texture;
pub mod upload;
pub mod vmm;

use crate::mem::{AddressSpace as GuestMemory, Memory};
use crate::{Error, Result};
use exec::GpuStats;
pub use executor::Executor;
use nvmap::NvMap;
use queue::{lock, Command, Published, Queue};
use std::collections::HashMap;
use std::sync::atomic::Ordering;
use std::sync::Arc;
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

/// What the driver keeps of a channel; its engines are the [`Executor`]'s.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChannelInfo {
    /// The process that opened it, whose memory its address space maps.
    pub owner: u64,
    /// The address space bound with `NVGPU_AS_IOCTL_BIND_CHANNEL`.
    pub as_id: Option<u32>,
    pub syncpt: u32,
    pub gpfifo_entries: u32,
}

/// Where the driver's work goes.
#[derive(Debug)]
enum Link {
    /// Run as it is handed over.
    Inline(Box<Executor>),
    /// Queued, for an executor that runs behind the driver; `local` is that executor when this
    /// thread drains the queue itself, between slices.
    Queued {
        queue: Arc<Queue>,
        local: Option<Box<Executor>>,
    },
}

/// The driver's side of the GPU: memory objects, syncpoints, address spaces and channels as
/// the guest sees them. The work itself goes to the [`Executor`], which is handed every
/// address space that changed before it runs anything.
#[derive(Debug)]
pub struct Gpu {
    pub nvmap: NvMap,
    pub host1x: Host1x,
    address_spaces: HashMap<u32, AddressSpace>,
    /// Address spaces changed since the executor was last handed them.
    changed_spaces: Vec<u32>,
    channels: HashMap<u32, ChannelInfo>,
    next_as_id: u32,
    next_channel_id: u32,
    published: Arc<Published>,
    link: Link,
}

impl Default for Gpu {
    fn default() -> Self {
        Gpu::new()
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        if let Link::Queued { queue, .. } = &self.link {
            queue.close();
        }
    }
}

impl Gpu {
    pub fn new() -> Gpu {
        let host1x = Host1x::new();
        let published = Arc::<Published>::default();
        let exec = Executor::new(host1x.points(), Arc::clone(&published));
        Gpu {
            nvmap: NvMap::new(),
            host1x,
            address_spaces: HashMap::new(),
            changed_spaces: Vec::new(),
            channels: HashMap::new(),
            next_as_id: 1,
            next_channel_id: 1,
            published,
            link: Link::Inline(Box::new(exec)),
        }
    }

    /// Queue the work from now on, for the executor to run between slices as the browser's
    /// GPU worker runs it beside the guest: fences come back unpassed, and frames present
    /// late. Work already handed over has run.
    pub fn queue_work(&mut self) {
        if let Link::Inline(exec) = &mut self.link {
            let exec = std::mem::replace(
                exec,
                Box::new(Executor::new(
                    self.host1x.points(),
                    Arc::clone(&self.published),
                )),
            );
            self.link = Link::Queued {
                queue: self.new_queue(),
                local: Some(exec),
            };
        }
    }

    /// Queue the work from now on for an executor on another worker, built there with
    /// [`Executor::serving`] the queue returned. The executor on this thread is dropped,
    /// with its renderer, so call this before any work is handed over.
    pub fn hand_off(&mut self) -> Arc<Queue> {
        if let Link::Queued { queue, local } = &mut self.link {
            *local = None;
            return Arc::clone(queue);
        }
        let queue = self.new_queue();
        self.link = Link::Queued {
            queue: Arc::clone(&queue),
            local: None,
        };
        queue
    }

    fn new_queue(&self) -> Arc<Queue> {
        Arc::new(Queue::new(
            self.host1x.points(),
            Arc::clone(&self.published),
        ))
    }

    /// Whether the executor runs on another worker.
    pub fn is_handed_off(&self) -> bool {
        matches!(self.link, Link::Queued { local: None, .. })
    }

    /// Hand `command` over, after every address space that changed: run now, or queued.
    fn send(&mut self, command: Command) -> Result<()> {
        self.send_spaces();
        match &mut self.link {
            Link::Inline(exec) => exec.apply(command),
            Link::Queued { queue, .. } => {
                queue.push(command);
                Ok(())
            }
        }
    }

    /// Hand the executor every address space changed since it was last handed them.
    fn send_spaces(&mut self) {
        let mut changed = std::mem::take(&mut self.changed_spaces);
        changed.sort_unstable();
        changed.dedup();
        for as_id in changed {
            let Some(space) = self.address_spaces.get(&as_id) else {
                continue;
            };
            let space = space.clone();
            match &mut self.link {
                Link::Inline(exec) => exec.set_space(as_id, space),
                Link::Queued { queue, .. } => queue.push(Command::SetSpace {
                    as_id,
                    space: Box::new(space),
                }),
            }
        }
    }

    /// The executor when it runs on this thread, once it has everything handed over so far.
    fn local(&mut self) -> Option<&mut Executor> {
        self.send_spaces();
        match &mut self.link {
            Link::Inline(exec) => Some(exec),
            Link::Queued { queue, local } => {
                let exec = local.as_mut()?;
                exec.drain(queue);
                Some(exec)
            }
        }
    }

    /// The executor when it runs on this thread, once it has everything handed over so far.
    pub fn executor_here(&mut self) -> Option<&mut Executor> {
        self.local()
    }

    /// The executor when it runs inline, for what only works answered on the spot.
    fn inline(&mut self) -> Result<&mut Executor> {
        self.send_spaces();
        match &mut self.link {
            Link::Inline(exec) => Ok(exec),
            Link::Queued { .. } => Err(Error::Gpu(
                "gpu: the executor runs behind the driver, so this has no answer now".into(),
            )),
        }
    }

    /// Run the work queued since the last call when this thread runs the executor, and
    /// present the frames whose surfaces have come back from the device.
    pub fn catch_up(&mut self) {
        match &mut self.link {
            Link::Inline(exec) => exec.complete_pending_present(),
            Link::Queued { queue, local } => {
                if let Some(exec) = local {
                    exec.drain(queue);
                }
            }
        }
    }

    /// Log a command the executor could not carry out; the guest is not waiting on it.
    fn send_or_log(&mut self, command: Command) {
        if let Err(e) = self.send(command) {
            crate::trace::emit_at(
                crate::trace::Level::Error,
                &format!("[gpu] GPU work failed: {e}"),
            );
        }
    }

    pub fn create_address_space(&mut self) -> u32 {
        let id = self.next_as_id;
        self.next_as_id += 1;
        self.address_spaces.insert(id, AddressSpace::new());
        self.changed_spaces.push(id);
        id
    }

    pub fn address_space(&self, id: u32) -> Result<&AddressSpace> {
        self.address_spaces
            .get(&id)
            .ok_or_else(|| Error::Gpu(format!("gpu: no address space {}", id)))
    }

    /// The address space to change; the executor is handed it before it next runs.
    pub fn address_space_mut(&mut self, id: u32) -> Result<&mut AddressSpace> {
        let space = self
            .address_spaces
            .get_mut(&id)
            .ok_or_else(|| Error::Gpu(format!("gpu: no address space {}", id)))?;
        self.changed_spaces.push(id);
        Ok(space)
    }

    /// Drop an address space and whatever the backend holds for it.
    pub fn close_address_space(&mut self, as_id: u32) {
        self.address_spaces.remove(&as_id);
        self.send_or_log(Command::CloseSpace(as_id));
    }

    /// A channel for process `owner`, with its own host1x syncpoint.
    pub fn create_channel(&mut self, owner: u64) -> Result<u32> {
        let id = self.next_channel_id;
        self.next_channel_id += 1;
        let syncpt = self.host1x.allocate()?;
        self.channels.insert(
            id,
            ChannelInfo {
                owner,
                as_id: None,
                syncpt,
                gpfifo_entries: 0,
            },
        );
        self.send(Command::OpenChannel { id, owner, syncpt })?;
        Ok(id)
    }

    pub fn channel(&self, id: u32) -> Result<&ChannelInfo> {
        self.channels
            .get(&id)
            .ok_or_else(|| Error::Gpu(format!("gpu: no channel {}", id)))
    }

    /// Record the GPFIFO size `AllocGpfifoEx2` asked channel `id` for.
    pub fn set_gpfifo_entries(&mut self, id: u32, entries: u32) -> Result<()> {
        self.channels
            .get_mut(&id)
            .ok_or_else(|| Error::Gpu(format!("gpu: no channel {}", id)))?
            .gpfifo_entries = entries;
        Ok(())
    }

    /// Bind channel `id` to address space `as_id`.
    pub fn bind_channel(&mut self, id: u32, as_id: u32) -> Result<()> {
        self.channels
            .get_mut(&id)
            .ok_or_else(|| Error::Gpu(format!("gpu: no channel {}", id)))?
            .as_id = Some(as_id);
        self.send(Command::BindChannel { id, as_id })
    }

    /// Close channel `id` and give back its syncpoint.
    pub fn close_channel(&mut self, id: u32) {
        if let Some(channel) = self.channels.remove(&id) {
            self.host1x.release(channel.syncpt);
            self.send_or_log(Command::CloseChannel(id));
        }
    }

    /// Run a submission, answering its fence; `None` when it has to be asked again later, a
    /// parked submission not yet finished or another submission in its way. The same call
    /// asked again runs on from where it parked, so nothing runs twice and nothing overtakes.
    /// Queued, the fence comes back at once and passes when the executor has run the work.
    pub fn submit(
        &mut self,
        channel_id: u32,
        mem: &GuestMemory,
        entries: &[u64],
        increments: u32,
    ) -> Result<Option<NvFence>> {
        if let Link::Inline(exec) = &mut self.link {
            if let Some(answer) = exec.resume(channel_id, entries)? {
                return Ok(answer);
            }
        }
        let syncpt = self
            .channels
            .get(&channel_id)
            .ok_or_else(|| Error::Gpu(format!("gpu: submit on unknown channel {}", channel_id)))?
            .syncpt;
        let value = self.host1x.incr_max(syncpt, increments.max(1))?;
        let fence = NvFence { id: syncpt, value };
        self.send_spaces();
        match &mut self.link {
            Link::Inline(exec) => exec.submit(channel_id, mem, entries, fence),
            Link::Queued { queue, .. } => {
                queue.push(Command::Submit {
                    channel: channel_id,
                    mem: mem.clone(),
                    entries: entries.to_vec(),
                    fence,
                });
                Ok(Some(fence))
            }
        }
    }

    /// Whether a submission is parked on a channel in address space `as_id`. Queued, work
    /// runs in the order it was handed over, so a mapping change never overtakes it.
    pub fn parked_in(&self, as_id: u32) -> bool {
        match &self.link {
            Link::Inline(exec) => exec.parked_in(as_id),
            Link::Queued { .. } => false,
        }
    }

    /// Everything drawn, cleared, copied, presented and refused since the last call.
    pub fn take_activity(&mut self) -> activity::GpuActivity {
        if let Link::Inline(exec) = &mut self.link {
            exec.publish();
        }
        std::mem::take(&mut *lock(&self.published.activity))
    }

    /// Replaces the default [`renderer::Software`]. Queued, only an executor on this thread
    /// can take one; another worker's executor installs its own.
    pub fn set_renderer(&mut self, renderer: Box<dyn renderer::Renderer>) {
        match self.local() {
            Some(exec) => exec.set_renderer(renderer),
            None => crate::trace::emit_at(
                crate::trace::Level::Error,
                "[gpu] a renderer installed on the driver's side of a GPU worker is dropped",
            ),
        }
    }

    /// See [`renderer::Renderer::force_software`].
    pub fn force_software(&mut self, on: bool) {
        self.send_or_log(Command::ForceSoftware(on));
    }

    /// See [`renderer::Renderer::set_device_timing`].
    pub fn set_device_timing(&mut self, timing: renderer::DeviceTiming) {
        self.send_or_log(Command::DeviceTiming(timing));
    }

    /// See [`renderer::Renderer::set_post_filter`].
    pub fn set_post_filter(&mut self, filter: renderer::PostFilter) {
        self.send_or_log(Command::PostFilter(filter));
    }

    /// See [`renderer::Renderer::report`]. Queued, it is as of the last report the executor
    /// reached, and the next one is asked for.
    pub fn renderer_report(&mut self) -> String {
        self.send_or_log(Command::Report);
        lock(&self.published.report).clone()
    }

    /// The renderer's report fields, into an object the caller adds to.
    pub fn write_renderer_report(&mut self, out: &mut crate::json::Object) {
        let report = self.renderer_report();
        out.fields_of(&report);
    }

    /// Why the renderer's device was lost, once it has been.
    pub fn renderer_lost(&mut self) -> Option<String> {
        if let Link::Inline(exec) = &mut self.link {
            return exec.renderer_lost().map(str::to_owned);
        }
        lock(&self.published.lost).clone()
    }

    /// Where `buffer`'s plane is in its process's memory.
    fn plane_of(&self, buffer: &DisplayBuffer) -> Result<u64> {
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
        Ok(handle.cpu_addr.wrapping_add(u64::from(buffer.offset)))
    }

    /// Scan-out: convert a display surface on `layer` to RGBA8888 and composite the screen,
    /// with the executor inline.
    pub fn present(&mut self, layer: u64, mem: &Memory, buffer: &DisplayBuffer) -> Result<()> {
        let base = self.plane_of(buffer)?;
        self.inline()?.present(layer, mem, buffer, base)
    }

    /// Present `buffer` straight from the backend when it owns the screen and holds the surface,
    /// so the frame never goes through guest memory. `false`: it has to be read from there.
    #[cfg(test)]
    pub fn present_on_device(
        &mut self,
        layer: u64,
        mem: &Memory,
        buffer: &DisplayBuffer,
    ) -> Result<bool> {
        let Ok(base) = self.plane_of(buffer) else {
            return Ok(false);
        };
        self.inline()?.present_on_device(layer, mem, buffer, base)
    }

    /// Takes the layers other than `layer` whose last frame only the device has, with the
    /// buffer each was shown from: a layer drawn over them has to blend with their pixels.
    #[cfg(test)]
    pub fn take_device_shown_below(&mut self, layer: u64) -> Vec<(u64, DisplayBuffer)> {
        self.inline()
            .expect("an inline executor")
            .take_device_shown_below(layer)
            .into_iter()
            .map(|(other, buffer, _)| (other, buffer))
            .collect()
    }

    /// Present `buffer` on `layer`, the process whose memory is `mem`, now or once the
    /// surfaces its frame drew into have come back from the device.
    pub fn present_when_landed(
        &mut self,
        layer: u64,
        mem: &GuestMemory,
        buffer: &DisplayBuffer,
    ) -> Result<()> {
        let base = self.plane_of(buffer)?;
        self.send(Command::Present {
            layer,
            mem: mem.clone(),
            buffer: *buffer,
            base,
        })
    }

    /// The guest freed nvmap object `nvmap_id`: frames waiting to show it are dropped.
    pub fn forget_buffer(&mut self, nvmap_id: u32) {
        self.send_or_log(Command::ForgetBuffer(nvmap_id));
    }

    /// Show the composited frame on the backend's screen, when it has one.
    pub fn show_on_device(&mut self) -> bool {
        if let Link::Inline(exec) = &mut self.link {
            return exec.show_on_device();
        }
        self.send_or_log(Command::ShowOnDevice);
        self.device_has_screen()
    }

    /// Blank the backend's screen, when it has one.
    pub fn blank_device_screen(&mut self) -> bool {
        if let Link::Inline(exec) = &mut self.link {
            return exec.blank_device_screen();
        }
        self.send_or_log(Command::BlankDeviceScreen);
        self.device_has_screen()
    }

    /// Whether the backend owns the screen.
    pub fn device_has_screen(&self) -> bool {
        match &self.link {
            Link::Inline(exec) => exec.device_has_screen(),
            Link::Queued { .. } => self.published.has_screen.load(Ordering::Relaxed),
        }
    }

    /// Take `layer` off the screen, as when its process ends.
    pub fn remove_layer(&mut self, layer: u64) {
        self.send_or_log(Command::RemoveLayer(layer));
    }

    /// Presents handed to an executor on another worker that it has not taken yet.
    pub fn presents_queued(&self) -> usize {
        match &self.link {
            Link::Inline(_) => 0,
            Link::Queued { queue, .. } => queue.presents(),
        }
    }

    /// Frames presented since the title started.
    pub fn frames(&self) -> u64 {
        self.published.frames.load(Ordering::Acquire)
    }

    /// Count `n` more frames as presented, for tests of what waits on frames.
    #[doc(hidden)]
    pub fn count_frames(&mut self, n: u64) {
        self.published.frames.fetch_add(n, Ordering::AcqRel);
    }

    /// Count frames from zero again, for a new title.
    pub fn restart_frames(&mut self) {
        self.published.frames.store(0, Ordering::Release);
    }

    /// The screen as last composited.
    pub fn framebuffer(&self) -> Arc<Framebuffer> {
        match &self.link {
            Link::Inline(exec) => Arc::clone(exec.framebuffer()),
            Link::Queued { .. } => Arc::clone(&lock(&self.published.framebuffer)),
        }
    }

    /// Counters of what the GPU has done.
    pub fn stats(&self) -> GpuStats {
        match &self.link {
            Link::Inline(exec) => *exec.stats(),
            Link::Queued { .. } => *lock(&self.published.stats),
        }
    }

    #[cfg(test)]
    pub(crate) fn executor(&self) -> &Executor {
        match &self.link {
            Link::Inline(exec) => exec,
            Link::Queued { local, .. } => local.as_ref().expect("an executor on this thread"),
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
    use crate::gpu::exec::ExecCtx;
    use crate::gpu::vmm::SMALL_PAGE_SIZE;

    #[test]
    fn channels_get_distinct_syncpoints() {
        let mut gpu = Gpu::new();
        let a = gpu.create_channel(1).unwrap();
        let b = gpu.create_channel(1).unwrap();
        let syncpt_a = gpu.channel(a).unwrap().syncpt;
        let syncpt_b = gpu.channel(b).unwrap().syncpt;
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
            gpu.device_has_screen(),
            "three more channels do not displace the backend"
        );
        gpu.close_channel(first);
        assert!(
            gpu.device_has_screen(),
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
        gpu.bind_channel(channel, as_id).unwrap();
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
        let mem = GuestMemory::new();
        mem.write_u32(0x4000_0000, 0).unwrap();

        assert!(gpu.present_on_device(1, &mem, &buffer).unwrap());
        assert_eq!((gpu.framebuffer().width, gpu.framebuffer().height), (16, 8));
        assert!(gpu.framebuffer().pixels.is_empty());
        assert_eq!(gpu.frames(), 1);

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
            let mem = GuestMemory::new();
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
                    vmm: gpu.address_space(as_id).unwrap(),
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
            gpu.bind_channel(id, as_id).unwrap();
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
        let mem = GuestMemory::new();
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
        gpu.bind_channel(second, as_id).unwrap();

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
        let mem = GuestMemory::new();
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
            gpu.bind_channel(id, as_id).unwrap();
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
        let mem = GuestMemory::new();
        let id = gpu.create_channel(1).unwrap();
        assert!(gpu.submit(id, &mem, &[], 1).is_err());
    }

    #[test]
    fn submit_advances_the_channel_fence() {
        let mut gpu = Gpu::new();
        let mem = GuestMemory::new();
        mem.map_zero(0x3000_0000, 0x1000).unwrap();
        let as_id = gpu.create_address_space();
        gpu.address_space_mut(as_id)
            .unwrap()
            .map(0x3000_0000, 0x1000, 1, 0, SMALL_PAGE_SIZE, 0, 0)
            .unwrap();
        let id = gpu.create_channel(1).unwrap();
        gpu.bind_channel(id, as_id).unwrap();

        let fence = gpu.submit(id, &mem, &[], 1).unwrap().expect("a fence");
        assert_eq!(fence.value, 1);
        assert!(gpu.host1x.is_expired(fence.id, fence.value).unwrap());
        let second = gpu.submit(id, &mem, &[], 1).unwrap().expect("a fence");
        assert_eq!(second.value, 2);
    }

    #[test]
    fn a_queued_submission_passes_its_fence_once_the_driver_catches_up() {
        let mut gpu = Gpu::new();
        gpu.queue_work();
        let mem = GuestMemory::new();
        mem.map_zero(0x3000_0000, 0x1000).unwrap();
        let as_id = gpu.create_address_space();
        gpu.address_space_mut(as_id)
            .unwrap()
            .map(0x3000_0000, 0x1000, 1, 0, SMALL_PAGE_SIZE, 0, 0)
            .unwrap();
        let id = gpu.create_channel(1).unwrap();
        gpu.bind_channel(id, as_id).unwrap();

        let fence = gpu.submit(id, &mem, &[], 1).unwrap().expect("a fence");
        assert!(!gpu.host1x.is_expired(fence.id, fence.value).unwrap());
        assert!(gpu.host1x.is_outstanding(fence.id, fence.value).unwrap());
        assert_eq!(gpu.stats().submissions, 0, "ran before it was drained");

        gpu.catch_up();
        assert!(gpu.host1x.is_expired(fence.id, fence.value).unwrap());
        assert_eq!(gpu.stats().submissions, 1);
    }

    #[test]
    fn work_handed_off_runs_on_the_executor_serving_the_queue() {
        let mut gpu = Gpu::new();
        let queue = gpu.hand_off();
        assert!(gpu.is_handed_off());
        let mut exec = Executor::serving(&queue);
        let mem = GuestMemory::new();
        mem.map_zero(0x3000_0000, 0x1000).unwrap();
        let as_id = gpu.create_address_space();
        gpu.address_space_mut(as_id)
            .unwrap()
            .map(0x3000_0000, 0x1000, 1, 0, SMALL_PAGE_SIZE, 0, 0)
            .unwrap();
        let id = gpu.create_channel(1).unwrap();
        gpu.bind_channel(id, as_id).unwrap();

        let fence = gpu.submit(id, &mem, &[], 1).unwrap().expect("a fence");
        gpu.catch_up();
        assert!(
            !gpu.host1x.is_expired(fence.id, fence.value).unwrap(),
            "the driver ran work it handed off"
        );

        assert!(!exec.drain(&queue), "nothing waits on the device");
        assert!(gpu.host1x.is_expired(fence.id, fence.value).unwrap());
        assert_eq!(gpu.stats().submissions, 1);

        drop(gpu);
        assert!(queue.is_closed());
    }

    #[test]
    fn a_queued_present_shows_its_frame_once_the_driver_catches_up() {
        let mut gpu = Gpu::new();
        gpu.queue_work();
        let mem = GuestMemory::new();
        mem.map_zero(0x4000_0000, 0x1000).unwrap();
        let handle = gpu.nvmap.create(0x1000);
        gpu.nvmap
            .alloc(handle, 0, 1, 0x1000, 0, 0x4000_0000)
            .unwrap();
        let id = gpu.nvmap.get(handle).unwrap().id;
        mem.write_u32(0x4000_0000, 0xFF12_3456).unwrap();
        let buffer = DisplayBuffer {
            nvmap_id: id,
            offset: 0,
            width: 16,
            height: 8,
            pitch: 64,
            layout: NV_LAYOUT_PITCH,
            block_height_log2: 0,
            color_format: 0x0100_5321_20,
            transform: 0,
            crop: Crop::ALL,
        };

        gpu.present_when_landed(0, &mem, &buffer).unwrap();
        assert_eq!(gpu.frames(), 0, "counted before it was drained");
        assert!(gpu.framebuffer().is_empty());

        assert_eq!(gpu.presents_queued(), 1);

        gpu.catch_up();
        assert_eq!(gpu.presents_queued(), 0);
        assert_eq!(gpu.frames(), 1);
        let shown = gpu.framebuffer();
        assert_eq!((shown.width, shown.height), (16, 8));
        assert_eq!(shown.pixels[0], 0xFF12_3456);
    }

    #[test]
    fn present_deswizzles_a_block_linear_buffer() {
        let mut gpu = Gpu::new();
        let mem = GuestMemory::new();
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

        assert_eq!(gpu.framebuffer().width, 16);
        assert_eq!(gpu.framebuffer().height, 8);
        assert_eq!(gpu.framebuffer().pixels[1], 0xFF00_0000);
        assert_eq!(gpu.framebuffer().pixels[16], 0x0000_00FF);
        assert_eq!(gpu.frames(), 1);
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
        assert_eq!(
            gpu.framebuffer().pixels[1],
            RED,
            "a lone layer is the screen"
        );
        gpu.present(2, &above, &buffer).unwrap();
        assert_eq!(
            gpu.framebuffer().pixels[0],
            RED,
            "a transparent pixel shows the layer below"
        );
        assert_eq!(
            gpu.framebuffer().pixels[1],
            BLUE,
            "an opaque pixel covers it"
        );
        assert_eq!(
            gpu.framebuffer().pixels[2],
            0xFF80_007F,
            "half alpha blends the two"
        );
        gpu.present(1, &below, &buffer).unwrap();
        assert_eq!(
            gpu.framebuffer().pixels[1],
            BLUE,
            "the lower layer presenting stays under"
        );

        gpu.remove_layer(2);
        assert_eq!(
            gpu.framebuffer().pixels[1],
            RED,
            "removing the top layer uncovers the rest"
        );
    }

    /// `FLIP_V` is applied at scan-out.
    #[test]
    fn a_flipped_queue_transform_turns_the_frame_over() {
        let mut gpu = Gpu::new();
        let mem = GuestMemory::new();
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
        assert_eq!(gpu.framebuffer().pixels[0], 0xFF00_0000);
        assert_eq!(gpu.framebuffer().pixels[7 * 16], 0x0000_00FF);

        gpu.present(0, &mem, &buffer(TRANSFORM_FLIP_V)).unwrap();
        assert_eq!(
            gpu.framebuffer().pixels[0],
            0x0000_00FF,
            "the last row is shown first"
        );
        assert_eq!(gpu.framebuffer().pixels[7 * 16], 0xFF00_0000);

        // Left to right, about the same image.
        mem.write_u32(at(15, 0), 0x00FF_0000).unwrap();
        gpu.present(0, &mem, &buffer(TRANSFORM_FLIP_H)).unwrap();
        assert_eq!(gpu.framebuffer().pixels[15], 0xFF00_0000);
        assert_eq!(gpu.framebuffer().pixels[0], 0x00FF_0000);

        // A rotation is refused rather than shown the wrong shape.
        assert!(gpu.present(0, &mem, &buffer(TRANSFORM_ROT_90)).is_err());
    }

    /// Only the queued crop window is scanned out.
    #[test]
    fn a_queued_crop_is_the_frame() {
        let mut gpu = Gpu::new();
        let mem = GuestMemory::new();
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
        assert_eq!((gpu.framebuffer().width, gpu.framebuffer().height), (8, 4));
        assert_eq!(gpu.framebuffer().pixels[0], 0xFF00_0000);
        assert_eq!(gpu.framebuffer().pixels[3 * 8 + 7], 0x0000_00FF);
        assert!(
            !gpu.framebuffer().pixels.contains(&0x00FF_0000),
            "a pixel outside the crop is not in the frame"
        );

        // The flip is about the window, not the surface.
        gpu.present(0, &mem, &buffer(window, TRANSFORM_FLIP_V))
            .unwrap();
        assert_eq!(gpu.framebuffer().pixels[3 * 8], 0xFF00_0000);
        assert_eq!(gpu.framebuffer().pixels[7], 0x0000_00FF);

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
            assert_eq!((gpu.framebuffer().width, gpu.framebuffer().height), (16, 8));
        }
    }

    #[test]
    fn present_of_an_unknown_buffer_is_reported() {
        let mut gpu = Gpu::new();
        let mem = GuestMemory::new();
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
