//! The draw/clear backend interface. [`Software`] is the reference
//! implementation; a GPU backend implements all of it, clears included, since
//! a render target lives in guest memory and both must agree on it.

use crate::gpu::engine::threed::Engine3D;
use crate::gpu::exec::ExecCtx;
use crate::gpu::pipeline::Format;
use crate::gpu::surface::{Layout, Surface};
use crate::gpu::Framebuffer;
use crate::Result;
use std::ops::Range;

/// A 2D engine source copy, as its registers describe it.
#[derive(Debug, Clone, Copy)]
pub struct Blit {
    pub src: Surface,
    pub dst: Surface,
    /// In destination texels: x, y, width and height.
    pub dst_rect: (u32, u32, u32, u32),
    /// The source position the first destination texel reads.
    pub src_origin: (f64, f64),
    /// Source texels per destination texel.
    pub step: (f64, f64),
    /// Four taps blended, rather than one texel read.
    pub filtered: bool,
}

/// A display buffer to show, as the producer queued it.
#[derive(Debug, Clone, Copy)]
pub struct ScanOut {
    /// The CPU address of the buffer's first pixel.
    pub addr: u64,
    pub format: Format,
    pub layout: Layout,
    pub width: u32,
    pub height: u32,
    /// The window the producer queued, in texels: x, y, width and height.
    pub crop: (u32, u32, u32, u32),
    pub flip_h: bool,
    pub flip_v: bool,
}

/// What [`Renderer::blit`] did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlitRoute {
    /// The backend ran it.
    Done,
    /// It touches nothing the backend holds, so the engine can run it on guest memory as it is.
    GuestMemory,
    /// The engine has to flush the backend, then run it on guest memory.
    Flush,
}

/// A backend that turns the 3D engine's draws and clears into pixels.
pub trait Renderer: std::fmt::Debug {
    /// Draw [`Engine3D::last_draw`]. An error skips the draw and leaves the
    /// render target alone.
    fn draw(&mut self, engine: &Engine3D, ctx: &mut ExecCtx) -> Result<()>;

    /// Run the compute launch [`EngineCompute::last_dispatch`] names, release included.
    /// `Ok(false)` leaves it to the software dispatch, which reads guest memory, so the
    /// engine flushes the backend first unless nothing the launch touched is held here.
    fn dispatch(
        &mut self,
        _engine: &crate::gpu::engine::compute::EngineCompute,
        _ctx: &mut ExecCtx,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Clear the enabled `channels` of colour target `target`, layer `layer`,
    /// to the engine's clear colour and within its clear rectangle.
    fn clear_color(
        &mut self,
        engine: &Engine3D,
        ctx: &mut ExecCtx,
        target: u32,
        layer: u32,
        channels: [bool; 4],
    ) -> Result<()>;

    /// Clear depth and/or stencil to the engine's clear values.
    fn clear_depth_stencil(
        &mut self,
        engine: &Engine3D,
        ctx: &mut ExecCtx,
        depth: bool,
        stencil: bool,
    ) -> Result<()>;

    /// Run a 2D blit where its surfaces are, or say what the engine must do first.
    fn blit(&mut self, blit: &Blit, ctx: &mut ExecCtx) -> Result<BlitRoute> {
        let _ = (blit, ctx);
        Ok(BlitRoute::Flush)
    }

    /// Whether guest memory is current for these GPU ranges, and stays so if an engine
    /// writes them, so that the engine need not flush the backend first.
    fn guest_memory_is_current(&mut self, ranges: &[Range<u64>], ctx: &mut ExecCtx) -> bool {
        let _ = (ranges, ctx);
        false
    }

    /// Whether the backend holds data newer than guest memory in any of these GPU ranges, so
    /// an engine reading them from guest memory has to [`Renderer::sync_ranges`] them first.
    fn holds_newer(&mut self, ranges: &[Range<u64>], ctx: &mut ExecCtx) -> bool {
        let _ = (ranges, ctx);
        false
    }

    /// Draw `engine.last_draw` indexed and instanced from five words the backend holds at GPU
    /// address `args`: index count, instance count, first index, base vertex and base instance,
    /// as Nintendo's indirect draws lay them out. While it draws, the constant buffer word at
    /// `constants` holds the base vertex and the one after it the base instance. Whether it
    /// drew; otherwise the caller brings the words back and runs the macro that reads them.
    fn draw_indexed_indirect(
        &mut self,
        engine: &Engine3D,
        args: u64,
        constants: u64,
        ctx: &mut ExecCtx,
    ) -> Result<bool> {
        let _ = (engine, args, constants, ctx);
        Ok(false)
    }

    /// Make guest memory agree with whatever the backend is holding. Draws
    /// must not block on readback; this is where waiting is allowed.
    fn flush(&mut self, ctx: &mut ExecCtx) -> Result<Flush> {
        let _ = ctx;
        Ok(Flush::Done)
    }

    /// [`Renderer::flush`] for an engine about to read `read` and overwrite `written` in guest
    /// memory: only what the backend holds there has to go back first.
    fn sync_ranges(
        &mut self,
        read: &[Range<u64>],
        written: &[Range<u64>],
        ctx: &mut ExecCtx,
    ) -> Result<Flush> {
        let _ = (read, written);
        self.flush(ctx)
    }

    /// Start getting a presented frame back without waiting for the ones already on their
    /// way; see [`Submit`]. `scanout` is the CPU address the display reads, when known; a
    /// backend may keep every other surface for later.
    fn submit_frame(&mut self, ctx: &mut ExecCtx, scanout: Option<u64>) -> Result<Submit> {
        let _ = (ctx, scanout);
        Ok(Submit::Done)
    }

    /// Whether the backend owns the screen: it shows frames itself, from [`Renderer::scan_out`]
    /// and [`Renderer::show_pixels`], and nothing else can paint there.
    fn has_screen(&self) -> bool {
        false
    }

    /// Show a presented buffer on the backend's screen straight from where the backend holds
    /// it, so the frame never goes through guest memory. `false`: it does not hold the buffer,
    /// or has no screen, and the frame has to be read from guest memory.
    fn scan_out(&mut self, ctx: &mut ExecCtx, shot: &ScanOut) -> Result<bool> {
        let _ = (ctx, shot);
        Ok(false)
    }

    /// Show a frame the engine composited on the CPU on the backend's screen. `false`: no screen.
    fn show_pixels(&mut self, frame: &Framebuffer) -> bool {
        let _ = frame;
        false
    }

    /// The newest [`Submit::Queued`] generation whose surfaces are all in guest memory.
    fn frames_landed(&mut self, ctx: &mut ExecCtx) -> Result<u64> {
        let _ = ctx;
        Ok(u64::MAX)
    }

    /// Hand every draw to the rasterizer (or stop), for comparing the two.
    fn force_software(&mut self, on: bool) {
        let _ = on;
    }

    /// Measure how long the device takes over each pass, or each draw, for [`Renderer::report`].
    fn set_device_timing(&mut self, timing: DeviceTiming) {
        let _ = timing;
    }

    /// Filter each frame as it is drawn onto the screen. A backend that does not draw onto
    /// the screen ignores it.
    fn set_post_filter(&mut self, filter: PostFilter) {
        let _ = filter;
    }

    /// What this backend has been doing, as the fields of a JSON object.
    fn report(&self, out: &mut crate::json::Object) {
        let _ = out;
    }

    /// Forget what is held for an address space that was closed.
    fn address_space_closed(&mut self, as_id: u32) {
        let _ = as_id;
    }

    /// Why the device was lost, once it has been and the backend wants replacing.
    fn lost(&self) -> Option<&str> {
        None
    }
}

/// What [`Renderer::set_device_timing`] measures the device's time by.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DeviceTiming {
    #[default]
    Off,
    /// Each pass, as the backend groups draws into them.
    Passes,
    /// Each draw in a pass of its own, which names the shaders a slow pass hides but undoes
    /// the grouping, so the totals are higher than in a normal run.
    Draws,
}

/// What [`Renderer::set_post_filter`] applies to a frame on its way to the screen.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum PostFilter {
    /// One texel to a pixel, the bytes as the guest wrote them.
    #[default]
    Off,
    /// Fast approximate anti-aliasing: edges found by luma contrast are blended along their
    /// direction.
    Fxaa,
}

/// Where a presented frame stands after [`Renderer::submit_frame`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Submit {
    /// Guest memory has the frame.
    Done,
    /// The frame lands with this generation; see [`Renderer::frames_landed`].
    Queued(u64),
    /// Readbacks already fill the queue, and this frame was not asked for.
    Full,
}

/// Whether a [`Renderer::flush`] finished, or wants asking again after the
/// host's event loop has run. Guest memory must not be read while `Pending`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Flush {
    /// Guest memory agrees with the backend.
    Done,
    /// A readback is in flight. Ask again once the host has run.
    Pending,
}

/// The CPU rasterizer: [`crate::gpu::raster`] for draws, and the 3D
/// engine's own clear paths. Stateless.
#[derive(Debug, Default, Clone, Copy)]
pub struct Software;

impl Renderer for Software {
    fn draw(&mut self, engine: &Engine3D, ctx: &mut ExecCtx) -> Result<()> {
        crate::gpu::raster::draw(engine, ctx)
    }

    fn clear_color(
        &mut self,
        engine: &Engine3D,
        ctx: &mut ExecCtx,
        target: u32,
        layer: u32,
        channels: [bool; 4],
    ) -> Result<()> {
        engine.clear_color(target, layer, channels, ctx)
    }

    fn clear_depth_stencil(
        &mut self,
        engine: &Engine3D,
        ctx: &mut ExecCtx,
        depth: bool,
        stencil: bool,
    ) -> Result<()> {
        engine.clear_depth_stencil(depth, stencil, ctx)
    }
}
