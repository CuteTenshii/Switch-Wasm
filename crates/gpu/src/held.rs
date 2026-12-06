//! Surfaces held on the device: uploads, depth loads, readbacks, and flushes.

use crate::builtin::{COPY_STENCIL_WGSL, LOAD_DEPTH_WGSL};
use crate::convert::{depth_texture_format, held_attachment_format, narrow, widen, Widen};
use crate::readback::{Held, Pending, Readback, Scratch, MAP_FAILED, MAP_READY, MAP_WAITING};
use crate::resources::guest_pages;
use crate::Retired;
use crate::{Gpu, Space, COPY_ALIGNMENT, MAX_FRAMES_IN_FLIGHT};
use switch_core::gpu::exec::ExecCtx;
use switch_core::gpu::renderer::{Flush, Submit};
use switch_core::gpu::upload::{DepthKind, Target, TextureKey};
use switch_core::mem::PAGE_BITS;
use switch_core::{Error, Result};

/// Past this much held across a present, it all goes back to guest memory and is freed.
const MAX_HELD_BYTES: u64 = 512 << 20;

/// Presents a retired surface waits to be held again before it goes back to guest memory.
const RETIRED_PRESENTS: u64 = 4;

/// Past this much retired at a present, the oldest go back to guest memory.
const MAX_RETIRED_BYTES: u64 = 256 << 20;

/// Guest memory a target's texels occupy; block-linear rows pad out to whole blocks.
pub(super) fn surface_span(target: &Target) -> std::ops::Range<u64> {
    let len =
        u64::from(target.layout.layer_stride(target.row_bytes, target.rows)).max(target.len());
    target.addr..target.addr + len
}

/// Whether a surface is held at every layer of `key`, so sampling it takes the device's
/// texels rather than guest memory's. A volume's interleaved slices are no surfaces of their own.
pub(super) fn every_layer_held(held: &switch_core::IdMap<u64, Held>, key: &TextureKey) -> bool {
    key.addr != 0
        && key.block_depth_gobs <= 1
        && (0..key.layers.max(1)).all(|layer| {
            held.contains_key(&(key.addr + u64::from(layer) * u64::from(key.layer_stride)))
        })
}

/// Record the pages of `held` the guest wrote. Only pages wholly the surface's count: other data
/// shares the rest, and the guest writing that says nothing about the surface's texels.
fn note_overwritten(held: &mut Held, ctx: &ExecCtx, written: &std::collections::HashSet<u32>) {
    let span = held_span(held);
    for (range, page) in gpu_pages(ctx, span) {
        let whole = range.end - range.start == 1 << PAGE_BITS;
        if whole && written.contains(&page) && !held.overwritten.iter().any(|(_, p)| *p == page) {
            held.overwritten.push((range, page));
        }
    }
}

/// Whether any of the `written` pages is one of the `watched`, both sorted: a surface's
/// pages are bounded, so most surfaces are passed over without a search.
fn watches_any(watched: &[u32], written: &[u32]) -> bool {
    let (Some(&first), Some(&last)) = (watched.first(), watched.last()) else {
        return false;
    };
    let from = written.partition_point(|&page| page < first);
    written[from..]
        .iter()
        .take_while(|&&page| page <= last)
        .any(|page| watched.binary_search(page).is_ok())
}

/// Whether two targets are one depth surface, one cropped from the other.
pub(super) fn crop_of_each_other(a: &Target, b: &Target) -> bool {
    let contains = |x: &Target, y: &Target| x.width >= y.width && x.height >= y.height;
    a.depth_kind().is_some()
        && Target {
            width: b.width,
            height: b.height,
            rows: b.rows,
            ..*a
        } == *b
        && (contains(a, b) || contains(b, a))
}

/// The memory a held surface owes, which a crop's target alone understates.
fn held_span(held: &Held) -> std::ops::Range<u64> {
    let span = surface_span(&held.target);
    match &held.other {
        Some(other) => span.start..span.end.max(surface_span(&other.target).end),
        None => span,
    }
}

pub(super) fn spans_overlap(a: &std::ops::Range<u64>, b: &std::ops::Range<u64>) -> bool {
    a.start < b.end && b.start < a.end
}

/// Spans by start, each with the furthest end of it and those starting before it, so one
/// binary search answers whether any overlaps a range as [`spans_overlap`] has it.
#[derive(Debug, Default)]
pub(crate) struct SurfaceSpans {
    starts: Vec<u64>,
    reach: Vec<u64>,
}

impl SurfaceSpans {
    pub(crate) fn of(spans: impl Iterator<Item = std::ops::Range<u64>>) -> SurfaceSpans {
        let mut spans: Vec<_> = spans.map(|span| (span.start, span.end)).collect();
        spans.sort_unstable();
        let mut furthest = 0;
        let reach = spans
            .iter()
            .map(|&(_, end)| {
                furthest = furthest.max(end);
                furthest
            })
            .collect();
        SurfaceSpans {
            starts: spans.into_iter().map(|(start, _)| start).collect(),
            reach,
        }
    }

    pub(crate) fn touches(&self, range: &std::ops::Range<u64>) -> bool {
        let before = self.starts.partition_point(|&start| start < range.end);
        before > 0 && self.reach[before - 1] > range.start
    }
}

impl Gpu {
    /// Make `as_id`'s surfaces and caches current, parking the previous address space's.
    pub(super) fn enter_space(&mut self, as_id: u32) {
        if as_id == self.space_id {
            return;
        }
        let space = self.parked.remove(&as_id).unwrap_or_default();
        let previous = std::mem::replace(&mut self.space, space);
        self.parked.insert(self.space_id, previous);
        self.space_id = as_id;
    }

    /// Destroy an address space's device textures; nothing is owed to guest memory that is gone.
    pub(super) fn drop_space(&mut self, space: Space) {
        self.submit_batch();
        for held in space.held.into_values() {
            held.texture.destroy();
            if let Some(other) = &held.other {
                other.texture.destroy();
            }
            if let Some(companion) = &held.companion {
                companion.texture.destroy();
            }
        }
        for pending in space.pending {
            pending.destroy();
        }
        for retired in space.retired {
            retired.held.texture.destroy();
        }
        for copy in space.held_copies.into_values() {
            copy.texture.destroy();
        }
        for held in space.globals.into_values() {
            held.buffer.destroy();
        }
        for input in space.inputs.into_values() {
            input.buffer.destroy();
        }
        for (key, made) in space.gpu_textures {
            let bytes = space.texture_cache.get(&key).map_or(0, |b| b.len() as u64);
            for (_, texture) in made {
                texture.destroy();
                self.gpu_texture_bytes = self.gpu_texture_bytes.saturating_sub(bytes);
            }
        }
        let cached: u64 = space.texture_cache.values().map(|b| b.len() as u64).sum();
        self.cached_bytes = self.cached_bytes.saturating_sub(cached);
    }

    /// The device texture for a surface, uploaded on first use.
    pub(super) fn hold(&mut self, target: &Target, ctx: &ExecCtx) -> Result<()> {
        if self.switch_crop(target, true)? {
            return Ok(());
        }
        match self.space.held.get(&target.addr) {
            // The same surface as last time.
            Some(held) if held.target == *target => return Ok(()),
            // A different surface at the same address: the guest rebound it.
            Some(_) => {
                if let Some(held) = self.space.held.remove(&target.addr) {
                    self.retire(held);
                }
            }
            None => {}
        }
        self.note_aliases(target);
        if self.resurrect(target, true)? {
            return Ok(());
        }
        let texture = self.upload_target(target, ctx)?;
        self.space.hold_surface(
            target.addr,
            Held {
                texture,
                target: *target,
                dirty: false,
                writes: 0,
                companion: None,
                watched: Vec::new(),
                overwritten: Vec::new(),
                other: None,
            },
        );
        Ok(())
    }

    /// A depth surface drawn beside colour targets of different sizes, cropped for the smaller,
    /// stays on the device at both sizes. Going through guest memory cost two readbacks and an
    /// upload a frame.
    pub(super) fn switch_crop(&mut self, target: &Target, keep_contents: bool) -> Result<bool> {
        let eligible = self.space.held.get(&target.addr).is_some_and(|held| {
            held.companion.is_none()
                && held.target != *target
                && crop_of_each_other(&held.target, target)
        });
        if !eligible {
            return Ok(false);
        }
        let Some(mut old) = self.space.held.remove(&target.addr) else {
            return Ok(false);
        };
        let mut new = match old.other.take() {
            Some(other) if other.target == *target => *other,
            earlier => {
                // A third size: the one before last may hold texels neither of the others does,
                // so the two are merged rather than it dropped. A title crops its
                // 384x376 shadow cascade to 384x360 and then to 320x180.
                if let Some(earlier) = earlier {
                    old.other = Some(earlier);
                    old = self.merge_crop(old);
                }
                Held {
                    texture: self.blank_target(target)?,
                    target: *target,
                    dirty: false,
                    writes: 0,
                    companion: None,
                    watched: Vec::new(),
                    overwritten: Vec::new(),
                    other: None,
                }
            }
        };
        if keep_contents {
            self.copy_depth(&old.texture, &new.texture);
            new.writes += 1;
        }
        self.crop_switches += 1;
        new.dirty |= old.dirty;
        // Pages are the larger surface's, whichever is current.
        if old.watched.len() > new.watched.len() {
            new.watched = old.watched.clone();
        }
        new.overwritten.extend(std::mem::take(&mut old.overwritten));
        new.other = Some(Box::new(old));
        self.space.hold_surface(target.addr, new);
        Ok(true)
    }

    /// A depth surface held as crops narrower colour targets drew it at, sampled at a larger
    /// size with the same rows, is held at that size instead: the crop already held at it or
    /// one that holds it, or guest memory with the crops drawn over its corner, the current one
    /// last. Each layer of an array is its own surface: a title's post-processing
    /// draws beside the last shadow cascade still bound, so that layer alone is held cropped.
    pub(super) fn hold_at_sampled_size(
        &mut self,
        upload: &switch_core::gpu::upload::TextureUpload,
        ctx: &ExecCtx,
    ) -> Result<()> {
        // A volume's slices interleave; none is a surface of its own size.
        if upload.key.block_depth_gobs > 1 {
            return Ok(());
        }
        for layer in 0..upload.layers.max(1) {
            let addr = upload.key.addr + u64::from(layer) * u64::from(upload.key.layer_stride);
            self.hold_layer_at_sampled_size(addr, upload, ctx)?;
        }
        Ok(())
    }

    /// [`Gpu::hold_at_sampled_size`] for the layer held at `addr`.
    fn hold_layer_at_sampled_size(
        &mut self,
        addr: u64,
        upload: &switch_core::gpu::upload::TextureUpload,
        ctx: &ExecCtx,
    ) -> Result<()> {
        let Some(held) = self.space.held.get(&addr) else {
            return Ok(());
        };
        let sampled = (upload.width, upload.height);
        let size = |target: &Target| (target.width, target.height);
        if held.target.depth_kind().is_none()
            || held.companion.is_some()
            || size(&held.target) == sampled
        {
            return Ok(());
        }
        // A padded surface is sampled out of its corner, which the shadow map pass draws.
        let holds_sampled = |target: &Target| {
            size(target) == sampled
                || (target.width >= sampled.0
                    && target.height >= sampled.1
                    && crate::same_rows(target, &upload.key))
        };
        if let Some(other) = held.other.as_ref().filter(|o| holds_sampled(&o.target)) {
            let target = other.target;
            return self.switch_crop(&target, true).map(|_| ());
        }
        let full = Target {
            width: upload.width,
            height: upload.height,
            rows: upload.rows,
            ..held.target
        };
        let within = |target: &Target| target.width <= full.width && target.height <= full.height;
        if !crate::same_rows(&held.target, &upload.key)
            || !crop_of_each_other(&full, &held.target)
            || !within(&held.target)
            || held.other.as_ref().is_some_and(|o| !within(&o.target))
        {
            return Ok(());
        }
        let texture = self.upload_target(&full, ctx)?;
        let Some(mut crop) = self.space.held.remove(&addr) else {
            return Ok(());
        };
        let mut dirty = crop.dirty;
        if let Some(other) = crop.other.take() {
            self.copy_depth(&other.texture, &texture);
            dirty |= other.dirty;
            self.scratch.push(Scratch::Texture(other.texture));
        }
        self.copy_depth(&crop.texture, &texture);
        self.scratch.push(Scratch::Texture(crop.texture));
        self.crop_switches += 1;
        self.space.hold_surface(
            full.addr,
            Held {
                texture,
                target: full,
                dirty,
                writes: crop.writes + 1,
                companion: None,
                watched: Vec::new(),
                other: None,
                overwritten: Vec::new(),
            },
        );
        Ok(())
    }

    /// The whole surface for a readback, with what the crop holds in it.
    fn merge_crop(&mut self, mut held: Held) -> Held {
        let Some(other) = held.other.take() else {
            return held;
        };
        let mut other = *other;
        // Destroyed after the batch, whose draws may use either.
        if held.target.width >= other.target.width && held.target.height >= other.target.height {
            held.dirty |= other.dirty;
            held.overwritten.append(&mut other.overwritten);
            self.scratch.push(Scratch::Texture(other.texture));
            held
        } else {
            self.copy_depth(&held.texture, &other.texture);
            other.dirty |= held.dirty;
            other.overwritten.append(&mut held.overwritten);
            self.scratch.push(Scratch::Texture(held.texture));
            other
        }
    }

    /// Draw the part of one depth texture that fits into the top left of another.
    fn copy_depth(&mut self, from: &wgpu::Texture, to: &wgpu::Texture) {
        let pipeline = self.depth_loader(to.format());
        let layout = self.first_group_layout(&pipeline);
        let source = from.create_view(&wgpu::TextureViewDescriptor {
            aspect: wgpu::TextureAspect::DepthOnly,
            ..Default::default()
        });
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("depth crop"),
            layout: &layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&source),
            }],
        });
        let view = to.create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = self.take_batch();
        {
            let timed = self.time_pass(|| "depth crop".into());
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("depth crop"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: self.render_timestamps(timed),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            // Past the smaller texture there is nothing to read.
            pass.set_scissor_rect(
                0,
                0,
                from.width().min(to.width()),
                from.height().min(to.height()),
            );
            pass.draw(0..3, 0..1);
        }
        self.restore_batch(encoder);
        if from.format().has_stencil_aspect() && to.format().has_stencil_aspect() {
            let mut mapping = Vec::with_capacity(32);
            for value in [0.0, 0.0, 1.0, 1.0, 0.0, 0.0] {
                mapping.extend_from_slice(&f32::to_le_bytes(value));
            }
            for value in [from.width(), from.height()] {
                mapping.extend_from_slice(&(value.saturating_sub(1) as f32).to_le_bytes());
            }
            let rect = (
                0,
                0,
                from.width().min(to.width()),
                from.height().min(to.height()),
            );
            self.copy_stencil(from, to, &mapping, rect);
        }
    }

    /// Draw `from`'s stencil into `to`'s over `rect` (x, y, width, height), each texel taking
    /// the one `mapping` (the uniform [`COPY_STENCIL_WGSL`] reads) picks.
    pub(super) fn copy_stencil(
        &mut self,
        from: &wgpu::Texture,
        to: &wgpu::Texture,
        mapping: &[u8],
        (x, y, width, height): (u32, u32, u32, u32),
    ) {
        let pipelines = self.stencil_copiers(to.format());
        let mapping = self.buffer("stencil copy", mapping, wgpu::BufferUsages::UNIFORM);
        let source = from.create_view(&wgpu::TextureViewDescriptor {
            aspect: wgpu::TextureAspect::StencilOnly,
            ..Default::default()
        });
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("stencil copy"),
            layout: &pipelines[0].get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&source),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: mapping.as_entire_binding(),
                },
            ],
        });
        let view = to.create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = self.take_batch();
        {
            let timed = self.time_pass(|| "stencil copy".into());
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("stencil copy"),
                color_attachments: &[],
                depth_stencil_attachment: Some(crate::depth_attachment(&view, to.format(), None)),
                timestamp_writes: self.render_timestamps(timed),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_scissor_rect(x, y, width, height);
            for (bit, pipeline) in pipelines.iter().enumerate() {
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &group, &[]);
                pass.set_stencil_reference(if bit == 0 { 0 } else { 0xFF });
                pass.draw(0..3, 0..1);
            }
        }
        self.restore_batch(encoder);
    }

    /// Write one held surface back into guest memory and stop holding it.
    fn flush_one(&mut self, addr: u64) {
        let Some(held) = self.space.held.remove(&addr) else {
            return;
        };
        self.ask_for(held);
    }

    /// Ask for a surface back and keep it held, clean: it is what guest memory will say once the
    /// readback lands, so the next draw into it uploads nothing. A swap chain's buffers come back
    /// round to round.
    fn send_back_kept(&mut self, addr: u64) {
        let Some(held) = self.space.held.get(&addr) else {
            return;
        };
        if held.companion.is_some() || held.other.is_some() || held.target.depth_kind().is_some() {
            self.flush_one(addr);
            return;
        }
        let (target, texture, dirty) = (held.target, held.texture.clone(), held.dirty);
        let kept = kept_pages(held);
        if dirty {
            let span = surface_span(&target);
            self.settle_retired_where(|other| spans_overlap(other, &span));
            self.submit_batch();
            let pending = self.start_read_back(&target, &texture, kept);
            self.space.joins += 1;
            self.space.pending.push(pending);
        }
        if let Some(held) = self.space.held.get_mut(&addr) {
            held.dirty = false;
            held.watched.clear();
            held.overwritten.clear();
            self.space.unwatched.push(addr);
        }
    }

    /// Ask for a surface back without waiting, and stop holding it; [`Gpu::flush`] collects it.
    /// A surface the guest rebinds goes back at once rather than at the next `submit_frame`,
    /// which a frame shown on the device skips: a title rebinds its G-buffer memory
    /// every frame, and the textures waiting ran the GPU out of memory.
    pub(super) fn ask_for(&mut self, held: Held) {
        // Retired surfaces under it are older, so they land first.
        let span = held_span(&held);
        self.settle_retired_where(|other| spans_overlap(other, &span));
        self.send_back(held);
    }

    /// Stop holding a surface the guest rebound or overlapped and keep its texture, rather than
    /// reading it back: a title cycles its render targets through the same memory
    /// every frame, and reading each back was most of what its frames waited on in a browser.
    /// Held again as the same surface, it comes back as it was ([`Gpu::resurrect`]); anything
    /// reading its memory sends it back first ([`Gpu::settle_retired_where`]), and so does a
    /// few presents unused ([`Gpu::age_retired`]). One the guest wrote over, or held through a
    /// companion, goes back at once. One held at two sizes is kept as one, as it would go back:
    /// BotW's depth buffer, held beside a 16x1 crop, went back 3.7 MB at a time every other frame.
    pub(super) fn retire(&mut self, held: Held) {
        let held = if held.overwritten.is_empty() && held.companion.is_none() {
            self.merge_crop(held)
        } else {
            held
        };
        if !held.overwritten.is_empty() || held.companion.is_some() || held.other.is_some() {
            self.ask_for(held);
            return;
        }
        self.surfaces_retired += 1;
        self.space.retired_spans.push(held_span(&held));
        self.space.joins += 1;
        self.space.retired.push(Retired {
            held,
            presented: self.frames_presented,
        });
    }

    /// Hold `target` again from the retired surface that was it, or that it is a crop of or
    /// holds as a crop, switched to its size with `keep_contents` as [`Gpu::switch_crop`] does.
    /// Guest memory is stale under a retired surface, so a crop of one is never uploaded.
    pub(super) fn resurrect(&mut self, target: &Target, keep_contents: bool) -> Result<bool> {
        let retired = &self.space.retired;
        let Some(at) = retired
            .iter()
            .position(|retired| retired.held.target == *target)
            .or_else(|| {
                retired
                    .iter()
                    .position(|retired| crop_of_each_other(&retired.held.target, target))
            })
        else {
            return Ok(false);
        };
        let retired = self.space.retired.remove(at);
        self.surfaces_resurrected += 1;
        let exact = retired.held.target == *target;
        self.space.hold_surface(target.addr, retired.held);
        if exact {
            return Ok(true);
        }
        self.switch_crop(target, keep_contents)
    }

    /// Send back, oldest first, the retired surfaces whose memory `under` takes in.
    pub(super) fn settle_retired_where(
        &mut self,
        mut under: impl FnMut(&std::ops::Range<u64>) -> bool,
    ) {
        let mut at = 0;
        while at < self.space.retired.len() {
            if under(&held_span(&self.space.retired[at].held)) {
                let retired = self.space.retired.remove(at);
                self.send_back(retired.held);
            } else {
                at += 1;
            }
        }
    }

    /// At a present: send back the retired surfaces not held again for a few presents, and the
    /// oldest while they come to more than the budget.
    pub(super) fn age_retired(&mut self) {
        let now = self.frames_presented;
        let mut bytes: u64 = self.space.retired.iter().map(|r| r.held.target.len()).sum();
        let mut at = 0;
        while at < self.space.retired.len() {
            let retired = &self.space.retired[at];
            if now.saturating_sub(retired.presented) > RETIRED_PRESENTS || bytes > MAX_RETIRED_BYTES
            {
                bytes -= retired.held.target.len();
                let retired = self.space.retired.remove(at);
                self.send_back(retired.held);
            } else {
                at += 1;
            }
        }
    }

    /// [`Gpu::ask_for`] without settling the retired surfaces under it first.
    fn send_back(&mut self, held: Held) {
        self.submit_batch();
        let held = self.merge_crop(held);
        // A companion's contents must be in the surface before it is copied.
        if let Some(companion) = &held.companion {
            let depth = held.target.depth_kind().is_some();
            if let Err(why) = self.resolve_into(&held.texture, companion, depth) {
                self.fall_back(format!("putting a companion surface back: {why}"));
            }
        }
        // A surface nothing drew into is already what guest memory says.
        if held.dirty {
            let pending = self.start_read_back(&held.target, &held.texture, kept_pages(&held));
            self.space.joins += 1;
            self.space.pending.push(pending);
        }
        // Destroyed rather than dropped, so a browser frees it without waiting for GC.
        self.destroy_texture(&held.texture);
        if let Some(companion) = &held.companion {
            companion.texture.destroy();
        }
    }

    /// Whether `target` is held as 32-bit floats for its 16-bit unorm channels; see
    /// [`held_attachment_format`].
    pub(super) fn holds_widened(&self, target: &Target) -> bool {
        target.depth_kind().is_none()
            && held_attachment_format(self.features(), target.format)
                .is_ok_and(|(_, widening)| widening == Widen::Unorm16)
    }

    fn upload_target(&mut self, target: &Target, ctx: &ExecCtx) -> Result<wgpu::Texture> {
        if let Some(kind) = target.depth_kind() {
            return self.upload_depth_target(target, kind, ctx);
        }
        let (format, widening) = held_attachment_format(self.features(), target.format)?;
        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("render target"),
            size: wgpu::Extent3d {
                width: target.width,
                height: target.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let mut rows = target.read(ctx)?;
        let mut row_bytes = target.row_bytes;
        if widening == Widen::Unorm16 {
            rows = widen(&rows, widening);
            row_bytes *= 2;
        }
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &rows,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(row_bytes),
                rows_per_image: Some(target.rows),
            },
            wgpu::Extent3d {
                width: target.width,
                height: target.height,
                depth_or_array_layers: 1,
            },
        );
        Ok(texture)
    }

    /// Upload a depth surface: `depth16unorm` by a copy, `depth32float`, which no copy can
    /// write, via an `r32float` staging image and a pass. See [`LOAD_DEPTH_WGSL`].
    fn upload_depth_target(
        &mut self,
        target: &Target,
        kind: DepthKind,
        ctx: &ExecCtx,
    ) -> Result<wgpu::Texture> {
        let format = depth_texture_format(target, self.features())
            .ok_or_else(|| Error::Gpu("upload: not a depth surface".into()))?;
        let size = wgpu::Extent3d {
            width: target.width,
            height: target.height,
            depth_or_array_layers: 1,
        };
        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("depth target"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        // A cropped target takes the left of each row.
        let values = target.read_depth(ctx, target.width)?;
        // The guest's 16-bit values are the texels as they are. A pass, a staging image twice the
        // size and a submit for each were most of what a title uploaded.
        if kind == DepthKind::Unorm16 {
            self.queue.write_texture(
                texture.as_image_copy(),
                &values,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(target.width * 2),
                    rows_per_image: Some(target.height),
                },
                size,
            );
            return Ok(texture);
        }
        // The staging image is always `r32float`.
        let staging = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("depth upload"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let floats: Vec<u8> = match kind {
            DepthKind::Float32 => values,
            DepthKind::Unorm16 => values
                .as_chunks::<2>()
                .0
                .iter()
                .flat_map(|v| {
                    let stored = u16::from_le_bytes(*v);
                    (f32::from(stored) / 65535.0).to_le_bytes()
                })
                .collect(),
        };
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &staging,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &floats,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(target.width * 4),
                rows_per_image: Some(target.height),
            },
            size,
        );
        self.load_depth(&texture, &staging, format)?;
        staging.destroy();
        if format.has_stencil_aspect() {
            self.write_stencil(&texture, target, ctx)?;
        }
        Ok(texture)
    }

    /// Fill a held depth texture's stencil aspect from guest memory.
    pub(super) fn write_stencil(
        &self,
        texture: &wgpu::Texture,
        target: &Target,
        ctx: &ExecCtx,
    ) -> Result<()> {
        let stencil = target.read_stencil(ctx, target.width)?;
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::StencilOnly,
            },
            &stencil,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(target.width),
                rows_per_image: Some(target.height),
            },
            texture.size(),
        );
        Ok(())
    }

    /// Draw `staging` into `texture`'s depth.
    pub(super) fn load_depth(
        &mut self,
        texture: &wgpu::Texture,
        staging: &wgpu::Texture,
        format: wgpu::TextureFormat,
    ) -> Result<()> {
        for layer in 0..texture.depth_or_array_layers() {
            self.load_depth_layer(texture, layer, staging, layer, format)?;
        }
        Ok(())
    }

    /// One layer at a time: a depth attachment is a single layer.
    pub(super) fn load_depth_layer(
        &mut self,
        texture: &wgpu::Texture,
        layer: u32,
        staging: &wgpu::Texture,
        staging_layer: u32,
        format: wgpu::TextureFormat,
    ) -> Result<()> {
        let one_layer = |base_array_layer: u32| wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2),
            base_array_layer,
            array_layer_count: Some(1),
            ..Default::default()
        };
        let pipeline = self.depth_loader(format);
        let layout = self.first_group_layout(&pipeline);
        // A held depth surface standing in for the staging image is read through its depth.
        let view = staging.create_view(&wgpu::TextureViewDescriptor {
            aspect: match staging.format().has_depth_aspect() {
                true => wgpu::TextureAspect::DepthOnly,
                false => wgpu::TextureAspect::All,
            },
            ..one_layer(staging_layer)
        });
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("depth upload"),
            layout: &layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&view),
            }],
        });
        let target = texture.create_view(&one_layer(layer));
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("depth upload"),
            });
        {
            let timed = self.time_pass(|| "depth upload".into());
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("depth upload"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &target,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: self.render_timestamps(timed),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.draw(0..3, 0..1);
        }
        self.submit_with_batch(encoder);
        Ok(())
    }

    /// [`COPY_STENCIL_WGSL`]'s nine pipelines for this format, built once.
    fn stencil_copiers(&mut self, format: wgpu::TextureFormat) -> Vec<wgpu::RenderPipeline> {
        if !self.stencil_copiers.is_empty() {
            return self.stencil_copiers.clone();
        }
        let (_, module) = self.module("copy stencil", COPY_STENCIL_WGSL);
        // One layout for all nine, so one bind group serves them.
        let group_layout = self
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("copy stencil"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Uint,
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });
        let layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("copy stencil"),
                bind_group_layouts: &[Some(&group_layout)],
                immediate_size: 0,
            });
        let replace = wgpu::StencilFaceState {
            compare: wgpu::CompareFunction::Always,
            fail_op: wgpu::StencilOperation::Replace,
            depth_fail_op: wgpu::StencilOperation::Replace,
            pass_op: wgpu::StencilOperation::Replace,
        };
        self.stencil_copiers = (0..9u32)
            .map(|step| {
                let bit = if step == 0 { 0 } else { 1u32 << (step - 1) };
                self.device
                    .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                        label: Some("copy stencil"),
                        layout: Some(&layout),
                        vertex: wgpu::VertexState {
                            module: &module,
                            entry_point: Some("vs_main"),
                            compilation_options: Default::default(),
                            buffers: &[],
                        },
                        primitive: wgpu::PrimitiveState::default(),
                        depth_stencil: Some(wgpu::DepthStencilState {
                            format,
                            depth_write_enabled: Some(false),
                            depth_compare: Some(wgpu::CompareFunction::Always),
                            stencil: wgpu::StencilState {
                                front: replace,
                                back: replace,
                                read_mask: 0xFF,
                                write_mask: if step == 0 { 0xFF } else { bit },
                            },
                            bias: wgpu::DepthBiasState::default(),
                        }),
                        multisample: wgpu::MultisampleState::default(),
                        fragment: Some(wgpu::FragmentState {
                            module: &module,
                            entry_point: Some("fs_main"),
                            compilation_options: wgpu::PipelineCompilationOptions {
                                constants: &[("bit", f64::from(bit))],
                                ..Default::default()
                            },
                            targets: &[],
                        }),
                        multiview_mask: None,
                        cache: None,
                    })
            })
            .collect();
        self.stencil_copiers.clone()
    }

    /// `pipeline`'s first bind group layout, asked of the device once: each ask is a call into
    /// the browser's GPU process, and the backend's own passes run hundreds of times a frame.
    pub(super) fn first_group_layout(
        &mut self,
        pipeline: &wgpu::RenderPipeline,
    ) -> wgpu::BindGroupLayout {
        if let Some(layout) = self.first_group_layouts.get(pipeline) {
            return layout.clone();
        }
        let layout = pipeline.get_bind_group_layout(0);
        self.first_group_layouts
            .insert(pipeline.clone(), layout.clone());
        layout
    }

    /// The depth loader for this format, built once.
    pub(super) fn depth_loader(&mut self, format: wgpu::TextureFormat) -> wgpu::RenderPipeline {
        if let Some(pipeline) = self.depth_loaders.get(&format) {
            return pipeline.clone();
        }
        let (_, module) = self.module("load depth", LOAD_DEPTH_WGSL);
        let pipeline = self
            .device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("load depth"),
                layout: None,
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: Some(wgpu::DepthStencilState {
                    format,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Always),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some("fs_main"),
                    compilation_options: Default::default(),
                    targets: &[],
                }),
                multiview_mask: None,
                cache: None,
            });
        self.depth_loaders.insert(format, pipeline.clone());
        pipeline
    }

    /// Start copying a surface off the device, with rows padded to 256 bytes.
    fn start_read_back(
        &mut self,
        target: &Target,
        texture: &wgpu::Texture,
        kept: Vec<u32>,
    ) -> Pending {
        let widened = self.holds_widened(target);
        // Device row width, which for depth or a widened target is not the guest's.
        let row_bytes = match target.depth_kind() {
            Some(kind) => target.width * kind.unit(),
            None if widened => target.row_bytes * 2,
            None => target.row_bytes,
        };
        let aspect = match target.depth_kind() {
            Some(_) => wgpu::TextureAspect::DepthOnly,
            None => wgpu::TextureAspect::All,
        };
        let padded = row_bytes.div_ceil(COPY_ALIGNMENT) * COPY_ALIGNMENT;
        // A stencil aspect follows the depth rows, one byte a texel.
        let stencil = texture.format().has_stencil_aspect().then(|| {
            let offset = u64::from(padded) * u64::from(target.rows);
            (
                offset,
                target.width.div_ceil(COPY_ALIGNMENT) * COPY_ALIGNMENT,
            )
        });
        let stencil_bytes = stencil.map_or(0, |(_, row)| u64::from(row) * u64::from(target.height));
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: u64::from(padded) * u64::from(target.rows) + stencil_bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("readback"),
            });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded),
                    rows_per_image: Some(target.rows),
                },
            },
            wgpu::Extent3d {
                width: target.width,
                height: target.height,
                depth_or_array_layers: 1,
            },
        );
        if let Some((offset, row)) = stencil {
            encoder.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::StencilOnly,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &staging,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset,
                        bytes_per_row: Some(row),
                        rows_per_image: Some(target.height),
                    },
                },
                wgpu::Extent3d {
                    width: target.width,
                    height: target.height,
                    depth_or_array_layers: 1,
                },
            );
        }
        self.submit_with_batch(encoder);

        // Asked for, not waited on.
        let state = std::sync::Arc::new(std::sync::atomic::AtomicU8::new(MAP_WAITING));
        let sink = state.clone();
        staging.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let done = if r.is_ok() { MAP_READY } else { MAP_FAILED };
            sink.store(done, std::sync::atomic::Ordering::Release);
        });
        Pending {
            staging,
            what: Readback::Surface {
                target: *target,
                row_bytes,
                padded,
                widened,
                kept,
                stencil,
            },
            generation: self.space.asked,
            state,
        }
    }

    /// Ask for the buffers atomics wrote back, without waiting; [`Gpu::flush`] collects them.
    fn ask_for_globals(&mut self) {
        self.ask_for_globals_where(|_| true);
    }

    /// Send back the held buffers whose span `wanted` picks.
    fn ask_for_globals_where(&mut self, wanted: impl Fn(&std::ops::Range<u64>) -> bool) {
        let (now, later) = std::mem::take(&mut self.space.globals)
            .into_iter()
            .partition(|(addr, held)| wanted(&(*addr..*addr + held.original.len() as u64)));
        self.space.globals = later;
        let now: Vec<(u64, crate::readback::HeldGlobal)> = now.into_iter().collect();
        for (addr, held) in now {
            let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("readback"),
                size: held.original.len() as u64,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("readback"),
                });
            encoder.copy_buffer_to_buffer(&held.buffer, 0, &staging, 0, held.original.len() as u64);
            self.submit_with_batch(encoder);
            let state = std::sync::Arc::new(std::sync::atomic::AtomicU8::new(MAP_WAITING));
            let sink = state.clone();
            staging.slice(..).map_async(wgpu::MapMode::Read, move |r| {
                let done = if r.is_ok() { MAP_READY } else { MAP_FAILED };
                sink.store(done, std::sync::atomic::Ordering::Release);
            });
            self.space.joins += 1;
            self.space.pending.push(Pending {
                staging,
                what: Readback::Global {
                    addr,
                    original: held.original,
                    source: held.buffer,
                },
                generation: self.space.asked,
                state,
            });
        }
    }

    /// Copy a finished readback into guest memory, dropping the row padding.
    fn land(&self, pending: &Pending, ctx: &mut ExecCtx) -> Result<()> {
        let slice = pending.staging.slice(..);
        let mapped = slice
            .get_mapped_range()
            .map_err(|e| Error::Gpu(format!("mapping the readback: {e}")))?;
        let outcome = match &pending.what {
            // The guest unmapped the surface while its readback was in flight.
            Readback::Surface { target, .. } if ctx.vmm.translate(target.addr).is_none() => Ok(()),
            // Colour writes straight from the padded mapping; depth repacks.
            Readback::Surface {
                target,
                row_bytes,
                padded,
                widened,
                kept,
                stencil,
            } => {
                let page = 1usize << PAGE_BITS;
                let mut guest = vec![0u8; kept.len() * page];
                for (bytes, &at) in guest.chunks_exact_mut(page).zip(kept) {
                    ctx.mem.read_into(u64::from(at) << PAGE_BITS, bytes)?;
                }
                let unpadded = || {
                    let mut rows = Vec::with_capacity((row_bytes * target.rows) as usize);
                    for y in 0..target.rows {
                        let at = (y * padded) as usize;
                        rows.extend_from_slice(&mapped[at..at + *row_bytes as usize]);
                    }
                    rows
                };
                match target.depth_kind() {
                    None if *widened => target.write(ctx, &narrow(&unpadded())),
                    None => target.write_strided(ctx, &mapped, *padded),
                    Some(_) => {
                        let stencil = stencil.map(|(offset, row)| {
                            let width = target.width as usize;
                            (0..target.height as usize)
                                .flat_map(|y| {
                                    let at = offset as usize + y * row as usize;
                                    mapped[at..at + width].iter().copied()
                                })
                                .collect::<Vec<u8>>()
                        });
                        target.write_depth(ctx, &unpadded(), stencil.as_deref(), target.width)
                    }
                }
                .and_then(|()| {
                    guest
                        .chunks_exact(page)
                        .zip(kept)
                        .try_for_each(|(bytes, &at)| {
                            ctx.mem.write_bytes(u64::from(at) << PAGE_BITS, bytes)
                        })
                })
            }
            Readback::Global { addr, original, .. } => {
                let words = mapped
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(original.as_chunks::<4>().0);
                (0u64..)
                    .zip(words)
                    .filter(|(_, (now, was))| now != was)
                    .try_for_each(|(word, (now, _))| {
                        let value = u32::from_le_bytes(*now);
                        ctx.write_u32(addr + word * 4, value)
                    })
            }
        };
        drop(mapped);
        pending.staging.unmap();
        // Destroyed rather than dropped; see [`Gpu::scratch`].
        pending.destroy();
        outcome
    }

    /// Put a depth readback back, repacked. A cropped target holds the left of each row.
    /// A new surface sharing memory with another at a different address only sees it through
    /// guest memory, which has to catch up.
    pub(super) fn note_aliases(&mut self, target: &Target) {
        let new = surface_span(target);
        let overlapped: Vec<u64> = self
            .space
            .held
            .values()
            .filter(|held| held.target.addr != target.addr && spans_overlap(&held_span(held), &new))
            .map(|held| held.target.addr)
            .collect();
        if !overlapped.is_empty() {
            self.syncs[3] += 1;
            self.space.aliased.extend(overlapped);
            self.space.aliased.push(target.addr);
        }
    }

    /// Whether a surface being drawn into shares memory with what is about to be read from it.
    /// What the guest wrote over since is current in guest memory.
    pub(super) fn note_read_of(&mut self, read: std::ops::Range<u64>) {
        self.settle_retired_where(|span| spans_overlap(span, &read));
        if self.space.held.values().any(|held| {
            held.dirty && spans_overlap(&held_span(held), &read) && !overwritten(held, &read)
        }) {
            self.syncs[4] += 1;
            self.space.sync_all = true;
        }
    }

    /// Start watching the pages of surfaces no readback is about to write, and send back the
    /// surfaces whose watched pages were written, which only the guest can have done.
    pub(super) fn watch_held(&mut self, ctx: &ExecCtx, written: &[u32]) {
        if !written.is_empty() {
            let mut sorted = written.to_vec();
            sorted.sort_unstable();
            sorted.dedup();
            let written: std::collections::HashSet<u32> = written.iter().copied().collect();
            let mut hit = Vec::new();
            for held in self.space.held.values_mut() {
                if !watches_any(&held.watched, &sorted) {
                    continue;
                }
                hit.push(held.target.addr);
                note_overwritten(held, ctx, &written);
            }
            if !hit.is_empty() {
                self.syncs[5] += 1;
                self.space.aliased.extend(hit);
            }
            let mut written_over = Vec::new();
            let mut at = 0;
            while at < self.space.retired.len() {
                let held = &mut self.space.retired[at].held;
                if watches_any(&held.watched, &sorted) {
                    note_overwritten(held, ctx, &written);
                    written_over.push(self.space.retired.remove(at).held);
                } else {
                    at += 1;
                }
            }
            for held in written_over {
                self.send_back(held);
            }
        }
        // Run before every draw, when nearly every held surface is watched already.
        if self.space.unwatched.is_empty() {
            return;
        }
        let pending: Vec<_> = self
            .space
            .pending
            .iter()
            .filter_map(|pending| pending.target().map(surface_span))
            .collect();
        let mut listed = std::mem::take(&mut self.space.unwatched);
        listed.sort_unstable();
        listed.dedup();
        for addr in listed {
            let Some(held) = self.space.held.get_mut(&addr) else {
                continue;
            };
            if !held.watched.is_empty() {
                continue;
            }
            let span = held_span(held);
            if !pending.iter().any(|p| spans_overlap(p, &span)) {
                let mut pages = guest_pages(ctx, span.start, span.end - span.start);
                pages.sort_unstable();
                pages.dedup();
                held.watched = pages;
                for &page in &held.watched {
                    ctx.mem.mark_gpu_page(u64::from(page) << PAGE_BITS);
                }
            }
            if held.watched.is_empty() {
                self.space.unwatched.push(addr);
            }
        }
    }

    /// Ask for only the surface the display reads, with whatever the guest rebound.
    fn ask_for_scanout(&mut self, scanout: Option<u64>) {
        timed!(self, flush_ask, {
            self.space.asked += 1;
            if let Some(addr) = scanout {
                self.send_back_kept(addr);
            }
            for addr in std::mem::take(&mut self.space.aliased) {
                if let Some(held) = self.space.held.remove(&addr) {
                    self.retire(held);
                }
            }
            self.ask_for_globals();
        });
    }

    /// Ask for every held surface as one generation.
    fn ask_for_all(&mut self) {
        timed!(self, flush_ask, {
            self.space.sync_all = false;
            self.space.aliased.clear();
            self.space.asked += 1;
            self.settle_retired_where(|_| true);
            let addresses: Vec<u64> = self.space.held.keys().copied().collect();
            for addr in addresses {
                self.flush_one(addr);
            }
            self.ask_for_globals();
        });
    }

    /// Check on the readbacks, then land the oldest ones that have arrived.
    pub(super) fn land_ready(&mut self, ctx: &mut ExecCtx) -> Result<()> {
        use std::sync::atomic::Ordering;
        let polled = if self.defer_readbacks {
            self.device.poll(wgpu::PollType::Poll)
        } else {
            self.device.poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: Some(std::time::Duration::from_secs(5)),
            })
        };
        let _ = polled;
        while let Some(first) = self.space.pending.first() {
            match first.state.load(Ordering::Acquire) {
                MAP_WAITING => break,
                MAP_FAILED => {
                    self.space.pending.remove(0).destroy();
                    return Err(Error::Gpu(match self.device_error() {
                        Some(e) => format!("the readback was not mapped: {e}"),
                        None => "the readback was not mapped".into(),
                    }));
                }
                _ => {
                    let pending = self.space.pending.remove(0);
                    self.land(&pending, ctx)?;
                }
            }
        }
        Ok(())
    }

    /// The newest ask whose readbacks have all landed.
    pub(super) fn landed(&self) -> u64 {
        self.space
            .pending
            .first()
            // A surface sent back before the first ask carries generation 0: nothing has landed.
            .map_or(self.space.asked, |p| p.generation.saturating_sub(1))
    }

    /// Start a presented frame's readbacks while earlier frames' are still on their way.
    ///
    /// Only the surface the display reads goes back; the rest stay on the device, since
    /// a readback and a re-upload per surface per frame was most of a frame's time. Whatever
    /// reads guest memory instead flushes first, or asks for this to do it all ([`Space::sync_all`]).
    /// A guest reading a render target's memory directly, with no copy, is not seen.
    pub(super) fn submit_frame_inner(
        &mut self,
        ctx: &mut ExecCtx,
        scanout: Option<u64>,
    ) -> Result<Submit> {
        if self.give_up() {
            return Ok(Submit::Done);
        }
        self.submit_batch();
        self.release_scratch();
        let held_bytes: u64 = self.space.held.values().map(|h| h.target.len()).sum();
        let everything = scanout.is_none()
            || self.sync_every_present
            || self.space.sync_all
            || held_bytes > MAX_HELD_BYTES;
        for (cause, hit) in [
            scanout.is_none(),
            held_bytes > MAX_HELD_BYTES,
            self.space.sync_all,
        ]
        .into_iter()
        .enumerate()
        {
            self.syncs[cause] += u64::from(hit);
        }
        let shown = scanout.and_then(|cpu| {
            self.space
                .held
                .values()
                .map(|held| &held.target)
                .find_map(|target| {
                    (ctx.vmm.translate(target.addr).map(|(at, _)| at) == Some(cpu))
                        .then_some(target.addr)
                })
        });
        let owed = !self.space.globals.is_empty()
            || if everything {
                !self.space.held.is_empty()
            } else {
                shown.is_some()
                    || self
                        .space
                        .aliased
                        .iter()
                        .any(|addr| self.space.held.contains_key(addr))
            };
        if owed {
            let mut asks: Vec<u64> = self.space.pending.iter().map(|p| p.generation).collect();
            asks.dedup();
            if asks.len() >= MAX_FRAMES_IN_FLIGHT {
                return Ok(Submit::Full);
            }
            if everything {
                self.ask_for_all();
            } else {
                self.ask_for_scanout(shown);
            }
        }
        self.space.aliased.clear();
        self.age_retired();
        timed!(self, flush_wait, self.land_ready(ctx))?;
        if self.space.pending.is_empty() {
            return Ok(Submit::Done);
        }
        // A readback outlived the call that asked for it. See [`Gpu::deferred_readbacks`].
        self.deferred_readbacks = true;
        Ok(Submit::Queued(self.space.asked))
    }

    pub(super) fn frames_landed_inner(&mut self, ctx: &mut ExecCtx) -> Result<u64> {
        if self.give_up() {
            return Ok(u64::MAX);
        }
        timed!(self, flush_wait, self.land_ready(ctx))?;
        Ok(self.landed())
    }

    pub(super) fn flush_inner(&mut self, ctx: &mut ExecCtx) -> Result<Flush> {
        // After a loss, report rather than error: a flush also runs inside GPU submissions.
        if self.give_up() {
            return Ok(Flush::Done);
        }
        self.submit_batch();
        self.release_scratch();
        // Nothing held, owed or in flight: nothing to do (and no poll).
        if self.space.held.is_empty()
            && self.space.retired.is_empty()
            && self.space.globals.is_empty()
            && self.space.pending.is_empty()
        {
            return Ok(Flush::Done);
        }
        // Only once per frame.
        if self.space.pending.is_empty() {
            self.ask_for_all();
        }
        self.wait_and_land(ctx)
    }

    /// [`Gpu::flush_inner`] for an engine about to read `read` and overwrite `written`: only what
    /// is held there goes back. A surface only read stays held, as a scanned-out one does.
    pub(super) fn sync_ranges_inner(
        &mut self,
        read: &[std::ops::Range<u64>],
        written: &[std::ops::Range<u64>],
        ctx: &mut ExecCtx,
    ) -> Result<Flush> {
        if self.give_up() {
            return Ok(Flush::Done);
        }
        self.submit_batch();
        self.release_scratch();
        let touches = |span: &std::ops::Range<u64>, ranges: &[std::ops::Range<u64>]| {
            ranges.iter().any(|range| spans_overlap(span, range))
        };
        timed!(self, flush_ask, {
            self.space.asked += 1;
            self.settle_retired_where(|span| touches(span, read) || touches(span, written));
            let mut owed: Vec<(u64, bool)> = self
                .space
                .held
                .iter()
                .filter_map(|(&addr, held)| {
                    let span = held_span(held);
                    let overwritten = touches(&span, written);
                    (overwritten || touches(&span, read)).then_some((addr, overwritten))
                })
                .collect();
            owed.sort_unstable();
            for (addr, overwritten) in owed {
                if overwritten {
                    self.flush_one(addr);
                } else {
                    self.send_back_kept(addr);
                }
            }
            self.ask_for_globals_where(|span| touches(span, read) || touches(span, written));
        });
        self.land_needed(ctx, |span| touches(span, read) || touches(span, written))
    }

    /// [`Gpu::wait_and_land`] for a sync of some ranges: land what is ready, oldest first up to
    /// the first still mapping, and wait only while a readback in flight touches what `needed`
    /// names. Readbacks asked for other reasons, such as a scan-out, no longer hold it up.
    fn land_needed(
        &mut self,
        ctx: &mut ExecCtx,
        needed: impl Fn(&std::ops::Range<u64>) -> bool,
    ) -> Result<Flush> {
        if self.space.pending.is_empty() {
            return Ok(Flush::Done);
        }
        let _ = timed!(self, flush_wait, {
            if self.defer_readbacks {
                self.device.poll(wgpu::PollType::Poll)
            } else {
                self.device.poll(wgpu::PollType::Wait {
                    submission_index: None,
                    timeout: Some(std::time::Duration::from_secs(5)),
                })
            }
        });
        use std::sync::atomic::Ordering;
        // In order, so an older readback of the same memory never lands over a newer one.
        let ready = self
            .space
            .pending
            .iter()
            .take_while(|p| p.state.load(Ordering::Acquire) != MAP_WAITING)
            .count();
        let landing: Vec<Pending> = self.space.pending.drain(..ready).collect();
        timed!(self, flush_land, {
            for pending in landing {
                if pending.state.load(Ordering::Acquire) == MAP_FAILED {
                    pending.destroy();
                    return Err(Error::Gpu(match self.device_error() {
                        Some(e) => format!("the readback was not mapped: {e}"),
                        None => "the readback was not mapped".into(),
                    }));
                }
                self.land(&pending, ctx)?;
            }
        });
        let still_needed = self.space.pending.iter().any(|pending| {
            let span = match pending.target() {
                Some(target) => surface_span(target),
                None => pending
                    .global_span()
                    .expect("a readback of a surface or a global"),
            };
            needed(&span)
        });
        if still_needed {
            // A readback outlived its flush. See [`Gpu::deferred_readbacks`].
            self.deferred_readbacks = true;
            return Ok(Flush::Pending);
        }
        Ok(Flush::Done)
    }

    /// Wait for the readbacks asked for and put them in guest memory.
    fn wait_and_land(&mut self, ctx: &mut ExecCtx) -> Result<Flush> {
        if self.space.pending.is_empty() {
            return Ok(Flush::Done);
        }
        // `Wait` blocks natively and does nothing on the web, where the present waits for a later slice.
        // `--defer-readbacks` skips it to reproduce the browser natively.
        let _ = timed!(self, flush_wait, {
            if self.defer_readbacks {
                self.device.poll(wgpu::PollType::Poll)
            } else {
                self.device.poll(wgpu::PollType::Wait {
                    submission_index: None,
                    timeout: Some(std::time::Duration::from_secs(5)),
                })
            }
        });
        use std::sync::atomic::Ordering;
        if self
            .space
            .pending
            .iter()
            .any(|p| p.state.load(Ordering::Acquire) == MAP_WAITING)
        {
            // A readback outlived its flush. See [`Gpu::deferred_readbacks`].
            self.deferred_readbacks = true;
            return Ok(Flush::Pending);
        }
        timed!(self, flush_land, {
            for pending in std::mem::take(&mut self.space.pending) {
                if pending.state.load(Ordering::Acquire) == MAP_FAILED {
                    pending.destroy();
                    // Include the device's reason if it left one.
                    return Err(Error::Gpu(match self.device_error() {
                        Some(e) => format!("the readback was not mapped: {e}"),
                        None => "the readback was not mapped".into(),
                    }));
                }
                self.land(&pending, ctx)?;
            }
        });
        Ok(Flush::Done)
    }
}

/// The CPU pages a readback of `held` must leave as the guest wrote them.
fn kept_pages(held: &Held) -> Vec<u32> {
    held.overwritten.iter().map(|&(_, page)| page).collect()
}

/// Whether the guest wrote over every page of `read` that `held` covers since watching began.
pub(super) fn overwritten(held: &Held, read: &std::ops::Range<u64>) -> bool {
    let span = held_span(held);
    let (start, end) = (read.start.max(span.start), read.end.min(span.end));
    let mut at = start;
    while at < end {
        let Some((range, _)) = held
            .overwritten
            .iter()
            .find(|(range, _)| range.contains(&at))
        else {
            return false;
        };
        at = range.end;
    }
    true
}

/// Each guest page under a GPU span, with the part of the span it backs.
fn gpu_pages(ctx: &ExecCtx, span: std::ops::Range<u64>) -> Vec<(std::ops::Range<u64>, u32)> {
    let page = 1u64 << PAGE_BITS;
    let mut pages = Vec::new();
    let mut at = span.start;
    while at < span.end {
        let Some((cpu, run)) = ctx.vmm.translate(at) else {
            break;
        };
        // To the end of this CPU page, the mapped run, or the span, whichever is first.
        let in_page = page - cpu % page;
        let take = in_page.min(run).min(span.end - at);
        if take == 0 {
            break;
        }
        // Page numbers of the 39-bit space fit a `u32`, as `Memory` keeps them.
        pages.push((at..at + take, (cpu >> PAGE_BITS) as u32));
        at += take;
    }
    pages
}

#[cfg(test)]
mod span_tests {
    use super::{spans_overlap, SurfaceSpans};

    /// Every span set, empty and nested ones included, answers as checking each span would.
    #[test]
    fn surface_spans_answer_as_each_span_would() {
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut next = |bound: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % bound
        };
        for _ in 0..500 {
            let spans: Vec<_> = (0..next(8))
                .map(|_| {
                    let start = next(64);
                    start..start + next(24)
                })
                .collect();
            let index = SurfaceSpans::of(spans.iter().cloned());
            for start in 0..96 {
                for len in 0..12 {
                    let range = start..start + len;
                    let expected = spans.iter().any(|span| spans_overlap(span, &range));
                    assert_eq!(
                        index.touches(&range),
                        expected,
                        "{range:?} against {spans:?}"
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod watch_tests {
    use super::watches_any;

    /// A written page is found among the watched ones wherever it falls, and only then.
    #[test]
    fn written_pages_are_found_among_the_watched_ones() {
        let watched = [3, 4, 9, 20, 21];
        for page in 0..30 {
            assert_eq!(
                watches_any(&watched, &[page]),
                watched.contains(&page),
                "page {page}"
            );
        }
        assert!(watches_any(&watched, &[0, 5, 21, 40]));
        assert!(!watches_any(&watched, &[0, 5, 10, 19, 22]));
        assert!(!watches_any(&[], &[1, 2]));
        assert!(!watches_any(&watched, &[]));
    }
}
