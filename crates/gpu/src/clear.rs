//! Clears on the device.

use crate::builtin::CLEAR_RECT_WGSL;
use crate::convert::{
    depth_texture_format, held_attachment_format, quantize_unorm16, write_mask, Widen,
};
use crate::readback::{Held, Scratch};
use crate::{ClearKey, Gpu, PendingClear, MAX_CLEAR_GROUPS};
use switch_core::gpu::engine::threed::Engine3D;
use switch_core::gpu::exec::ExecCtx;
use switch_core::gpu::pipeline::{self as state};
use switch_core::gpu::renderer::Renderer;
use switch_core::gpu::upload::Target;
use switch_core::Result;

/// What a clear writes into a depth surface; `None` leaves that part alone.
#[derive(Debug, Clone, Copy)]
pub(super) struct DepthClear {
    depth: Option<f32>,
    stencil: Option<u32>,
}

impl Gpu {
    /// Clear part or all of the surfaces a `ClearBuffers` names; whole clears skip the upload.
    fn clear_on_device(
        &mut self,
        color: Option<(Target, [f32; 4], [bool; 4])>,
        depth: Option<(Target, DepthClear)>,
        rect: state::ScissorRect,
        ctx: &ExecCtx,
    ) -> std::result::Result<(), String> {
        let extent = color.map(|(t, _, _)| t).or(depth.map(|(t, _)| t));
        let Some(extent) = extent else { return Ok(()) };
        let whole = rect.x0 == 0
            && rect.y0 == 0
            && rect.x1 >= extent.width
            && rect.y1 >= extent.height
            && color.is_none_or(|(_, _, channels)| channels.iter().all(|&c| c));
        if rect.x1 <= rect.x0 || rect.y1 <= rect.y0 {
            return Ok(());
        }
        // The rectangle pass writes floats.
        if !whole && color.is_some_and(|(target, _, _)| target.format.is_uint()) {
            return Err("a partial clear of an integer target".into());
        }
        let held_as = match color {
            Some((target, _, _)) => Some(
                held_attachment_format(self.features(), target.format)
                    .map_err(|e| format!("{e:?}"))?,
            ),
            None => None,
        };
        // A target held wider stores the value its surface would.
        let color = color
            .zip(held_as)
            .map(|((target, colour, channels), (_, widen))| {
                let colour = match widen {
                    Widen::Unorm16 => colour.map(quantize_unorm16),
                    _ => colour,
                };
                (target, colour, channels)
            });

        // A depth surface whose stencil stays as it was is not blank.
        let depth_format =
            depth.and_then(|(target, _)| depth_texture_format(&target, self.features()));
        let blank_depth = depth.is_some_and(|(_, clear)| {
            clear.depth.is_some()
                && (clear.stencil.is_some()
                    || !depth_format.is_some_and(|f| f.has_stencil_aspect()))
        });
        let mut views = Vec::new();
        let mut textures = Vec::new();
        for (target, blank) in [
            color.map(|(t, _, _)| (t, whole)),
            depth.map(|(t, _)| (t, whole && blank_depth)),
        ]
        .into_iter()
        .flatten()
        {
            // Depth cleared whole over a stencil kept: a surface not on the device takes only
            // its stencil from guest memory.
            let stencil_only = !blank
                && whole
                && target.depth.is_some()
                && depth.is_some_and(|(_, clear)| clear.depth.is_some())
                && !self.space.held.contains_key(&target.addr)
                && !self.space.retired.iter().any(|r| r.held.target == target);
            // A surface about to be written whole need not be uploaded.
            if blank || stencil_only {
                self.hold_blank(&target).map_err(|e| format!("{e:?}"))?;
                // The companion is about to be overwritten, so drop it.
                self.discard_companion(target.addr);
                if stencil_only {
                    let held = self
                        .space
                        .held
                        .get(&target.addr)
                        .ok_or("the surface was not held")?;
                    let texture = held.texture.clone();
                    self.write_stencil(&texture, &target, ctx)
                        .map_err(|e| format!("{e:?}"))?;
                }
            } else {
                self.hold(&target, ctx).map_err(|e| format!("{e:?}"))?;
                // A partial clear keeps what the companion holds outside the rectangle.
                self.resolve_companion(target.addr)?;
            }
            let held = self
                .space
                .held
                .get_mut(&target.addr)
                .ok_or("the surface was not held")?;
            held.dirty = true;
            held.writes += 1;
            held.overwritten.clear();
            let texture = held.texture.clone();
            views.push(self.view(&texture, None));
            textures.push(texture);
        }
        let colour_clear = color
            .filter(|_| whole)
            .map(|(target, colour, _)| whole_colour(&target, colour));
        // Left for the next pass to make as it begins, unless the open pass draws into it.
        if whole && !self.pass_attaches(&textures) {
            let clears = colour_clear
                .map(PendingClear::Colour)
                .into_iter()
                .chain(depth.map(|(_, clear)| PendingClear::Depth {
                    depth: clear.depth,
                    stencil: clear.stencil,
                }));
            for (texture, mut clear) in textures.into_iter().zip(clears) {
                if let Some(at) = self.pending_clears.iter().position(|(t, _)| *t == texture) {
                    // A part this clear leaves alone keeps the clear waiting for it.
                    if let (
                        PendingClear::Depth { depth, stencil },
                        (
                            _,
                            PendingClear::Depth {
                                depth: was_depth,
                                stencil: was_stencil,
                            },
                        ),
                    ) = (&mut clear, &self.pending_clears[at])
                    {
                        *depth = depth.or(*was_depth);
                        *stencil = stencil.or(*was_stencil);
                    }
                    self.pending_clears.remove(at);
                }
                self.pending_clears.push((texture, clear));
            }
            return Ok(());
        }
        let mut view = views.into_iter();
        let colour_view = color.map(|_| view.next().expect("a colour view"));
        let depth_view = depth.map(|_| view.next().expect("a depth view"));

        let key = ClearKey {
            color: held_as.map(|(format, _)| format),
            depth: depth_format,
            depth_parts: depth.map_or((false, false), |(_, clear)| {
                (clear.depth.is_some(), clear.stencil.is_some())
            }),
            write_mask: color.map_or([true; 4], |(_, _, channels)| channels),
        };
        // Only a partial clear needs its value in a uniform.
        let (pipeline, group) = if whole {
            (None, None)
        } else {
            let [r, g, b, a] = color.map_or([0.0; 4], |(_, colour, _)| colour);
            let depth_value = depth.and_then(|(_, clear)| clear.depth).unwrap_or(0.0);
            // A uniform binding is a multiple of sixteen bytes.
            let mut value = [0u8; 32];
            for (part, out) in [r, g, b, a, depth_value].iter().zip(value.chunks_mut(4)) {
                out.copy_from_slice(&part.to_le_bytes());
            }
            let pipeline = self.clear_pipeline(key)?;
            let group = self.clear_group(key, &pipeline, value);
            (Some(pipeline), Some(group))
        };

        let mut encoder = self.take_batch();
        {
            let attachments: Vec<Option<wgpu::RenderPassColorAttachment>> = colour_view
                .as_ref()
                .map(|view| {
                    Some(wgpu::RenderPassColorAttachment {
                        view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: colour_clear.map_or(wgpu::LoadOp::Load, wgpu::LoadOp::Clear),
                            store: wgpu::StoreOp::Store,
                        },
                    })
                })
                .into_iter()
                .collect();
            let timed = self.time_pass(|| "clear".into());
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("clear"),
                color_attachments: &attachments,
                depth_stencil_attachment: depth_view.as_ref().zip(depth_format).map(
                    |(view, format)| {
                        let clear = depth
                            .filter(|_| whole)
                            .map(|(_, clear)| PendingClear::Depth {
                                depth: clear.depth,
                                stencil: clear.stencil,
                            });
                        crate::depth_attachment(view, format, clear)
                    },
                ),
                timestamp_writes: self.render_timestamps(timed),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            if let (Some(pipeline), Some(group)) = (&pipeline, &group) {
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, group, &[]);
                if let Some(stencil) = depth.and_then(|(_, clear)| clear.stencil) {
                    pass.set_stencil_reference(stencil);
                }
                pass.set_scissor_rect(rect.x0, rect.y0, rect.x1 - rect.x0, rect.y1 - rect.y0);
                pass.draw(0..3, 0..1);
            }
        }
        self.restore_batch(encoder);
        Ok(())
    }

    /// Clear colour target `target`, on the device.
    pub(super) fn clear_color_here(
        &mut self,
        engine: &Engine3D,
        ctx: &ExecCtx,
        target: u32,
        layer: u32,
        channels: [bool; 4],
    ) -> std::result::Result<(), String> {
        let slot = engine.render_target_slot(target);
        let Some(mut surface) = Target::color(engine, slot).map_err(|e| format!("{e:?}"))? else {
            // Nothing bound is nothing to clear, which is what the rasterizer answers too.
            return Ok(());
        };
        if layer != 0 {
            // Surfaces are held by address, so a layer is the surface at its own address.
            let stride = engine
                .render_target(slot)
                .map_err(|e| format!("{e:?}"))?
                .map_or(0, |rt| u64::from(rt.layer_stride) * 4);
            surface.addr += u64::from(layer) * stride;
        }
        let rect = self.clear_texels(engine, &surface)?;
        self.clear_on_device(
            Some((surface, engine.clear_color_value(), channels)),
            None,
            rect,
            ctx,
        )
    }

    /// Whether nothing held or being read back overlaps the colour target a layer-0 clear
    /// names. Then guest memory is current and stays so, and the rasterizer can clear it
    /// without a flush and without taking the frames.
    pub(super) fn clear_touches_nothing_held(
        &self,
        engine: &Engine3D,
        target: u32,
        layer: u32,
    ) -> bool {
        let Ok(Some(surface)) = Target::color(engine, engine.render_target_slot(target)) else {
            return false;
        };
        if layer != 0 {
            return false;
        }
        !self.space.surface_in(&crate::held::surface_span(&surface))
    }

    /// Clear the depth surface's depth, its stencil or both, on the device.
    pub(super) fn clear_depth_here(
        &mut self,
        engine: &Engine3D,
        ctx: &mut ExecCtx,
        depth: bool,
        stencil: bool,
    ) -> std::result::Result<(), String> {
        let Some(surface) = Target::depth_surface(engine).map_err(|e| format!("{e:?}"))? else {
            return Ok(());
        };
        let mut rect = self.clear_texels(engine, &surface)?;
        // The cropped surface the draws use, when the clear stays inside it, so the two share a hold.
        let color =
            Target::color(engine, engine.render_target_slot(0)).map_err(|e| format!("{e:?}"))?;
        let cropped = crate::crop_depth(surface, color);
        // Past it the clear goes to guest memory. Holding the whole surface here would have the
        // next draw's crop upload depth this clear has not reached guest memory with yet.
        if rect.x1 > cropped.width || rect.y1 > cropped.height {
            self.writing_guest_memory(ctx, |software, ctx| {
                software.clear_depth_stencil(engine, ctx, depth, stencil)
            })
            .map_err(|e| format!("{e:?}"))?;
            rect.x1 = rect.x1.min(cropped.width);
            rect.y1 = rect.y1.min(cropped.height);
        }
        let cropped = self.corner_to_clear(cropped, rect);
        let clear = DepthClear {
            depth: depth.then(|| engine.clear_depth_value()),
            stencil: stencil.then(|| engine.clear_stencil_value() & 0xFF),
        };
        self.clear_on_device(None, Some((cropped, clear)), rect, ctx)
    }

    /// The corner of `surface` a small clear at its origin covers, when neither it nor a crop of
    /// it is held: holding all of it would first upload it from guest memory, 3.7 MB for a
    /// reduction pass's 8x8 or 1x1 clear of a 1280x720 depth surface. A clear of most of a
    /// surface, as of a shadow map, holds it whole so later draws find it.
    fn corner_to_clear(&self, surface: Target, rect: state::ScissorRect) -> Target {
        let corner = rect.x0 == 0
            && rect.y0 == 0
            && rect.x1 > 0
            && rect.y1 > 0
            && u64::from(rect.x1) * u64::from(rect.y1) * 4
                <= u64::from(surface.width) * u64::from(surface.height);
        let kept = self.space.held.get(&surface.addr).is_some_and(|held| {
            held.target == surface || crate::held::crop_of_each_other(&held.target, &surface)
        }) || self
            .space
            .retired
            .iter()
            .any(|retired| retired.held.target == surface);
        if !corner || kept {
            return surface;
        }
        crate::crop_depth(
            surface,
            Some(Target {
                width: rect.x1,
                height: rect.y1,
                ..surface
            }),
        )
    }

    /// The clear rectangle in texels: pixels scaled by the sample tile.
    fn clear_texels(
        &self,
        engine: &Engine3D,
        surface: &Target,
    ) -> std::result::Result<state::ScissorRect, String> {
        let grid = engine.sample_grid().map_err(|e| format!("{e:?}"))?;
        let (width, height) = grid.pixels(surface.width, surface.height);
        let rect = engine.clear_rectangle(width, height);
        Ok(state::ScissorRect {
            x0: rect.x0 * grid.samples_x,
            y0: rect.y0 * grid.samples_y,
            x1: rect.x1 * grid.samples_x,
            y1: rect.y1 * grid.samples_y,
        })
    }

    /// Hold a surface without reading it, for a clear that writes every texel.
    pub(super) fn hold_blank(&mut self, target: &Target) -> Result<()> {
        if self.switch_crop(target, false)? {
            return Ok(());
        }
        match self.space.held.get(&target.addr) {
            // Already held: clear it in place.
            Some(held) if held.target == *target => return Ok(()),
            Some(_) => {
                if let Some(held) = self.space.held.remove(&target.addr) {
                    self.retire(held);
                }
            }
            None => {}
        }
        self.note_aliases(target);
        // Its texels are about to be cleared, but its texture serves.
        if self.resurrect(target, false)? {
            return Ok(());
        }
        let texture = self.blank_target(target)?;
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

    /// A device texture for a surface, with nothing in it.
    pub(super) fn blank_target(&self, target: &Target) -> Result<wgpu::Texture> {
        let (format, usage) = match depth_texture_format(target, self.features()) {
            Some(format) => (
                format,
                wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::COPY_SRC
                    | wgpu::TextureUsages::COPY_DST
                    | wgpu::TextureUsages::TEXTURE_BINDING,
            ),
            None => (
                held_attachment_format(self.features(), target.format)?.0,
                wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::COPY_SRC
                    | wgpu::TextureUsages::COPY_DST
                    | wgpu::TextureUsages::TEXTURE_BINDING,
            ),
        };
        Ok(self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("cleared target"),
            size: wgpu::Extent3d {
                width: target.width,
                height: target.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage,
            view_formats: &[],
        }))
    }

    /// The bind group handing `pipeline` the clear value `value`, built once for each value:
    /// a title clears to the same few values every frame, and making and destroying a buffer
    /// for each clear stalled the browser's GPU process.
    fn clear_group(
        &mut self,
        key: ClearKey,
        pipeline: &wgpu::RenderPipeline,
        value: [u8; 32],
    ) -> wgpu::BindGroup {
        if let Some((_, group)) = self.clear_groups.get(&(key, value)) {
            return group.clone();
        }
        if self.clear_groups.len() >= MAX_CLEAR_GROUPS {
            // Recorded clears may still bind them, so they go when the scratch does.
            for (_, (buffer, _)) in self.clear_groups.drain() {
                self.scratch.push(Scratch::Buffer(buffer));
            }
        }
        let buffer = self.kept_buffer("clear", &value, wgpu::BufferUsages::UNIFORM);
        let layout = self.first_group_layout(pipeline);
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("clear"),
            layout: &layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: buffer.as_entire_binding(),
            }],
        });
        self.clear_groups
            .insert((key, value), (buffer, group.clone()));
        group
    }

    /// The rectangle clear pipeline for these formats, built once. See [`CLEAR_RECT_WGSL`].
    pub(super) fn clear_pipeline(
        &mut self,
        key: ClearKey,
    ) -> std::result::Result<wgpu::RenderPipeline, String> {
        if let Some(pipeline) = self.clear_pipelines.get(&key) {
            return Ok(pipeline.clone());
        }
        let (_, module) = self.module("clear", CLEAR_RECT_WGSL);
        let targets: Vec<Option<wgpu::ColorTargetState>> = key
            .color
            .map(|format| {
                Some(wgpu::ColorTargetState {
                    format,
                    blend: None,
                    write_mask: write_mask(key.write_mask),
                })
            })
            .into_iter()
            .collect();
        let pipeline = self
            .device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("clear"),
                layout: None,
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: key.depth.map(|format| {
                    let (depth, stencil) = key.depth_parts;
                    let replace = wgpu::StencilFaceState {
                        compare: wgpu::CompareFunction::Always,
                        fail_op: wgpu::StencilOperation::Replace,
                        depth_fail_op: wgpu::StencilOperation::Replace,
                        pass_op: wgpu::StencilOperation::Replace,
                    };
                    wgpu::DepthStencilState {
                        format,
                        depth_write_enabled: Some(depth),
                        depth_compare: Some(wgpu::CompareFunction::Always),
                        stencil: match stencil {
                            true => wgpu::StencilState {
                                front: replace,
                                back: replace,
                                read_mask: 0xFF,
                                write_mask: 0xFF,
                            },
                            false => wgpu::StencilState::default(),
                        },
                        bias: wgpu::DepthBiasState::default(),
                    }
                }),
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some(if key.color.is_some() {
                        "fs_color"
                    } else {
                        "fs_depth"
                    }),
                    compilation_options: Default::default(),
                    targets: &targets,
                }),
                multiview_mask: None,
                cache: None,
            });
        self.clear_pipelines.insert(key, pipeline.clone());
        Ok(pipeline)
    }
}

/// The clear colour a whole clear of `target` writes: an integer target's is its raw words,
/// saturated.
fn whole_colour(target: &Target, [r, g, b, a]: [f32; 4]) -> wgpu::Color {
    if target.format.is_uint() {
        let max = target.format.uint_max().unwrap_or(u32::MAX);
        let word = |c: f32| f64::from(c.to_bits().min(max));
        return wgpu::Color {
            r: word(r),
            g: word(g),
            b: word(b),
            a: word(a),
        };
    }
    wgpu::Color {
        r: f64::from(r),
        g: f64::from(g),
        b: f64::from(b),
        a: f64::from(a),
    }
}
