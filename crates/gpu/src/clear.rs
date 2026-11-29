//! Clears on the device.

use crate::builtin::CLEAR_RECT_WGSL;
use crate::convert::{
    depth_texture_format, held_attachment_format, quantize_unorm16, write_mask, Widen,
};
use crate::readback::Held;
use crate::{ClearKey, Gpu, PendingClear};
use switch_core::gpu::engine::threed::Engine3D;
use switch_core::gpu::exec::ExecCtx;
use switch_core::gpu::pipeline::{self as state};
use switch_core::gpu::renderer::Renderer;
use switch_core::gpu::upload::Target;
use switch_core::Result;

impl Gpu {
    /// Clear part or all of the surfaces a `ClearBuffers` names; whole clears skip the upload.
    fn clear_on_device(
        &mut self,
        color: Option<(Target, [f32; 4], [bool; 4])>,
        depth: Option<(Target, f32)>,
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

        let mut views = Vec::new();
        let mut textures = Vec::new();
        for (target, blank) in [color.map(|(t, _, _)| t), depth.map(|(t, _)| t)]
            .into_iter()
            .flatten()
            .map(|t| (t, whole))
        {
            // A surface about to be written whole need not be uploaded.
            if blank {
                self.hold_blank(&target).map_err(|e| format!("{e:?}"))?;
                // The companion is about to be overwritten, so drop it.
                self.discard_companion(target.addr);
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
            textures.push(held.texture.clone());
            views.push(
                held.texture
                    .create_view(&wgpu::TextureViewDescriptor::default()),
            );
        }
        let colour_clear = color
            .filter(|_| whole)
            .map(|(target, colour, _)| whole_colour(&target, colour));
        // Left for the next pass to make as it begins, unless the open pass draws into it.
        if whole && !self.pass_attaches(&textures) {
            let clears = colour_clear
                .map(PendingClear::Colour)
                .into_iter()
                .chain(depth.map(|(_, value)| PendingClear::Depth(value)));
            for (texture, clear) in textures.into_iter().zip(clears) {
                self.pending_clears
                    .retain(|(pending, _)| *pending != texture);
                self.pending_clears.push((texture, clear));
            }
            return Ok(());
        }
        let mut view = views.into_iter();
        let colour_view = color.map(|_| view.next().expect("a colour view"));
        let depth_view = depth.map(|_| view.next().expect("a depth view"));

        let key = ClearKey {
            color: held_as.map(|(format, _)| format),
            depth: depth
                .and_then(|(target, _)| target.depth_kind())
                .map(depth_texture_format),
            write_mask: color.map_or([true; 4], |(_, _, channels)| channels),
        };
        // Only a partial clear needs its value in a uniform.
        let uniform = (!whole).then(|| {
            let [r, g, b, a] = color.map_or([0.0; 4], |(_, colour, _)| colour);
            let mut bytes = Vec::new();
            for value in [r, g, b, a, depth.map_or(0.0, |(_, d)| d)] {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
            // A uniform binding is a multiple of sixteen bytes.
            bytes.resize(32, 0);
            self.buffer("clear", &bytes, wgpu::BufferUsages::UNIFORM)
        });
        let pipeline = match &uniform {
            Some(_) => Some(self.clear_pipeline(key)?),
            None => None,
        };
        let group = pipeline
            .as_ref()
            .zip(uniform.as_ref())
            .map(|(pipeline, buffer)| {
                let layout = pipeline.get_bind_group_layout(0);
                self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("clear"),
                    layout: &layout,
                    entries: &[wgpu::BindGroupEntry {
                        binding: 0,
                        resource: buffer.as_entire_binding(),
                    }],
                })
            });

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
                depth_stencil_attachment: depth_view.as_ref().map(|view| {
                    wgpu::RenderPassDepthStencilAttachment {
                        view,
                        depth_ops: Some(wgpu::Operations {
                            load: match (whole, depth) {
                                (true, Some((_, value))) => wgpu::LoadOp::Clear(value),
                                _ => wgpu::LoadOp::Load,
                            },
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }
                }),
                timestamp_writes: self.render_timestamps(timed),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            if let (Some(pipeline), Some(group)) = (&pipeline, &group) {
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, group, &[]);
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
        // Block-linear rows pad out to whole blocks, past `len`.
        let span = |t: &Target| {
            let len = u64::from(t.layout.layer_stride(t.row_bytes, t.rows)).max(t.len());
            t.addr..t.addr + len
        };
        let cleared = span(&surface);
        let overlaps = |t: &Target| {
            let other = span(t);
            other.start < cleared.end && cleared.start < other.end
        };
        !self.space.held.values().any(|held| {
            overlaps(&held.target)
                || held
                    .other
                    .as_ref()
                    .is_some_and(|other| overlaps(&other.target))
        }) && !self
            .space
            .retired
            .iter()
            .any(|retired| overlaps(&retired.held.target))
            && !self
                .space
                .pending
                .iter()
                .any(|pending| pending.target().is_some_and(overlaps))
    }

    /// Clear the depth surface, on the device.
    pub(super) fn clear_depth_here(
        &mut self,
        engine: &Engine3D,
        ctx: &mut ExecCtx,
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
                software.clear_depth_stencil(engine, ctx, true, false)
            })
            .map_err(|e| format!("{e:?}"))?;
            rect.x1 = rect.x1.min(cropped.width);
            rect.y1 = rect.y1.min(cropped.height);
        }
        let surface = cropped;
        self.clear_on_device(None, Some((surface, engine.clear_depth_value())), rect, ctx)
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
        if self.resurrect(target) {
            return Ok(());
        }
        let texture = self.blank_target(target)?;
        self.space.held.insert(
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
        let (format, usage) = match target.depth_kind() {
            Some(kind) => (
                depth_texture_format(kind),
                wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::COPY_SRC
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
                depth_stencil: key.depth.map(|format| wgpu::DepthStencilState {
                    format,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Always),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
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
