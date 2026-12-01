//! The draw pass: pipeline, encoding, and attachments.

use crate::convert::{
    blend, compare, depth_texture_format, held_attachment_format, index_format, stencil_state,
    topology, vertex_format, write_mask, Widen,
};
use crate::readback::Scratch;
use crate::{
    can_blend, dump_wgsl, fit_vertex_buffers, Bound, Feed, Gpu, PendingClear, PipelineKey,
    Prepared, Render, Shape, ABSENT_ATTRIBUTE, ATTRIBUTE_DEFAULTS, DEFAULT_ATTRIBUTE,
};
use switch_core::gpu::engine::threed::{Engine3D, ShaderStage};
use switch_core::gpu::exec::ExecCtx;
use switch_core::gpu::pipeline::{self as state};
use switch_core::gpu::upload::read_vertex_array;
use switch_shader::wgsl::{self, Stage};

impl Gpu {
    /// Build (or reuse) the pipeline and run the pass.
    pub(super) fn render(
        &mut self,
        p: &Prepared,
        ctx: &mut ExecCtx,
    ) -> std::result::Result<(), String> {
        self.continuable = None;
        // No vertices, so nothing is uploaded and nothing is drawn.
        if p.count == 0 {
            return Ok(());
        }
        // A wide point is an instance, and an indirect draw's count is not known here.
        if p.state.wide_points.is_some()
            && (self.indirect.is_some() || p.uploads.indirect_index.is_some())
        {
            return Err("an indirect draw of points wider than a pixel".into());
        }
        let target = match p.color {
            Some(color) => Some(
                held_attachment_format(self.features(), color.format)
                    .map_err(|e| format!("{e:?}"))?,
            ),
            None => None,
        };
        let target_format = target.map(|(format, _)| format);
        // A blend the device cannot do must fall back here; a rejected pipeline silently draws nothing.
        let features = self.features();
        let constant = p.state.blend_constant;
        let blendable = |(format, widen): (wgpu::TextureFormat, Widen),
                         blend: Option<state::Blend>|
         -> std::result::Result<(), String> {
            let Some(blend) = blend else {
                return Ok(());
            };
            // A blend that cannot leave [0, 1] needs no clamp, which a float stand-in lacks.
            if widen == Widen::Unorm16 && !blend.stays_in_unit_range(constant) {
                return Err(format!(
                    "blending into a 16-bit unorm target held as {format:?}, which would not \
                     clamp as the surface does"
                ));
            }
            if !can_blend(format, features) {
                return Err(format!(
                    "blending into a {format:?} target, which this device cannot blend"
                ));
            }
            Ok(())
        };
        if let Some(held) = target {
            blendable(held, p.state.target.and_then(|t| t.blend))?;
        }
        let mut extra_targets = Vec::with_capacity(p.extra_colors.len());
        for (surface, state) in p.extra_colors.iter().zip(&p.state.extra_targets) {
            let (Some(surface), Some(state)) = (surface, state) else {
                extra_targets.push(None);
                continue;
            };
            let held =
                held_attachment_format(features, surface.format).map_err(|e| format!("{e:?}"))?;
            blendable(held, state.blend)?;
            extra_targets.push(Some((held.0, state.blend, state.write_mask)));
        }
        // A pipeline past the per-sample byte limit is rejected, which draws nothing.
        let formats = target_format
            .into_iter()
            .chain(extra_targets.iter().flatten().map(|&(format, _, _)| format));
        let mut bytes = 0u32;
        for format in formats {
            let cost = format.target_pixel_byte_cost().unwrap_or(0);
            let align = format.target_component_alignment().unwrap_or(1).max(1);
            bytes = bytes.next_multiple_of(align) + cost;
        }
        let limit = self.device_limits.max_color_attachment_bytes_per_sample;
        if bytes > limit {
            return Err(format!(
                "colour outputs of {bytes} bytes a sample, past the device's {limit}"
            ));
        }
        let depth_format = p.depth.and_then(|d| depth_texture_format(&d, features));
        let stencil = p.state.depth.and_then(|d| d.stencil);
        if stencil.is_some() && !depth_format.is_some_and(|f| f.has_stencil_aspect()) {
            return Err("a stencil test, on a device without depth32float-stencil8".into());
        }
        // Sample mask and alpha-to-coverage are the device's only on the companion route.
        let multisample = match p.render {
            Render::Companion(Shape::Multisampled(count)) => wgpu::MultisampleState {
                count,
                mask: u64::from(p.state.sample_mask),
                alpha_to_coverage_enabled: p.state.alpha_to_coverage,
            },
            _ => wgpu::MultisampleState::default(),
        };
        if let Some(e) = self.device_error() {
            return Err(format!("the device rejected an earlier draw: {e}"));
        }
        let ((vs_key, vs_module), (fs_key, fs_module)) = timed!(self, modules, {
            if switch_core::dump::wants(switch_core::dump::Artefact::DeviceWgsl) {
                let vs_source = wgsl::module(&p.vs, Stage::Vertex, &p.vs_layout);
                let fs_source = wgsl::module(&p.fs, Stage::Fragment, &p.fs_layout);
                if let (Ok(vs), Ok(fs)) = (vs_source, fs_source) {
                    dump_wgsl(&vs, &fs);
                }
            }
            let [vs_serial, fs_serial] = p.serials;
            let vs = self.built_module("vertex", (&p.vs, vs_serial), Stage::Vertex, &p.vs_layout);
            let fs = self.built_module(
                "fragment",
                (&p.fs, fs_serial),
                Stage::Fragment,
                &p.fs_layout,
            );
            vs.and_then(|vs| fs.map(|fs| (vs, fs)))
        })?;

        let (feeds, feed_arrays) = vertex_feeds(p)?;
        let (bound, in_place) = self.bind_vertex_buffers(feeds, ctx)?;
        let next_arrays: Option<Vec<(usize, state::VertexBuffer)>> = in_place
            .then(|| {
                bound
                    .iter()
                    .zip(&feed_arrays)
                    .enumerate()
                    .filter(|(_, (b, _))| b.step == wgpu::VertexStepMode::Instance)
                    .map(|(slot, (b, array))| match (array, &b.element) {
                        (Some(array), Some(_)) => Some((slot, (*array).clone())),
                        _ => None,
                    })
                    .collect()
            })
            .flatten();
        let (vs_group_layout, vs_group, vs_offsets, vs_constants) =
            timed!(self, bind, self.bind_group(p, ShaderStage::VertexB, 0, ctx))?;
        let (fs_group_layout, fs_group, fs_offsets, fs_constants) = timed!(
            self,
            bind,
            self.bind_group(p, ShaderStage::Fragment, 1, ctx)
        )?;
        let groups = Groups {
            vs: vs_group,
            fs: fs_group,
            offsets: [vs_offsets, fs_offsets],
            patched: vs_constants.into_iter().chain(fs_constants).collect(),
        };
        // An assembled topology is always `u32` indices.
        let draw_index_format = match &p.assembled {
            Some(_) => Some(wgpu::IndexFormat::Uint32),
            // Wide points read their vertices by instance, gathered by index in `vertex_feeds`.
            None if p.state.wide_points.is_some() => None,
            None => p.uploads.index.as_ref().map(|i| index_format(i.format)),
        };
        // WebGPU requires the strip index format on strip pipelines and forbids it otherwise.
        let strip_index_format = match p.state.topology {
            state::Topology::LineStrip | state::Topology::TriangleStrip => draw_index_format,
            _ => None,
        };
        let recipe = Recipe {
            key: PipelineKey {
                vs: vs_key,
                fs: fs_key,
                target: target_format,
                extra_targets: extra_targets.clone(),
                depth: depth_format.zip(p.state.depth).map(|(format, d)| {
                    let stencil = d.stencil.map(|s| state::Stencil { reference: 0, ..s });
                    (format, d.write_enabled, d.compare, stencil)
                }),
                samples: multisample.count,
                sample_mask: multisample.mask,
                alpha_to_coverage: multisample.alpha_to_coverage_enabled,
                sample_pass: None,
                blend: p.state.target.and_then(|t| t.blend),
                write_mask: p.state.target.map_or([true; 4], |t| t.write_mask),
                topology: p.state.topology,
                strip_index_format,
                front_face: p.state.front_face,
                cull: p.state.cull,
                buffers: Vec::new(),
            },
            modules: [vs_module, fs_module],
            group_layouts: [vs_group_layout, fs_group_layout],
            primitive: wgpu::PrimitiveState {
                topology: topology(p.state.topology),
                strip_index_format,
                front_face: match p.state.front_face {
                    state::FrontFace::Ccw => wgpu::FrontFace::Ccw,
                    state::FrontFace::Cw => wgpu::FrontFace::Cw,
                },
                cull_mode: match p.state.cull {
                    state::Cull::None => None,
                    state::Cull::Front => Some(wgpu::Face::Front),
                    state::Cull::Back => Some(wgpu::Face::Back),
                },
                unclipped_depth: false,
                polygon_mode: wgpu::PolygonMode::Fill,
                conservative: false,
            },
            multisample,
            // Empty for a depth-only pass; output 0 keeps its location when only later ones attach.
            colour_targets: std::iter::once(target_format.map(|format| {
                wgpu::ColorTargetState {
                    format,
                    blend: p.state.target.and_then(|t| t.blend).map(blend),
                    write_mask: p
                        .state
                        .target
                        .map_or(wgpu::ColorWrites::ALL, |t| write_mask(t.write_mask)),
                }
            }))
            .chain(extra_targets.iter().map(|target| {
                target.map(|(format, state_blend, mask)| wgpu::ColorTargetState {
                    format,
                    blend: state_blend.map(blend),
                    write_mask: write_mask(mask),
                })
            }))
            .take(colour_locations(target_format.is_some(), &extra_targets))
            .collect(),
            buffers: Vec::new(),
        }
        .with_buffers(
            bound
                .iter()
                .map(|b| (b.stride, b.step, b.attributes.clone()))
                .collect(),
        );
        // A draw whose samples sit off their texel centres is drawn once per sample.
        let passes: Vec<Option<u32>> =
            if p.render == Render::Expanded && !p.state.grid.samples_at_texel_centres() {
                (0..p.state.samples).map(Some).collect()
            } else {
                vec![None]
            };
        let pipelines: Vec<wgpu::RenderPipeline> = passes
            .into_iter()
            .map(|sample_pass| self.pipeline(&recipe, sample_pass))
            .collect();
        if self.encode(p, recipe, &pipelines, &groups, &bound, ctx)? {
            self.continuable = next_arrays;
        }
        Ok(())
    }

    /// The pipeline `recipe` describes, drawing only `sample_pass` when given; built once.
    pub(super) fn pipeline(
        &mut self,
        recipe: &Recipe,
        sample_pass: Option<u32>,
    ) -> wgpu::RenderPipeline {
        // A recipe's own key is the single-pass one, which most draws look up without a copy.
        let key = match sample_pass {
            None => std::borrow::Cow::Borrowed(&recipe.key),
            Some(_) => std::borrow::Cow::Owned(PipelineKey {
                sample_pass,
                ..recipe.key.clone()
            }),
        };
        if let Some(pipeline) = self.pipelines.get(&*key) {
            return pipeline.clone();
        }
        let layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("draw"),
                bind_group_layouts: &[
                    Some(&recipe.group_layouts[0]),
                    Some(&recipe.group_layouts[1]),
                ],
                immediate_size: 0,
            });
        let buffers: Vec<Option<wgpu::VertexBufferLayout>> = recipe
            .buffers
            .iter()
            .map(|(stride, step, attributes)| {
                Some(wgpu::VertexBufferLayout {
                    array_stride: *stride,
                    step_mode: *step,
                    attributes,
                })
            })
            .collect();
        let constants: Vec<(&str, f64)> = sample_pass
            .map(|k| ("pass_sample", f64::from(k)))
            .into_iter()
            .collect();
        let descriptor = wgpu::RenderPipelineDescriptor {
            label: Some("draw"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &recipe.modules[0],
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &buffers,
            },
            primitive: recipe.primitive,
            depth_stencil: key.depth.map(|(format, write_enabled, test, stencil)| {
                wgpu::DepthStencilState {
                    format,
                    depth_write_enabled: Some(write_enabled),
                    depth_compare: Some(compare(test)),
                    stencil: stencil_state(stencil),
                    bias: wgpu::DepthBiasState::default(),
                }
            }),
            multisample: recipe.multisample,
            fragment: Some(wgpu::FragmentState {
                module: &recipe.modules[1],
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &constants,
                    ..Default::default()
                },
                targets: &recipe.colour_targets,
            }),
            multiview_mask: None,
            cache: None,
        };
        let pipeline = timed!(
            self,
            pipeline,
            self.device.create_render_pipeline(&descriptor)
        );
        self.pipelines.insert(key.into_owned(), pipeline.clone());
        pipeline
    }

    /// Record and submit one draw against a built pipeline.
    /// Widen the held-back draw by the guest's next instance of it, when only `gl_InstanceID` and
    /// the instanced arrays' elements can differ: see [`NextInstance`]. `false` leaves the draw
    /// to be prepared.
    pub(super) fn draw_next_instance(&mut self, engine: &Engine3D, ctx: &ExecCtx) -> bool {
        let Some(next) = self.next_instance.take() else {
            return false;
        };
        let unchanged = next.as_id == ctx.as_id
            && next.instance == engine.instance_id()
            && next.serial == engine.state_serial()
            && next.draw == engine.last_draw
            && next.work == crate::other_work(ctx.stats)
            && next.drawn == self.drawn
            && self.space.retired_spans.is_empty()
            && !ctx.mem.has_dirty_gpu();
        if !unchanged {
            return false;
        }
        let Some(pending) = self.pass.as_ref().and_then(|open| open.pending.as_ref()) else {
            return false;
        };
        if pending.instances.end != next.instance || pending.instanced.len() != next.arrays.len() {
            return false;
        }
        let mut elements = Vec::with_capacity(next.arrays.len());
        for ((slot, buffer), (held_slot, len, _)) in next.arrays.iter().zip(&pending.instanced) {
            let element = match read_vertex_array(engine, buffer, None, ctx) {
                Ok(Some(upload)) if upload.bytes.len() == *len => upload.bytes,
                _ => return false,
            };
            if slot != held_slot {
                return false;
            }
            elements.push(element);
        }
        let pending = self
            .pass
            .as_mut()
            .and_then(|open| open.pending.as_mut())
            .expect("checked above");
        pending.instances.end += 1;
        for ((_, _, held), element) in pending.instanced.iter_mut().zip(elements) {
            held.extend_from_slice(&element);
        }
        self.drawn += 1;
        self.count_route(next.route);
        self.later_instances += 1;
        self.instances_merged += 1;
        self.instances_continued += 1;
        self.batched_draws += 1;
        self.next_instance = Some(crate::NextInstance {
            instance: next.instance.wrapping_add(1),
            drawn: self.drawn,
            ..next
        });
        if self.batched_draws >= crate::MAX_BATCHED_DRAWS {
            self.submit_batch();
        }
        true
    }

    /// Record the draw, and say whether it was held back for the next instance to widen.
    fn encode(
        &mut self,
        p: &Prepared,
        recipe: Recipe,
        pipelines: &[wgpu::RenderPipeline],
        groups: &Groups,
        bound: &[Bound],
        ctx: &mut ExecCtx,
    ) -> std::result::Result<bool, String> {
        let shaders = (recipe.key.vs, recipe.key.fs);
        // Held across the frame.
        let colour_target = match p.color {
            Some(color) => {
                self.hold(&color, ctx).map_err(|e| format!("{e:?}"))?;
                Some(self.attachment(p, color.addr, true)?)
            }
            None => None,
        };
        // See [`Prepared::color_scratch`].
        let scratch = match (p.color, p.color_scratch) {
            (Some(color), Some((width, height))) => {
                let held = self
                    .space
                    .held
                    .get(&color.addr)
                    .ok_or("the surface was not held")?
                    .texture
                    .clone();
                let size = wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                };
                let texture = self.colour_scratch(held.format(), size);
                Some((held, texture, size))
            }
            _ => None,
        };
        let colour_target = match &scratch {
            Some((_, texture, _)) => Some(texture.clone()),
            None => colour_target,
        };
        let mut extra_colours = Vec::with_capacity(p.extra_colors.len());
        for surface in &p.extra_colors {
            extra_colours.push(match surface {
                Some(surface) => {
                    self.hold(surface, ctx).map_err(|e| format!("{e:?}"))?;
                    Some(self.attachment(p, surface.addr, true)?)
                }
                None => None,
            });
        }
        let depth_target = match p.depth {
            Some(depth) => {
                self.hold(&depth, ctx).map_err(|e| format!("{e:?}"))?;
                // A depth test without writes leaves the surface clean.
                let writes = p.state.depth.is_some_and(|d| d.write_enabled);
                Some(self.attachment(p, depth.addr, writes)?)
            }
            None => None,
        };
        let index = match &p.assembled {
            // An assembled topology is always drawn indexed.
            Some((bytes, base)) => Some((
                self.shared_buffer("assembled", bytes, wgpu::BufferUsages::INDEX),
                wgpu::IndexFormat::Uint32,
                *base,
                0,
            )),
            None if p.state.wide_points.is_some() => None,
            None => match (p.uploads.index.as_ref(), p.uploads.indirect_index) {
                // An indirect draw's indices, left in guest memory: kept in their pool's window.
                (Some(index), Some((addr, _))) => {
                    let format = index_format(index.format);
                    let (pool, offset) = self.kept_window(addr, wgpu::BufferUsages::INDEX, ctx)?;
                    if !offset.is_multiple_of(format.byte_size() as u64) {
                        return Err("an indirect draw's indices are not aligned".into());
                    }
                    Some((pool, format, 0, offset))
                }
                (Some(index), None) => Some((
                    self.shared_buffer("index", &index.bytes, wgpu::BufferUsages::INDEX),
                    index_format(index.format),
                    -(index.lowest as i32),
                    0,
                )),
                (None, _) => None,
            },
        };

        // Copies cannot be recorded inside a pass, so a draw needing one opens its own.
        let patched = bound.iter().any(|b| !b.patches.is_empty()) || !groups.patched.is_empty();
        // A pass is one usage scope: a buffer written in it cannot also be bound read-only.
        let held_globals: Vec<(wgpu::Buffer, bool)> = p
            .globals
            .iter()
            .filter(|g| !g.snapshot)
            .filter_map(|g| g.held.clone().map(|buffer| (buffer, g.writes)))
            .collect();
        // A pass is one usage scope, and an image stored to is in no other use within its own.
        let stores = !p.images.is_empty();
        // Copied out before the pass, which cannot copy, with the first instance zeroed: the
        // guest's shaders add the base instance themselves, from the constant the macro left.
        let indirect = self.indirect.clone().map(|args| {
            let arguments = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("indirect arguments"),
                size: 20,
                usage: wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.scratch.push(Scratch::Buffer(arguments.clone()));
            let mut encoder = self.take_batch();
            encoder.copy_buffer_to_buffer(&args.held, args.offset, &arguments, 0, 16);
            encoder.clear_buffer(&arguments, 16, Some(4));
            self.restore_batch(encoder);
            arguments
        });
        let split = if self.draws_alone() {
            Some("timed per draw".to_string())
        } else if patched {
            Some("copies into its buffers".into())
        } else if stores {
            Some("stores to an image".into())
        } else if !self.pending_clears.is_empty() {
            // Recorded before it, as they were asked for.
            Some("a clear waits".into())
        } else if scratch.is_some()
            && self
                .pass
                .as_ref()
                .and_then(|open| open.scratch.as_ref())
                .is_none_or(|open| Some(open) != scratch.as_ref())
        {
            Some("renders to a copy of its target".into())
        } else {
            match &self.pass {
                None => Some(match self.pass_closed_at {
                    Some(at) => format!(
                        "pass ended at {}:{}",
                        at.file().rsplit('/').next().unwrap_or(""),
                        at.line()
                    ),
                    None => "no pass yet".into(),
                }),
                Some(open)
                    if open.colour != colour_target
                        || open.extra_colours != extra_colours
                        || open.depth != depth_target =>
                {
                    Some("other targets".into())
                }
                Some(open)
                    if held_globals.iter().any(|(buffer, writes)| {
                        open.globals
                            .iter()
                            .any(|(bound, was)| bound == buffer && was != writes)
                    }) =>
                {
                    Some("a global bound both ways".into())
                }
                Some(_) => None,
            }
        };
        let joins = split.is_none();
        let targets = PassTargets {
            colour: colour_target,
            extra_colours,
            depth: depth_target,
            globals: held_globals,
            scratch,
        };
        if let Some(why) = split {
            *self.pass_splits.entry(why).or_default() += 1;
        }
        if joins {
            self.passes_joined += 1;
            if let Some(open) = self.pass.as_mut() {
                for global in targets.globals {
                    if !open.globals.contains(&global) {
                        open.globals.push(global);
                    }
                }
            }
        } else {
            self.begin_pass(p, bound, groups, targets);
        }
        let timed = self.pass.as_ref().and_then(|open| open.timed);
        self.note_shaders(timed, || {
            format!("vs {:016x} fs {:016x}", shaders.0, shaders.1)
        });
        let mergeable = self.record_draw(p, recipe, pipelines, groups, bound, index, indirect);
        let held_back = mergeable && !stores;
        if stores {
            self.end_pass();
            if let Some(encoder) = self.batch.as_mut() {
                for (_, layers) in &p.images {
                    for layer in layers {
                        layer.copy_out(encoder);
                    }
                }
            }
            for image in p.images.iter().flat_map(|(layers, _)| layers) {
                let held = self
                    .space
                    .held
                    .get_mut(&image.addr)
                    .ok_or("an image that is no longer held")?;
                held.dirty = true;
                held.writes += 1;
                held.overwritten.clear();
            }
        }
        self.later_instances += u64::from(p.instance > 0);
        self.batched_draws += 1;
        if self.batched_draws >= crate::MAX_BATCHED_DRAWS {
            self.submit_batch();
        }
        Ok(held_back)
    }

    /// The device buffers the vertex feeds are bound as, and whether each is bound in place.
    fn bind_vertex_buffers(
        &mut self,
        feeds: Vec<Feed<'_>>,
        ctx: &mut ExecCtx,
    ) -> std::result::Result<(Vec<Bound>, bool), String> {
        // What compute launches wrote on the device is copied over the stale guest bytes.
        let patches: Vec<Vec<crate::Patch>> = feeds
            .iter()
            .map(|feed| self.vertex_patches(feed))
            .collect::<std::result::Result<_, String>>()?;
        // Bound in the order fed, each an array's bytes as read, so an instance's element is
        // what it reads from its arrays.
        let in_place =
            patches.iter().all(Vec::is_empty) && feeds.len() <= self.vertex_buffer_limit as usize;
        // Folding rearranges bytes on the CPU, so arrays with patches keep buffers of their own
        // and only the rest are folded into what the limit leaves.
        let (patched, plain): (Vec<_>, Vec<_>) = feeds
            .into_iter()
            .zip(patches)
            .partition(|(_, patches)| !patches.is_empty());
        let room = (self.vertex_buffer_limit as usize).saturating_sub(patched.len());
        let plain: Vec<_> = plain.into_iter().map(|(feed, _)| feed).collect();
        // An indirect draw's arrays stay in guest memory, which folding would rearrange.
        if self.indirect.is_some()
            && (!patched.is_empty() || plain.len() > self.vertex_buffer_limit as usize)
        {
            return Err("an indirect draw's vertex arrays cannot be bound as they are".into());
        }
        let folded = fit_vertex_buffers(plain, room as u32);
        if patched.len() + folded.len() > self.vertex_buffer_limit as usize {
            return Err("folds a vertex array a compute launch wrote on the device".into());
        }
        let feeds = patched
            .into_iter()
            .chain(folded.into_iter().map(|feed| (feed, Vec::new())));
        let bound: Vec<Bound> = feeds
            .map(|(f, patches)| {
                // The patches are copied into it, so it is this draw's alone.
                let (buffer, offset) = if self.indirect.is_some() && f.bytes.is_empty() {
                    // An indirect draw's array, left in guest memory: kept in its pool's window.
                    let Some((addr, _)) =
                        f.origin.filter(|_| f.step == wgpu::VertexStepMode::Vertex)
                    else {
                        return Err("an indirect draw reads a vertex array it cannot keep".into());
                    };
                    let (pool, offset) = self.kept_window(addr, wgpu::BufferUsages::VERTEX, ctx)?;
                    if !offset.is_multiple_of(4) {
                        return Err("an indirect draw's vertex array is not word aligned".into());
                    }
                    (pool, offset)
                } else if patches.is_empty() {
                    let buffer = self.shared_buffer("vertex", &f.bytes, wgpu::BufferUsages::VERTEX);
                    (buffer, 0)
                } else {
                    (
                        self.buffer("vertex", &f.bytes, wgpu::BufferUsages::VERTEX),
                        0,
                    )
                };
                // Kept so the next instances can be laid out beside it; see `Gpu::emit_pending`.
                let element = (f.step == wgpu::VertexStepMode::Instance && patches.is_empty())
                    .then(|| f.bytes.to_vec());
                Ok(Bound {
                    buffer,
                    offset,
                    patches,
                    attributes: f.attributes,
                    stride: f.stride,
                    step: f.step,
                    element,
                })
            })
            .collect::<std::result::Result<_, String>>()?;
        Ok((bound, in_place))
    }

    /// Record the draw into the open pass, or widen the held-back one it continues. Returns
    /// whether the draw can still be merged into.
    fn record_draw(
        &mut self,
        p: &Prepared,
        recipe: Recipe,
        pipelines: &[wgpu::RenderPipeline],
        groups: &Groups,
        bound: &[Bound],
        index: Option<(wgpu::Buffer, wgpu::IndexFormat, i32, u64)>,
        indirect: Option<wgpu::Buffer>,
    ) -> bool {
        // In pixels, except on the expanded route where the attachment is in texels.
        let (sx, sy) = match p.render {
            Render::Expanded => (p.state.grid.samples_x, p.state.grid.samples_y),
            _ => (1, 1),
        };
        let viewport = &p.state.viewport;
        let scissor = p.state.scissor;
        let scissor = [
            scissor.x0 * sx,
            scissor.y0 * sy,
            scissor.x1.saturating_sub(scissor.x0) * sx,
            scissor.y1.saturating_sub(scissor.y0) * sy,
        ];
        let blends = std::iter::once(&p.state.target)
            .chain(&p.state.extra_targets)
            .flatten()
            .any(|t| t.blend.is_some());
        let blend_constant = blends.then_some(p.state.blend_constant);
        let stencil_reference = p
            .state
            .depth
            .and_then(|d| d.stencil)
            .map(|s| u32::from(s.reference));
        let index_buffer = index
            .as_ref()
            .map(|(buffer, format, _, offset)| (buffer, *format, *offset));
        // One pipeline, or one per sample with the geometry moved onto it.
        let passes: Vec<(&wgpu::RenderPipeline, [f32; 6])> = pipelines
            .iter()
            .enumerate()
            .map(|(sample, pipeline)| {
                let (shift_x, shift_y) = match pipelines.len() {
                    1 => (0.0, 0.0),
                    _ => p.state.grid.texel_shift(sample as u32),
                };
                let rect = [
                    viewport.x * sx as f32 + shift_x,
                    viewport.y * sy as f32 + shift_y,
                    viewport.width * sx as f32,
                    viewport.height * sy as f32,
                    viewport.min_depth.clamp(0.0, 1.0),
                    viewport.max_depth.clamp(0.0, 1.0),
                ];
                (pipeline, rect)
            })
            .collect();
        // One instance, numbered so `instance_index` matches `gl_InstanceID`; or a square's
        // four corners an instance per wide point, whose shader is given `gl_InstanceID`.
        let (count, instances) = match p.state.wide_points {
            Some(_) => (4, 0..p.count),
            None => (p.count, p.instance..p.instance + 1),
        };
        let mut call = crate::DrawCall {
            count,
            base_vertex: index.as_ref().map(|(_, _, base, _)| *base),
            instances,
            instanced: Vec::new(),
            recipe: None,
            indirect: indirect.clone(),
        };
        // The next instance of the draw before, in the state it left, widens that draw, its
        // instanced arrays' elements laid out after the earlier instances'.
        let max_stride = u64::from(self.device_limits.max_vertex_buffer_array_stride);
        let mut instanced = Vec::new();
        let mut mergeable =
            passes.len() == 1 && indirect.is_none() && p.state.wide_points.is_none();
        for (slot, b) in bound.iter().enumerate() {
            if b.step != wgpu::VertexStepMode::Instance {
                continue;
            }
            let Some(element) = b.element.as_deref() else {
                mergeable = false;
                continue;
            };
            let stride = crate::instance_stride(element.len());
            mergeable &= !element.is_empty()
                && stride <= max_stride
                && b.attributes
                    .iter()
                    .all(|a| a.offset + a.format.size() <= stride);
            instanced.push((slot, element));
        }
        let merges = mergeable
            && self.pass.as_ref().is_some_and(|open| {
                stencil_reference.is_none_or(|r| open.set.stencil_reference == Some(r))
                    && open
                        .pending
                        .as_ref()
                        .is_some_and(|d| d.continued_by(&call, &instanced))
                    && open.set.holds(
                        [&groups.vs, &groups.fs],
                        &groups.offsets,
                        bound
                            .iter()
                            .map(|b| (b.step == wgpu::VertexStepMode::Vertex).then_some(&b.buffer)),
                        scissor,
                        blend_constant,
                        index_buffer.map(|(buffer, format, _)| (buffer, format)),
                        passes[0],
                    )
            });
        if merges {
            let open = self.pass.as_mut().expect("a pass was opened or joined");
            if let Some(pending) = open.pending.as_mut() {
                pending.instances.end += 1;
                for ((_, _, elements), (_, element)) in pending.instanced.iter_mut().zip(&instanced)
                {
                    elements.extend_from_slice(element);
                }
            }
            self.instances_merged += 1;
        } else {
            self.emit_pending();
            if mergeable && !instanced.is_empty() {
                call.instanced = instanced
                    .iter()
                    .map(|(slot, element)| (*slot, element.len(), element.to_vec()))
                    .collect();
                call.recipe = Some(Box::new(recipe));
            }
            let open = self.pass.as_mut().expect("a pass was opened or joined");
            let (pass, set) = (&mut open.pass, &mut open.set);
            let mut skipped = 0u64;
            let mut fresh = |changed: bool| {
                skipped += u64::from(!changed);
                changed
            };
            for (slot, (group, offsets)) in [&groups.vs, &groups.fs]
                .into_iter()
                .zip(&groups.offsets)
                .enumerate()
            {
                let now = Some((group.clone(), offsets.clone()));
                if fresh(set.groups[slot] != now) {
                    pass.set_bind_group(slot as u32, group, offsets);
                    set.groups[slot] = now;
                }
            }
            for (slot, b) in bound.iter().enumerate() {
                if set.vertex.len() <= slot {
                    set.vertex.resize(slot + 1, None);
                }
                // Bound at an offset, it is set every time and named for no later draw.
                if b.offset != 0 {
                    pass.set_vertex_buffer(slot as u32, b.buffer.slice(b.offset..));
                    set.vertex[slot] = None;
                } else if fresh(set.vertex[slot].as_ref() != Some(&b.buffer)) {
                    pass.set_vertex_buffer(slot as u32, b.buffer.slice(..));
                    set.vertex[slot] = Some(b.buffer.clone());
                }
            }
            if fresh(set.scissor != Some(scissor)) {
                pass.set_scissor_rect(scissor[0], scissor[1], scissor[2], scissor[3]);
                set.scissor = Some(scissor);
            }
            if let Some(constant) = blend_constant {
                if fresh(set.blend_constant != Some(constant)) {
                    let [r, g, b, a] = constant;
                    pass.set_blend_constant(wgpu::Color {
                        r: f64::from(r),
                        g: f64::from(g),
                        b: f64::from(b),
                        a: f64::from(a),
                    });
                    set.blend_constant = Some(constant);
                }
            }
            if let Some(reference) = stencil_reference {
                if fresh(set.stencil_reference != Some(reference)) {
                    pass.set_stencil_reference(reference);
                    set.stencil_reference = Some(reference);
                }
            }
            if let Some((buffer, format, offset)) = index_buffer {
                let now = Some((buffer.clone(), format));
                if offset != 0 {
                    pass.set_index_buffer(buffer.slice(offset..), format);
                    set.index = None;
                } else if fresh(set.index != now) {
                    pass.set_index_buffer(buffer.slice(..), format);
                    set.index = now;
                }
            }
            for &(pipeline, rect) in &passes {
                if fresh(set.pipeline.as_ref() != Some(pipeline)) {
                    pass.set_pipeline(pipeline);
                    set.pipeline = Some(pipeline.clone());
                }
                if fresh(set.viewport != Some(rect)) {
                    pass.set_viewport(rect[0], rect[1], rect[2], rect[3], rect[4], rect[5]);
                    set.viewport = Some(rect);
                }
                if !mergeable {
                    call.record(pass);
                }
            }
            self.pass_calls_skipped += skipped;
            if mergeable {
                open.pending = Some(call);
            }
        }
        mergeable
    }

    /// Open a render pass over the draw's targets, first copying in what it needs on the device.
    fn begin_pass(&mut self, p: &Prepared, bound: &[Bound], groups: &Groups, targets: PassTargets) {
        let PassTargets {
            colour: colour_target,
            extra_colours,
            depth: depth_target,
            globals: held_globals,
            scratch,
        } = targets;
        // Its own targets' waiting clears it makes as it begins; `take_batch` records the rest.
        let colour_loads: Vec<wgpu::LoadOp<wgpu::Color>> = std::iter::once(&colour_target)
            .chain(&extra_colours)
            .map(
                |target| match target.as_ref().and_then(|t| self.take_clear(t)) {
                    Some(PendingClear::Colour(colour)) => wgpu::LoadOp::Clear(colour),
                    _ => wgpu::LoadOp::Load,
                },
            )
            .collect();
        let depth_clear = depth_target.as_ref().and_then(|t| self.take_clear(t));
        let mut encoder = self.take_batch();
        // Copied in once per pass; draws joining it render on, and `end_pass` copies it back.
        if let Some((held, texture, size)) = &scratch {
            encoder.copy_texture_to_texture(held.as_image_copy(), texture.as_image_copy(), *size);
        }
        for (_, layers) in &p.images {
            for layer in layers {
                layer.copy_in(&mut encoder);
            }
        }
        let vertex_patches = bound.iter().map(|b| (&b.buffer, &b.patches));
        let group_patches = groups.patched.iter().map(|(b, p)| (b, p));
        for (buffer, patches) in vertex_patches.chain(group_patches) {
            for patch in patches {
                encoder.copy_buffer_to_buffer(
                    &patch.source,
                    patch.from,
                    buffer,
                    patch.to,
                    patch.len,
                );
            }
        }
        let colour_view = colour_target.as_ref().map(|t| self.view(t, None));
        let extra_views: Vec<Option<wgpu::TextureView>> = extra_colours
            .iter()
            .map(|t| t.as_ref().map(|t| self.view(t, None)))
            .collect();
        let depth_view = depth_target.as_ref().map(|t| self.view(t, None));
        // Output 0 first, at its location even when only later ones attach.
        let colour: Vec<Option<wgpu::RenderPassColorAttachment>> =
            std::iter::once(colour_view.as_ref())
                .chain(extra_views.iter().map(Option::as_ref))
                .zip(colour_loads)
                .take(colour_locations(colour_view.is_some(), &extra_views))
                .map(|(view, load)| {
                    view.map(|view| wgpu::RenderPassColorAttachment {
                        view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load,
                            store: wgpu::StoreOp::Store,
                        },
                    })
                })
                .collect();
        let timed = self.time_pass(|| {
            let targets = colour_target
                .iter()
                .chain(extra_colours.iter().flatten())
                .chain(&depth_target);
            format!("draws {}", crate::timing::attachments(targets))
        });
        let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("draws"),
            color_attachments: &colour,
            depth_stencil_attachment: depth_view
                .as_ref()
                .zip(depth_target.as_ref())
                .map(|(view, t)| crate::depth_attachment(view, t.format(), depth_clear)),
            timestamp_writes: self.render_timestamps(timed),
            occlusion_query_set: None,
            multiview_mask: None,
        });
        // Kept open beside its encoder, which stays locked until `end_pass`.
        let pass = pass.forget_lifetime();
        self.restore_batch(encoder);
        self.pass = Some(crate::OpenPass {
            pass,
            colour: colour_target,
            extra_colours,
            depth: depth_target,
            globals: held_globals,
            set: crate::PassState::default(),
            pending: None,
            timed,
            scratch: scratch.clone(),
        });
    }

    /// The texture draws into a colour target larger than their depth surface render to, one per
    /// format and size: a title draws tens of thousands of them.
    fn colour_scratch(
        &mut self,
        format: wgpu::TextureFormat,
        size: wgpu::Extent3d,
    ) -> wgpu::Texture {
        let key = (format, size.width, size.height);
        if let Some(texture) = self.colour_scratches.get(&key) {
            return texture.clone();
        }
        if self.colour_scratches.len() >= crate::MAX_COLOUR_SCRATCHES {
            let dropped: Vec<wgpu::Texture> = self
                .colour_scratches
                .drain()
                .map(|(_, texture)| texture)
                .collect();
            // A draw recorded before this one may still render to them.
            self.scratch
                .extend(dropped.into_iter().map(Scratch::Texture));
        }
        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("colour scratch"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        self.colour_scratches.insert(key, texture.clone());
        texture
    }

    /// The view a draw renders one of its surfaces through, with any companion in place.
    fn attachment(
        &mut self,
        p: &Prepared,
        addr: u64,
        writes: bool,
    ) -> std::result::Result<wgpu::Texture, String> {
        match p.render {
            Render::Companion(shape) => self.companion(addr, shape, p.state.grid)?,
            // Put back whatever a companion holds first.
            Render::Direct | Render::Expanded => self.resolve_companion(addr)?,
        }
        let held = self
            .space
            .held
            .get_mut(&addr)
            .ok_or("the surface was not held")?;
        held.dirty |= writes;
        held.writes += u64::from(writes);
        // What the device draws now is newer than what the guest wrote over the surface.
        if writes {
            held.overwritten.clear();
        }
        Ok(match &held.companion {
            Some(companion) => companion.texture.clone(),
            None => held.texture.clone(),
        })
    }

    /// End the render pass draws share, so the encoder can record something else.
    #[track_caller]
    pub(super) fn end_pass(&mut self) {
        if self.pass.is_some() {
            self.pass_closed_at = Some(std::panic::Location::caller());
        }
        self.emit_pending();
        let scratch = self.pass.take().and_then(|open| open.scratch);
        // Whatever reads the surface next does so outside a pass, so after this copy.
        if let (Some((held, texture, size)), Some(encoder)) = (scratch, self.batch.as_mut()) {
            encoder.copy_texture_to_texture(texture.as_image_copy(), held.as_image_copy(), size);
        }
        self.record_pending_clears();
    }

    /// Whether the open pass draws into any of `textures`, or into a copy of one.
    pub(super) fn pass_attaches(&self, textures: &[wgpu::Texture]) -> bool {
        let Some(open) = &self.pass else {
            return false;
        };
        textures.iter().any(|texture| {
            open.colour.as_ref() == Some(texture)
                || open.depth.as_ref() == Some(texture)
                || open.extra_colours.iter().flatten().any(|t| t == texture)
                || open
                    .scratch
                    .as_ref()
                    .is_some_and(|(held, _, _)| held == texture)
        })
    }

    /// The whole clear waiting for `texture`, which the caller now makes.
    fn take_clear(&mut self, texture: &wgpu::Texture) -> Option<PendingClear> {
        let at = self.pending_clears.iter().position(|(t, _)| t == texture)?;
        self.clears_folded += 1;
        Some(self.pending_clears.remove(at).1)
    }

    /// Record the whole clears no pass made, each in a pass of its own, before whatever the
    /// batch records next.
    fn record_pending_clears(&mut self) {
        if self.pending_clears.is_empty() {
            return;
        }
        let mut encoder = self.batch.take().unwrap_or_else(|| {
            self.device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("draws"),
                })
        });
        for (texture, clear) in std::mem::take(&mut self.pending_clears) {
            let view = self.view(&texture, None);
            let colour = match clear {
                PendingClear::Colour(colour) => Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(colour),
                        store: wgpu::StoreOp::Store,
                    },
                }),
                PendingClear::Depth { .. } => None,
            };
            let depth = match clear {
                PendingClear::Depth { .. } => Some(crate::depth_attachment(
                    &view,
                    texture.format(),
                    Some(clear),
                )),
                PendingClear::Colour(_) => None,
            };
            encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("clear"),
                color_attachments: &[colour],
                depth_stencil_attachment: depth,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
        }
        self.batch = Some(encoder);
    }

    /// Record the draw the open pass holds back. Instances merged into it read their instanced
    /// arrays from one buffer of their elements, each at `instance_index` strides in, through a
    /// pipeline reading those arrays at that stride.
    pub(super) fn emit_pending(&mut self) {
        let Some(call) = self.pass.as_mut().and_then(|open| open.pending.take()) else {
            return;
        };
        if call.instances.len() > 1 {
            if let Some(recipe) = &call.recipe {
                let strides: Vec<(usize, u64)> = call
                    .instanced
                    .iter()
                    .map(|&(slot, len, _)| (slot, crate::instance_stride(len)))
                    .collect();
                let pipeline = self.pipeline(&recipe.with_strides(&strides), None);
                let buffers: Vec<(usize, wgpu::Buffer)> = call
                    .instanced
                    .iter()
                    .zip(&strides)
                    .map(|((slot, len, elements), &(_, stride))| {
                        let stride = stride as usize;
                        // The instances before the first are never read.
                        let mut bytes = vec![0u8; call.instances.start as usize * stride];
                        for element in elements.chunks_exact(*len) {
                            bytes.extend_from_slice(element);
                            bytes.resize(bytes.len() + stride - len, 0);
                        }
                        (
                            *slot,
                            self.buffer("instances", &bytes, wgpu::BufferUsages::VERTEX),
                        )
                    })
                    .collect();
                let open = self.pass.as_mut().expect("the pass the draw was held in");
                open.pass.set_pipeline(&pipeline);
                open.set.pipeline = Some(pipeline);
                for (slot, buffer) in buffers {
                    open.pass.set_vertex_buffer(slot as u32, buffer.slice(..));
                    open.set.vertex[slot] = Some(buffer);
                }
            }
        }
        if let Some(open) = self.pass.as_mut() {
            call.record(&mut open.pass);
        }
    }
}

/// How many colour locations a pass declares: none for a depth-only one, else output 0's and each
/// later output's up to the last attached.
fn colour_locations<T>(output_0: bool, extras: &[Option<T>]) -> usize {
    match extras.iter().rposition(Option::is_some) {
        Some(last) => last + 2,
        None => usize::from(output_0),
    }
}

/// The attachments, scratch copy and held globals of the pass a draw opens.
struct PassTargets {
    colour: Option<wgpu::Texture>,
    extra_colours: Vec<Option<wgpu::Texture>>,
    depth: Option<wgpu::Texture>,
    globals: Vec<(wgpu::Buffer, bool)>,
    scratch: Option<(wgpu::Texture, wgpu::Texture, wgpu::Extent3d)>,
}

/// A draw's bind groups, and the buffers of its own that copies fill before its pass: constant
/// buffers with what compute launches wrote over them, and copies of written globals.
struct Groups {
    vs: wgpu::BindGroup,
    fs: wgpu::BindGroup,
    /// Each group's dynamic offsets: where its constants are in the arena.
    offsets: [Vec<u32>; 2],
    patched: Vec<(wgpu::Buffer, Vec<crate::Patch>)>,
}

/// Everything a draw's pipeline is built from, kept with a held-back draw so the pipeline can
/// be rebuilt with its instanced arrays read at a real stride. See [`Gpu::emit_pending`].
#[derive(Debug, Clone)]
pub(crate) struct Recipe {
    /// What the pipeline is cached by; its buffers follow [`Recipe::buffers`].
    key: PipelineKey,
    modules: [wgpu::ShaderModule; 2],
    group_layouts: [wgpu::BindGroupLayout; 2],
    primitive: wgpu::PrimitiveState,
    multisample: wgpu::MultisampleState,
    colour_targets: Vec<Option<wgpu::ColorTargetState>>,
    /// Each vertex buffer's stride, step and attributes, in binding order.
    buffers: Vec<(u64, wgpu::VertexStepMode, Vec<wgpu::VertexAttribute>)>,
}

impl Recipe {
    fn with_buffers(
        mut self,
        buffers: Vec<(u64, wgpu::VertexStepMode, Vec<wgpu::VertexAttribute>)>,
    ) -> Recipe {
        self.key.buffers = buffers
            .iter()
            .map(|(stride, step, attributes)| {
                let attributes = attributes
                    .iter()
                    .map(|a| (a.format, a.offset, a.shader_location))
                    .collect();
                (
                    *stride as u32,
                    *step == wgpu::VertexStepMode::Instance,
                    attributes,
                )
            })
            .collect();
        self.buffers = buffers;
        self
    }

    /// The same pipeline with each of `strides`' slots, an instanced array, read at its stride.
    pub(crate) fn with_strides(&self, strides: &[(usize, u64)]) -> Recipe {
        let mut buffers = self.buffers.clone();
        for &(slot, stride) in strides {
            buffers[slot].0 = stride;
        }
        self.clone().with_buffers(buffers)
    }
}

/// The vertex buffers the shader reads, one feed per piece, with the array each reads.
fn vertex_feeds(
    p: &Prepared,
) -> std::result::Result<(Vec<Feed<'_>>, Vec<Option<&state::VertexBuffer>>), String> {
    // Vertex buffers the shader reads; the stride travels with each buffer.
    let mut feeds: Vec<Feed> = Vec::new();
    // The array each feed reads, while feeds are not folded together.
    let mut feed_arrays: Vec<Option<&state::VertexBuffer>> = Vec::new();
    let wide_points = p.state.wide_points.is_some();
    // An indexed draw of wide points reads each point's vertex as an instance, so its
    // per-vertex arrays are gathered into point order: each index's element of the upload,
    // which starts at the lowest.
    let gathered: Option<Vec<u32>> = p
        .uploads
        .index
        .as_ref()
        .filter(|_| wide_points)
        .map(|index| index.indices().iter().map(|i| i - index.lowest).collect());
    for buffer in &p.state.vertex_buffers {
        let attributes: Vec<wgpu::VertexAttribute> = buffer
            .attributes
            .iter()
            .filter(|a| p.vs_layout.attributes.contains(&(a.location as usize)))
            .map(|a| wgpu::VertexAttribute {
                format: vertex_format(a.format),
                offset: u64::from(a.offset),
                shader_location: a.location,
            })
            .collect();
        if attributes.is_empty() {
            continue;
        }
        let upload = p
            .uploads
            .vertex
            .iter()
            .find(|v| v.array == buffer.index)
            .ok_or("a bound vertex array with no bytes")?;
        // An instanced array uploads only this instance's element, so its stride is zero.
        let stride = match buffer.step {
            state::StepMode::Instance => 0,
            state::StepMode::Vertex => u64::from(buffer.stride),
        };
        let mut bytes = std::borrow::Cow::Borrowed(&upload.bytes[..]);
        if let (Some(indices), true) = (&gathered, stride != 0) {
            bytes = std::borrow::Cow::Owned(gather_elements(upload, indices)?);
        }
        // Metal drops a vertex whose stride runs past the end of the buffer.
        let whole = bytes.len().next_multiple_of(stride.max(1) as usize);
        if whole != bytes.len() {
            bytes.to_mut().resize(whole, 0);
        }
        let step = match buffer.step {
            state::StepMode::Vertex if !wide_points => wgpu::VertexStepMode::Vertex,
            _ => wgpu::VertexStepMode::Instance,
        };
        let read = upload.addr..upload.addr + upload.inside;
        for (bytes, attributes, shift, part_stride) in
            crate::within_stride(bytes, attributes, stride)
        {
            let (bytes, widened) = crate::aligned_stride(bytes, part_stride);
            // Widening moves every element but the first.
            let origin = shift
                .filter(|_| gathered.is_none() || stride == 0)
                .filter(|_| widened == stride || bytes.len() <= stride as usize)
                .map(|shift| (upload.addr + shift, upload.inside.saturating_sub(shift)));
            feeds.push(Feed {
                bytes,
                origin,
                read: read.clone(),
                attributes,
                stride: widened,
                step,
            });
            feed_arrays.push(Some(buffer));
        }
    }
    // Unbound locations read a constant buffer of the two default vectors.
    let fed: Vec<usize> = feeds
        .iter()
        .flat_map(|f| f.attributes.iter().map(|a| a.shader_location as usize))
        .collect();
    let unfed: Vec<wgpu::VertexAttribute> = p
        .vs_layout
        .attributes
        .iter()
        .filter(|l| !fed.contains(l))
        .map(|&location| wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x4,
            offset: if p.state.fixed_attributes.contains(&(location as u32)) {
                DEFAULT_ATTRIBUTE
            } else {
                ABSENT_ATTRIBUTE
            },
            shader_location: location as u32,
        })
        .collect();
    if !unfed.is_empty() {
        feed_arrays.push(None);
        feeds.push(Feed {
            bytes: std::borrow::Cow::Borrowed(&ATTRIBUTE_DEFAULTS),
            origin: None,
            read: 0..0,
            attributes: unfed,
            stride: 0,
            step: wgpu::VertexStepMode::Vertex,
        });
    }
    Ok((feeds, feed_arrays))
}

/// The elements of `upload` at `elements`, in their order.
fn gather_elements(
    upload: &switch_core::gpu::upload::VertexUpload,
    elements: &[u32],
) -> std::result::Result<Vec<u8>, String> {
    let stride = upload.stride as usize;
    let mut out = Vec::with_capacity(elements.len() * stride);
    for &element in elements {
        let at = element as usize * stride;
        // The array's last element may be cut short where the attributes end.
        let element = upload
            .bytes
            .get(at..)
            .ok_or("a wide point's index past its vertex upload")?;
        let element = &element[..stride.min(element.len())];
        out.extend_from_slice(element);
        out.resize(out.len().next_multiple_of(stride), 0);
    }
    Ok(out)
}
