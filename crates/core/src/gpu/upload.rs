//! The bytes a draw moves between guest memory and a device: vertices, indices,
//! constants and textures read out, render targets written back. Uploads are bounded
//! by what the draw touches and capped at [`MAX_UPLOAD`].

use crate::gpu::bcn::Codec;
use crate::gpu::engine::threed::{DepthLayout, Engine3D, RenderTarget, ShaderStage};
use crate::gpu::exec::ExecCtx;
use crate::gpu::pipeline::{Format, Pipeline, StepMode, VertexBuffer};
use crate::gpu::surface::{ColorFormat, Layout, RowRuns};
use crate::gpu::texture::{self, DepthTexel, Sampler, TexelKind, Texture};
use crate::{Error, Result};
use switch_shader::texture::{MipFilter, SwizzleSource, TextureSlot};

/// Which constant banks to resolve.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Banks<'a> {
    /// Every bank the draw has bound.
    Bound,
    /// Only the banks the shaders read, per stage, and up to the byte each reads to.
    Read(&'a [(ShaderStage, u32, u32)]),
}

/// The most one buffer will be read into memory: 64 MiB.
pub const MAX_UPLOAD: u64 = 64 << 20;

const CONSTBUF_BANKS: u32 = 32;

/// Index width handed to a backend; 8-bit indices are widened to 16.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IndexFormat {
    Uint16,
    Uint32,
}

/// Bytes `count` elements reach: whole strides, except the last, which is
/// only as long as its attributes (as WebGPU sizes it).
fn vertex_span(count: u32, buffer: &VertexBuffer) -> u64 {
    let last = buffer
        .attributes
        .iter()
        .map(|a| a.offset + a.format.size())
        .max()
        .unwrap_or(buffer.stride);
    u64::from(count.saturating_sub(1)) * u64::from(buffer.stride) + u64::from(last)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VertexUpload {
    /// Matches [`crate::gpu::pipeline::VertexBuffer::index`].
    pub array: u32,
    /// The GPU address of `bytes[0]`.
    pub addr: u64,
    /// How many of `bytes` came from memory; past the array's limit they are zero.
    pub inside: u64,
    /// The element these bytes start at; a backend must offset by it.
    pub first: u32,
    pub stride: u32,
    pub bytes: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexUpload {
    pub format: IndexFormat,
    pub bytes: Vec<u8>,
    /// Lowest and highest index used, which bound the vertex uploads.
    pub lowest: u32,
    pub highest: u32,
}

impl IndexUpload {
    /// The indices, widened, for backends that rewrite fans or quads.
    pub fn indices(&self) -> Vec<u32> {
        match self.format {
            IndexFormat::Uint16 => self
                .bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| u32::from(u16::from_le_bytes([b[0], b[1]])))
                .collect(),
            IndexFormat::Uint32 => self
                .bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConstantUpload {
    pub stage: ShaderStage,
    pub bank: u32,
    pub bytes: Vec<u8>,
}

/// What decides a texture upload's bytes, all from the TIC: a rewritten
/// descriptor is a new key, and texel writes are caught by watched pages.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TextureKey {
    pub addr: u64,
    pub width: u32,
    pub height: u32,
    pub layers: u32,
    pub layer_stride: u32,
    pub row_bytes: u32,
    pub rows: u32,
    pub block_depth_gobs: u32,
    pub layout: Layout,
    pub format: Format,
    pub srgb: bool,
    /// Levels the texels hold, the base included.
    pub levels: u32,
}

/// One texture, deswizzled into linear rows; compressed blocks stay encoded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextureUpload {
    /// The stage whose constant buffer named this texture.
    pub stage: ShaderStage,
    pub slot: TextureSlot,
    pub handle: u32,
    pub format: Format,
    pub width: u32,
    pub height: u32,
    pub layers: u32,
    /// Bytes per row of the linear image; a row of blocks when compressed.
    pub row_bytes: u32,
    /// Rows per layer, in texels or blocks.
    pub rows: u32,
    pub texels: Texels,
    /// The smaller levels whose texels follow the base's in [`TextureUpload::texels`], each
    /// level's layers back to back, largest first.
    pub mips: Vec<MipShape>,
    pub key: TextureKey,
    /// How far past `key.addr` the read reached, for page watching.
    pub source_len: u64,
    /// Channel swizzle, applied by the backend when sampling.
    pub swizzle: [SwizzleSource; 4],
    pub sampler: Sampler,
    /// Mip levels dropped to fit [`MAX_UPLOAD`]: the bytes are the guest's level `shrink`,
    /// so the image is this many halvings smaller than the shader expects.
    pub shrink: u32,
    /// Whether the texels are guest memory's bytes unit for unit, neither decoded nor expanded.
    pub raw: bool,
}

/// A mip level held after the base: its extent and the layout of each of its layers' rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MipShape {
    pub width: u32,
    pub height: u32,
    pub row_bytes: u32,
    pub rows: u32,
}

/// A texture's layers back to back, or the image to read them from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Texels {
    /// Shared, so a cache hit costs a refcount.
    Read(std::sync::Arc<[u8]>),
    /// Left in guest memory, as [`Cached::Defer`] asked: the base, then each level of
    /// [`TextureUpload::mips`]. [`TextureUpload::read_texels`] reads them.
    Unread(Vec<Texture>),
}

/// What a reader of textures already has for a key.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Cached {
    /// The bytes, read before and current.
    Bytes(std::sync::Arc<[u8]>),
    /// Nothing it will read: it has the texels elsewhere, so reading them now is wasted.
    Defer,
    /// Nothing; read them now.
    Read,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Uploads {
    pub vertex: Vec<VertexUpload>,
    pub index: Option<IndexUpload>,
    /// An indirect draw's indices, as a GPU address and length left in guest memory: `index`
    /// then names only their format.
    pub indirect_index: Option<(u64, u64)>,
    pub constants: Vec<ConstantUpload>,
    pub textures: Vec<TextureUpload>,
}

impl Uploads {
    pub fn len(&self) -> usize {
        self.vertex.iter().map(|v| v.bytes.len()).sum::<usize>()
            + self.index.as_ref().map_or(0, |i| i.bytes.len())
            + self.constants.iter().map(|c| c.bytes.len()).sum::<usize>()
            + self
                .textures
                .iter()
                .map(|t| t.bytes().map_or(0, |b| b.len()))
                .sum::<usize>()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Resolve what [`Engine3D::last_draw`] reads. `slots` are each stage's
    /// texture handle slots, from the shader translation.
    pub fn of(
        engine: &Engine3D,
        pipeline: &Pipeline,
        ctx: &ExecCtx,
        banks: Banks<'_>,
        slots: &[(ShaderStage, TextureSlot)],
    ) -> Result<Uploads> {
        Uploads::of_cached(engine, pipeline, ctx, banks, slots, &mut |_| Cached::Read)
    }

    /// [`Uploads::of`], with `cached` answering for textures already read.
    pub fn of_cached(
        engine: &Engine3D,
        pipeline: &Pipeline,
        ctx: &ExecCtx,
        banks: Banks<'_>,
        slots: &[(ShaderStage, TextureSlot)],
        cached: &mut dyn FnMut(&TextureKey) -> Cached,
    ) -> Result<Uploads> {
        let call = engine.last_draw;
        let mut indirect_index = None;
        let index = if call.indexed && call.indirect {
            // Left in guest memory for the backend to keep: only the device knows which are read.
            let (width, format) = match call.index_format {
                1 => (2u64, IndexFormat::Uint16),
                2 => (4, IndexFormat::Uint32),
                _ => {
                    return Err(Error::Gpu(
                        "an indirect draw reads 8-bit indices, which are widened".into(),
                    ))
                }
            };
            let start = engine.index_array_start() + u64::from(call.first) * width;
            indirect_index = Some((start, u64::from(call.count) * width));
            Some(IndexUpload {
                format,
                bytes: Vec::new(),
                lowest: 0,
                highest: 0,
            })
        } else if call.indexed {
            Some(read_indices(
                ctx,
                engine.index_array_start(),
                call.first,
                call.count,
                call.index_format,
            )?)
        } else {
            None
        };

        let mut vertex = Vec::new();
        for buffer in &pipeline.vertex_buffers {
            vertex.extend(read_vertex_array(engine, buffer, index.as_ref(), ctx)?);
        }

        let mut constants = Vec::new();
        for stage in [ShaderStage::VertexB, ShaderStage::Fragment] {
            for bank in 0..CONSTBUF_BANKS {
                let mut reach = u32::MAX;
                if let Banks::Read(wanted) = banks {
                    let Some(&(_, _, extent)) =
                        wanted.iter().find(|&&(s, b, _)| (s, b) == (stage, bank))
                    else {
                        continue;
                    };
                    reach = extent;
                }
                let Some((addr, size)) = engine.bound_constbuf(stage, bank) else {
                    continue;
                };
                let size = size.min(reach);
                if size == 0 {
                    continue;
                }
                constants.push(ConstantUpload {
                    stage,
                    bank,
                    bytes: read_constant_bank(ctx, addr, u64::from(size))?,
                });
            }
        }

        let mut textures = Vec::new();
        for stage in [ShaderStage::VertexB, ShaderStage::Fragment] {
            let bank = |bank: u8| engine.bound_constbuf(stage, u32::from(bank));
            let pools = TexturePools {
                stage,
                tex_cb_index: engine.tex_cb_index(),
                header_pool: engine.tex_header_pool(),
                sampler_pool: engine.tex_sampler_pool(),
                bank: &bank,
            };
            let wanted: Vec<TextureSlot> = slots
                .iter()
                .filter(|&&(s, _)| s == stage)
                .map(|&(_, slot)| slot)
                .collect();
            textures.extend(read_textures(pools, ctx, &wanted, cached)?);
        }

        Ok(Uploads {
            vertex,
            index,
            indirect_index,
            constants,
            textures,
        })
    }
}

/// The bytes an indirect draw may read from `start`, whose words only the device knows: to
/// `last`, the buffer's last byte, when that is set and within [`MAX_UPLOAD`], else what the
/// mapping holding `start` has past it, up to that cap. Nintendo's drivers leave the last byte
/// at the top of the address space.
pub fn indirect_span(start: u64, last: u64, ctx: &ExecCtx) -> Option<u64> {
    let mapped = ctx.vmm.translate(start).map(|(_, left)| left)?;
    let stated = last
        .checked_sub(start)
        .map(|span| span + 1)
        .filter(|&span| span <= MAX_UPLOAD);
    let span = stated.unwrap_or(mapped).min(mapped).min(MAX_UPLOAD);
    (span > 0).then_some(span)
}

/// The bytes of `buffer`'s array [`Engine3D::last_draw`] reads, given its indices; `None` for
/// an empty draw. An instanced array reads only the current instance's element.
pub fn read_vertex_array(
    engine: &Engine3D,
    buffer: &VertexBuffer,
    index: Option<&IndexUpload>,
    ctx: &ExecCtx,
) -> Result<Option<VertexUpload>> {
    let call = engine.last_draw;
    let array = engine.vertex_array(buffer.index);
    let (first, count) = match buffer.step {
        // Each instance's element is uploaded on its own, which an indirect count rules out.
        StepMode::Instance if call.indirect => {
            return Err(Error::Gpu(
                "an indirect draw reads an instanced vertex array".into(),
            ))
        }
        StepMode::Instance => (engine.instance_id(), 1),
        // Left in guest memory for the backend to keep, whole: the base vertex is the device's.
        StepMode::Vertex if call.indirect => {
            let span = indirect_span(array.start, array.limit, ctx).ok_or_else(|| {
                Error::Gpu("an indirect draw reads an unmapped vertex array".into())
            })?;
            return Ok(Some(VertexUpload {
                array: buffer.index,
                addr: array.start,
                inside: span,
                first: 0,
                stride: buffer.stride,
                bytes: Vec::new(),
            }));
        }
        StepMode::Vertex => match index {
            // The indices stay as read; the vertices start where the lowest one points.
            Some(index) => (
                call.vertex_of(index.lowest),
                index.highest - index.lowest + 1,
            ),
            None => (call.first, call.count),
        },
    };
    // A zero stride is one element every vertex reads; only an empty draw reads nothing.
    if count == 0 {
        return Ok(None);
    }
    let length = vertex_span(count, buffer);
    let start = array.start + u64::from(first) * u64::from(buffer.stride);
    // `limit` is the last valid byte; reads past it are zero, as on hardware.
    let inside = match array.limit {
        0 => length,
        limit => (limit + 1).saturating_sub(start).min(length),
    };
    let mut bytes = if inside == 0 {
        Vec::new()
    } else {
        read_range(ctx, start, inside, "vertex array")?
    };
    bytes.resize(length as usize, 0);
    Ok(Some(VertexUpload {
        array: buffer.index,
        addr: start,
        inside,
        first,
        stride: buffer.stride,
        bytes,
    }))
}

/// A surface a draw renders into.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Target {
    pub format: Format,
    pub addr: u64,
    /// In texels, which on a multisampled surface is not pixels.
    pub width: u32,
    pub height: u32,
    pub layout: Layout,
    pub row_bytes: u32,
    pub rows: u32,
    /// Bytes per texel.
    pub unit: u32,
    /// Depth/stencil packing, for converting to the device format and back.
    pub depth: Option<DepthLayout>,
}

/// The low 8 bytes of a depth pixel, where depth and stencil sit, as a little-endian value.
#[inline(always)]
fn le_depth_pixel(bytes: &[u8]) -> u64 {
    let mut padded = [0u8; 8];
    let take = bytes.len().min(8);
    padded[..take].copy_from_slice(&bytes[..take]);
    u64::from_le_bytes(padded)
}

/// A pixel of up to 16 bytes as a little-endian value; per-byte shifts cost a call each on wasm.
#[inline(always)]
fn le_pixel(bytes: &[u8]) -> u128 {
    let mut padded = [0u8; 16];
    padded[..bytes.len()].copy_from_slice(bytes);
    u128::from_le_bytes(padded)
}

impl Target {
    pub fn len(&self) -> u64 {
        u64::from(self.row_bytes) * u64::from(self.rows)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Read the surface out as linear rows.
    pub fn read(&self, ctx: &ExecCtx) -> Result<Vec<u8>> {
        if self.len() > MAX_UPLOAD {
            return Err(Error::Gpu(format!(
                "upload: a {}x{} target is {} bytes, past the {MAX_UPLOAD}-byte cap",
                self.width,
                self.height,
                self.len()
            )));
        }
        let mut out = Vec::with_capacity(self.len() as usize);
        deswizzle(
            ctx,
            self.addr,
            self.layout,
            self.row_bytes,
            self.rows,
            self.unit,
            &mut out,
        )?;
        Ok(out)
    }

    /// Write linear rows back, swizzled.
    pub fn write(&self, ctx: &mut ExecCtx, rows: &[u8]) -> Result<()> {
        self.write_strided(ctx, rows, self.row_bytes)
    }

    /// [`Target::write`] from rows `stride` bytes apart, as a readback pads them.
    pub fn write_strided(&self, ctx: &mut ExecCtx, rows: &[u8], stride: u32) -> Result<()> {
        let want = (stride * self.rows) as usize;
        if rows.len() < want {
            return Err(Error::Gpu(format!(
                "upload: writing back {} bytes of a {want}-byte target",
                rows.len()
            )));
        }
        let per_row = self.row_bytes / self.unit.max(1);
        // Patched over the existing bytes: block-linear padding is not ours to zero.
        if let Some((cpu, mut raw)) = self.mapped(ctx)? {
            let runs = RowRuns::new(self.layout, self.row_bytes, per_row * self.unit);
            for y in 0..self.rows {
                let line = (y * stride) as usize;
                runs.row(y, |at, x, take| {
                    raw[at..at + take].copy_from_slice(&rows[line + x..line + x + take]);
                });
            }
            return ctx.write_span(cpu, &raw);
        }
        for y in 0..self.rows {
            for x in 0..per_row {
                let offset = self.layout.offset(x * self.unit, y, self.row_bytes);
                let at = self.addr + u64::from(offset);
                let from = ((y * stride) + x * self.unit) as usize;
                let value = le_pixel(&rows[from..from + self.unit as usize]);
                ctx.write_pixel(at, self.unit, value)?;
            }
        }
        Ok(())
    }

    /// The swizzled bytes and their address, when one mapping holds them all.
    fn mapped(&self, ctx: &ExecCtx) -> Result<Option<(u64, Vec<u8>)>> {
        let swizzled = u64::from(self.layout.layer_stride(self.row_bytes, self.rows));
        let Some(cpu) = ctx.span(self.addr, swizzled) else {
            return Ok(None);
        };
        let mut raw = vec![0u8; swizzled as usize];
        ctx.read_span(cpu, &mut raw)?;
        Ok(Some((cpu, raw)))
    }

    pub fn depth_kind(&self) -> Option<DepthKind> {
        self.depth.map(DepthKind::of)
    }

    /// Read a depth surface as device rows, one [`DepthKind::unit`] per texel, stencil dropped.
    /// Only the leftmost `columns` texels of each row are converted and kept.
    pub fn read_depth(&self, ctx: &ExecCtx, columns: u32) -> Result<Vec<u8>> {
        let (layout, kind) = self.depth_parts()?;
        let rows = self.read(ctx)?;
        let unit = self.unit as usize;
        let stride = (self.row_bytes as usize).max(1);
        let keep = (columns as usize * unit).min(stride);
        // `Z16` and `ZF32` are already what the device holds, bit for bit.
        let direct = kind == DepthKind::Unorm16 || (layout.depth_bits == 0 && unit == 4);
        if direct && keep == stride {
            return Ok(rows);
        }
        let mut out = Vec::with_capacity(rows.len() / stride * keep / unit * kind.unit() as usize);
        for row in rows.chunks_exact(stride) {
            let row = &row[..keep];
            if direct {
                out.extend_from_slice(row);
                continue;
            }
            for texel in row.chunks_exact(unit) {
                let depth = layout.decode_depth(le_depth_pixel(texel));
                out.extend_from_slice(&kind.encode(depth)[..kind.unit() as usize]);
            }
        }
        Ok(out)
    }

    /// The stencil byte of each of the leftmost `columns` texels of every row; zero for a
    /// surface without one.
    pub fn read_stencil(&self, ctx: &ExecCtx, columns: u32) -> Result<Vec<u8>> {
        let (layout, _) = self.depth_parts()?;
        let rows = self.read(ctx)?;
        let unit = self.unit as usize;
        let stride = (self.row_bytes as usize).max(1);
        let keep = (columns as usize * unit).min(stride);
        let shift = layout.stencil_shift;
        Ok(rows
            .chunks_exact(stride)
            .flat_map(|row| row[..keep].chunks_exact(unit))
            .map(|texel| shift.map_or(0, |shift| (le_depth_pixel(texel) >> shift) as u8))
            .collect())
    }

    /// Write device depth rows back in the guest packing, with `stencil`'s bytes (one a texel, as
    /// [`Target::read_stencil`] gives them) or else the stencil bytes already there. `values`
    /// holds the leftmost `columns` texels of each row; the rest of a row is left alone.
    pub fn write_depth(
        &self,
        ctx: &mut ExecCtx,
        values: &[u8],
        stencil: Option<&[u8]>,
        columns: u32,
    ) -> Result<()> {
        let (layout, kind) = self.depth_parts()?;
        let stencil = stencil.filter(|_| layout.packs_stencil());
        let unit = kind.unit() as usize;
        let per_row = columns.min(self.row_bytes / self.unit.max(1));
        let want = per_row as usize * self.rows as usize * unit;
        if values.len() < want {
            return Err(Error::Gpu(format!(
                "upload: writing back {} bytes of a {want}-byte depth target",
                values.len()
            )));
        }
        if stencil.is_some_and(|bytes| bytes.len() < want / unit) {
            return Err(Error::Gpu(
                "upload: writing back too few stencil bytes".into(),
            ));
        }
        let packed = |pixel: u64, texel: usize, depth: f32| {
            let pixel = layout.with_depth(pixel, depth);
            match (stencil, layout.stencil_shift) {
                (Some(bytes), Some(shift)) => {
                    (pixel & !(0xFF << shift)) | u64::from(bytes[texel]) << shift
                }
                _ => pixel,
            }
        };
        // One translation when one mapping holds it; the stencil byte is then in `raw`.
        if let Some((cpu, mut raw)) = self.mapped(ctx)? {
            let texel = self.unit as usize;
            let runs = RowRuns::new(self.layout, self.row_bytes, per_row * self.unit);
            // `Z16` and `ZF32` are already what the device holds, bit for bit.
            let direct = !layout.packs_stencil()
                && unit == texel
                && (kind == DepthKind::Unorm16 || layout.depth_bits == 0);
            for y in 0..self.rows {
                let line = (y * per_row) as usize * unit;
                if direct {
                    runs.row(y, |at, x, take| {
                        raw[at..at + take].copy_from_slice(&values[line + x..line + x + take]);
                    });
                    continue;
                }
                runs.row(y, |at, x, take| {
                    for (i, dst) in raw[at..at + take].chunks_exact_mut(texel).enumerate() {
                        let from = line + (x / texel + i) * unit;
                        let depth = kind.decode(&values[from..from + unit]);
                        let value = if layout.packs_stencil() {
                            packed(le_depth_pixel(dst), from / unit, depth)
                        } else {
                            layout.encode_depth(depth)
                        };
                        dst.copy_from_slice(&value.to_le_bytes()[..texel]);
                    }
                });
            }
            return ctx.write_span(cpu, &raw);
        }
        for y in 0..self.rows {
            for x in 0..per_row {
                let at =
                    self.addr + u64::from(self.layout.offset(x * self.unit, y, self.row_bytes));
                let from = (y * per_row + x) as usize * unit;
                let depth = kind.decode(&values[from..from + unit]);
                let value = if layout.packs_stencil() {
                    packed(ctx.read_pixel(at, self.unit)? as u64, from / unit, depth)
                } else {
                    layout.encode_depth(depth)
                };
                ctx.write_pixel(at, self.unit, u128::from(value))?;
            }
        }
        Ok(())
    }

    /// The colour surface bound at `slot`, or `None`.
    pub fn color(engine: &Engine3D, slot: u32) -> Result<Option<Target>> {
        Target::of_render_target(engine.render_target(slot)?)
    }

    fn of_render_target(rt: Option<RenderTarget>) -> Result<Option<Target>> {
        let Some(rt) = rt else {
            return Ok(None);
        };
        let unit = rt.format.bytes_per_pixel;
        // A disabled target reads back as format 0.
        if unit == 0 {
            return Ok(None);
        }
        Ok(Some(Target {
            format: crate::gpu::pipeline::color_format(rt.format)
                .map_err(|e| Error::Gpu(format!("upload: colour target: {e}")))?,
            addr: rt.addr,
            width: rt.width,
            height: rt.height,
            layout: rt.layout,
            row_bytes: rt.width * unit,
            rows: rt.height,
            unit,
            depth: None,
        }))
    }

    /// A 2D engine surface as a colour target.
    pub fn of_surface(surface: &crate::gpu::surface::Surface) -> Result<Target> {
        let unit = surface.format.bytes_per_pixel;
        Ok(Target {
            format: crate::gpu::pipeline::color_format(surface.format)
                .map_err(|e| Error::Gpu(format!("upload: 2D surface: {e}")))?,
            addr: surface.addr,
            width: surface.width,
            height: surface.height,
            layout: surface.layout,
            row_bytes: surface.width * unit,
            rows: surface.height,
            unit,
            depth: None,
        })
    }

    pub fn depth_surface(engine: &Engine3D) -> Result<Option<Target>> {
        let Some(dt) = engine.depth_target()? else {
            return Ok(None);
        };
        Ok(Some(Target {
            format: crate::gpu::pipeline::depth_format(dt.format)
                .map_err(|e| Error::Gpu(format!("upload: depth target: {e}")))?,
            addr: dt.addr,
            width: dt.width,
            height: dt.height,
            layout: dt.layout,
            row_bytes: dt.width * dt.format.bytes,
            rows: dt.height,
            unit: dt.format.bytes,
            depth: Some(dt.format),
        }))
    }

    fn depth_parts(&self) -> Result<(DepthLayout, DepthKind)> {
        let layout = self
            .depth
            .ok_or_else(|| Error::Gpu("upload: a colour target has no depth packing".into()))?;
        Ok((layout, DepthKind::of(layout)))
    }
}

/// A device depth format: `Z16` stays `depth16unorm`, everything else is
/// `depth32float` (lossless for 24-bit depth). WebGPU copies cannot write `depth32float`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DepthKind {
    Unorm16,
    Float32,
}

impl DepthKind {
    pub fn unit(self) -> u32 {
        match self {
            DepthKind::Unorm16 => 2,
            DepthKind::Float32 => 4,
        }
    }

    pub fn of(layout: DepthLayout) -> DepthKind {
        match (layout.bytes, layout.depth_bits, layout.stencil_shift) {
            (2, 16, None) => DepthKind::Unorm16,
            _ => DepthKind::Float32,
        }
    }

    /// `depth` in `0.0..=1.0` as device texel bytes.
    fn encode(self, depth: f32) -> [u8; 4] {
        match self {
            DepthKind::Unorm16 => {
                let stored = (f64::from(depth.clamp(0.0, 1.0)) * 65535.0 + 0.5) as u16;
                let [a, b] = stored.to_le_bytes();
                [a, b, 0, 0]
            }
            DepthKind::Float32 => depth.to_le_bytes(),
        }
    }

    fn decode(self, bytes: &[u8]) -> f32 {
        match self {
            DepthKind::Unorm16 => f32::from(u16::from_le_bytes([bytes[0], bytes[1]])) / 65535.0,
            DepthKind::Float32 => f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Targets {
    /// Colour target 0, or `None` for a depth-only pass.
    pub color: Option<Target>,
    pub depth: Option<Target>,
}

impl Targets {
    pub fn of(engine: &Engine3D) -> Result<Targets> {
        Ok(Targets {
            color: Target::of_render_target(engine.draw_target(engine.render_target_slot(0))?)?,
            depth: Target::depth_surface(engine)?,
        })
    }

    /// The surfaces colour outputs 1 onward land in, resolved as [`Targets::color`] is; `None`
    /// where an output's slot has nothing bound.
    pub fn extra_colors(engine: &Engine3D) -> Result<Vec<Option<Target>>> {
        (1..engine.color_outputs())
            .map(|output| {
                Target::of_render_target(engine.draw_target(engine.render_target_slot(output))?)
            })
            .collect()
    }

    /// Bytes of both surfaces: the per-frame round-trip cost.
    pub fn len(&self) -> u64 {
        self.color.map_or(0, |t| t.len()) + self.depth.map_or(0, |t| t.len())
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Where a stage finds its texture handles and the descriptors they index.
#[derive(Clone, Copy)]
pub struct TexturePools<'a> {
    pub stage: ShaderStage,
    pub tex_cb_index: u8,
    pub header_pool: u64,
    pub sampler_pool: u64,
    /// A constant bank's address and size, if bound.
    pub bank: &'a dyn Fn(u8) -> Option<(u64, u32)>,
}

impl TexturePools<'_> {
    /// The constant word at `(bank, offset)`.
    fn word(&self, ctx: &ExecCtx, (bank, offset): (u8, u16)) -> Result<u32> {
        let stage = self.stage;
        let (addr, size) = (self.bank)(bank).ok_or_else(|| {
            Error::Gpu(format!(
                "upload: {stage:?}'s texture bank {bank} is not bound"
            ))
        })?;
        let offset = u32::from(offset);
        if offset + 4 > size {
            return Err(Error::Gpu(format!(
                "upload: texture handle at c{bank}[{offset:#x}] is past the bound buffer's {size:#x}"
            )));
        }
        ctx.read_u32(addr + u64::from(offset))
    }

    /// The bindless handle `slot` names.
    fn handle(&self, ctx: &ExecCtx, slot: TextureSlot) -> Result<u32> {
        let (first, second) = slot.handle_words(self.tex_cb_index);
        let mut handle = self.word(ctx, first)?;
        if let Some(word) = second {
            handle |= self.word(ctx, word)?;
        }
        Ok(handle)
    }
}

/// Each slot's texture, read once.
pub fn read_textures(
    pools: TexturePools<'_>,
    ctx: &ExecCtx,
    slots: &[TextureSlot],
    cached: &mut dyn FnMut(&TextureKey) -> Cached,
) -> Result<Vec<TextureUpload>> {
    let mut textures: Vec<TextureUpload> = Vec::new();
    for &slot in slots {
        if !textures.iter().any(|t| t.slot == slot) {
            textures.push(read_texture(pools, ctx, slot, cached)?);
        }
    }
    Ok(textures)
}

/// How many mip levels the texture `slot` names has; one for a null image.
pub fn texture_levels(pools: TexturePools<'_>, ctx: &ExecCtx, slot: TextureSlot) -> Result<u32> {
    let handle = pools.handle(ctx, slot)?;
    let at = pools.header_pool + u64::from(texture::image_id(handle)) * 32;
    Ok(texture::read_bound_image(ctx, at)?.map_or(1, |image| image.levels.max(1)))
}

/// The surfaces a `sust` to `slot` writes, one per layer, or none for a null image.
pub fn image_targets(
    pools: TexturePools<'_>,
    ctx: &ExecCtx,
    slot: TextureSlot,
) -> Result<Vec<Target>> {
    let handle = pools.handle(ctx, slot)?;
    let at = pools.header_pool + u64::from(texture::image_id(handle)) * 32;
    let Some(image) = texture::read_bound_image(ctx, at)? else {
        return Ok(Vec::new());
    };
    let TexelKind::Plain(format) = image.kind else {
        return Err(Error::Gpu(format!(
            "upload: a surface store to a {:?} image",
            image.kind
        )));
    };
    if image.block_depth_gobs > 1 {
        return Err(Error::Gpu(format!(
            "upload: a 2D surface store to a volume of {} GOBs of depth",
            image.block_depth_gobs
        )));
    }
    let unit = format.bytes_per_pixel;
    let format = crate::gpu::pipeline::color_format(format)
        .map_err(|e| Error::Gpu(format!("upload: stored image: {e}")))?;
    Ok((0..image.layers.max(1))
        .map(|layer| Target {
            format,
            addr: image.addr + u64::from(layer) * u64::from(image.layer_stride),
            width: image.width,
            height: image.height,
            layout: image.layout,
            row_bytes: image.width * unit,
            rows: image.height,
            unit,
            depth: None,
        })
        .collect())
}

/// One GOB, the block-linear unit rows are padded to.
const GOB_BYTES: u64 = 512;

/// A texture's slot and handle, with the TIC and TSC words its handle names: all
/// [`describe_texture`] reads.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct DescriptorKey {
    slot: TextureSlot,
    handle: u32,
    tic: [u64; 4],
    tsc: [u64; 2],
}

/// Entries [`DESCRIBED`] holds before it starts over.
const DESCRIBED_ENTRIES: usize = 4096;

thread_local! {
    /// Each texture as its descriptors decode, without its texels: draws bind the same few
    /// textures over and over, and decoding them was a tenth of a draw.
    static DESCRIBED: std::cell::RefCell<crate::IdMap<DescriptorKey, TextureUpload>> =
        std::cell::RefCell::default();
}

/// The words of the descriptor at `at`; `None` where they are not all mapped.
fn descriptor_words<const N: usize>(ctx: &ExecCtx, at: u64) -> Option<[u64; N]> {
    let mut words = [0; N];
    for (i, word) in words.iter_mut().enumerate() {
        *word = ctx.read_u64(at + i as u64 * 8).ok()?;
    }
    Some(words)
}

/// Resolve a texture slot and copy it out. A `texs` immediate indexes the
/// `TexCbIndex` constant bank for a bindless handle into the TIC/TSC pools.
fn read_texture(
    pools: TexturePools<'_>,
    ctx: &ExecCtx,
    slot: TextureSlot,
    cached: &mut dyn FnMut(&TextureKey) -> Cached,
) -> Result<TextureUpload> {
    let handle = pools.handle(ctx, slot)?;
    // Dumping and tracing a texture happen as it is decoded, so those decode it every time.
    let memo = !crate::dump::wants(crate::dump::Artefact::Texture) && !texture::trace_textures();
    let tic_at = pools.header_pool + u64::from(texture::image_id(handle)) * 32;
    let tsc_at = pools.sampler_pool + u64::from(texture::sampler_id(handle)) * 32;
    let key = match (descriptor_words(ctx, tic_at), descriptor_words(ctx, tsc_at)) {
        (Some(tic), Some(tsc)) if memo => Some(DescriptorKey {
            slot,
            handle,
            tic,
            tsc,
        }),
        _ => None,
    };
    let found = key.and_then(|key| DESCRIBED.with(|memo| memo.borrow().get(&key).cloned()));
    let mut upload = match found {
        Some(upload) => upload,
        None => {
            let upload = describe_texture(pools, ctx, slot, handle)?;
            if let Some(key) = key {
                DESCRIBED.with(|memo| {
                    let mut memo = memo.borrow_mut();
                    if memo.len() >= DESCRIBED_ENTRIES {
                        memo.clear();
                    }
                    memo.insert(key, upload.clone());
                });
            }
            upload
        }
    };
    upload.stage = pools.stage;
    if let Texels::Unread(levels) = &upload.texels {
        upload.texels = match cached(&upload.key) {
            Cached::Bytes(bytes) => Texels::Read(bytes),
            Cached::Defer => Texels::Unread(levels.clone()),
            Cached::Read => Texels::Read(read_levels(ctx, levels)?),
        };
    }
    Ok(upload)
}

/// The texture `handle` names, with its texels left [`Texels::Unread`]; a null image's are read.
fn describe_texture(
    pools: TexturePools<'_>,
    ctx: &ExecCtx,
    slot: TextureSlot,
    handle: u32,
) -> Result<TextureUpload> {
    let stage = pools.stage;
    let Some(descriptors) =
        texture::read_descriptors(ctx, pools.header_pool, pools.sampler_pool, handle)?
    else {
        let sampler = texture::read_sampler(
            ctx,
            pools.sampler_pool + u64::from(texture::sampler_id(handle)) * 32,
        )?;
        return Ok(null_texture(stage, slot, handle, sampler));
    };
    let (image, shrink) = match slot {
        TextureSlot::Level { level, .. } => {
            let level = u32::from(level);
            // Past the chain a fetch reads zero, as a null image does.
            if level >= descriptors.texture.levels {
                return Ok(null_texture(stage, slot, handle, descriptors.sampler));
            }
            let image = descriptors.texture.level(level).ok_or_else(|| {
                Error::Gpu(format!(
                    "upload: level {level} of a pitch or volume image, whose smaller levels are \
                     not addressed"
                ))
            })?;
            (image, 0)
        }
        _ => fitting_level(&descriptors.texture)?,
    };
    let copy = image_copy(&image)?;
    let (format, row_bytes, rows) = copy.shape(&image);
    let source_row_bytes = copy.source_row_bytes(row_bytes);
    let layers = image.layers.max(1);
    let chain = mip_chain(&image, &descriptors.sampler, slot, shrink)?;
    let key = TextureKey {
        addr: image.addr,
        width: image.width,
        height: image.height,
        layers,
        layer_stride: image.layer_stride,
        row_bytes: source_row_bytes,
        rows,
        block_depth_gobs: image.block_depth_gobs,
        layout: image.layout,
        format,
        srgb: image.srgb,
        levels: 1 + chain.len() as u32,
    };
    let reach = |level: &Texture| level_reach(copy, image.addr, level);
    let source_len = chain.iter().map(reach).fold(reach(&image), u64::max);

    let mips: Vec<MipShape> = chain
        .iter()
        .map(|level| {
            let (_, row_bytes, rows) = copy.shape(level);
            MipShape {
                width: level.width,
                height: level.height,
                row_bytes,
                rows,
            }
        })
        .collect();
    let levels: Vec<Texture> = std::iter::once(image).chain(chain).collect();
    let texels = Texels::Unread(levels);
    Ok(TextureUpload {
        stage,
        slot,
        handle,
        format,
        width: image.width,
        height: image.height,
        layers,
        row_bytes,
        rows,
        texels,
        mips,
        key,
        source_len,
        swizzle: image.swizzle,
        sampler: descriptors.sampler,
        shrink,
        raw: matches!(copy, Copy::Raw { .. }),
    })
}

/// The levels after `image`'s base that its sampler reads, when it reads any and they fit
/// [`MAX_UPLOAD`] with it.
fn mip_chain(
    image: &Texture,
    sampler: &Sampler,
    slot: TextureSlot,
    shrink: u32,
) -> Result<Vec<Texture>> {
    let mipped = sampler.lod.filter != MipFilter::None
        && shrink == 0
        && !matches!(slot, TextureSlot::Level { .. })
        && !matches!(image.kind, TexelKind::Depth(_))
        && !image.kind.is_integer();
    if !mipped {
        return Ok(Vec::new());
    }
    let mut total = upload_bytes(image)?;
    let mut chain = Vec::new();
    for level in 1..image.levels {
        let Some(smaller) = image.level(level) else {
            break;
        };
        total += upload_bytes(&smaller)?;
        if total > MAX_UPLOAD {
            return Ok(Vec::new());
        }
        chain.push(smaller);
    }
    Ok(chain)
}

/// [`read_image`] of each level, back to back, all in the base's units: a level smaller than
/// a block stays a whole block, as the device's mip chain holds it.
fn read_levels(ctx: &ExecCtx, levels: &[Texture]) -> Result<std::sync::Arc<[u8]>> {
    let Some(base) = levels.first() else {
        return Ok(std::sync::Arc::from(Vec::new()));
    };
    let copy = image_copy(base)?;
    let mut bytes = Vec::new();
    for level in levels {
        bytes.extend(read_image(ctx, level, copy)?);
    }
    Ok(std::sync::Arc::from(bytes))
}

/// Every layer of `image` as linear rows, back to back, in `copy`'s units.
fn read_image(ctx: &ExecCtx, image: &Texture, copy: Copy) -> Result<Vec<u8>> {
    let (_, row_bytes, rows) = copy.shape(image);
    let source_row_bytes = copy.source_row_bytes(row_bytes);
    let layers = image.layers.max(1);
    let total = u64::from(row_bytes) * u64::from(rows) * u64::from(layers);
    let mut bytes = Vec::with_capacity(total as usize);
    for layer in 0..layers {
        // A volume's slices interleave inside a block, so read through `Texture::texel`.
        if image.block_depth_gobs > 1 {
            let (unit, keep) = match copy {
                Copy::Raw { unit } => (unit, unit),
                Copy::FloatDepth => (8, 4),
                Copy::Expand565 | Copy::Decode { .. } => {
                    return Err(Error::Gpu(
                        "upload: a compressed 3D image is not decoded".into(),
                    ))
                }
            };
            for y in 0..rows {
                for x in 0..source_row_bytes / unit {
                    let at = crate::gpu::surface::block_linear_volume_offset(
                        x * unit,
                        y,
                        layer,
                        source_row_bytes,
                        rows,
                        match image.layout {
                            Layout::BlockLinear {
                                block_height_gobs, ..
                            } => block_height_gobs,
                            Layout::Pitch { .. } => 1,
                        },
                        image.block_depth_gobs,
                    );
                    let word = ctx.read_pixel(image.addr + u64::from(at), unit)?;
                    bytes.extend_from_slice(&word.to_le_bytes()[..keep as usize]);
                }
            }
            continue;
        }
        let base = image.addr + u64::from(layer) * u64::from(image.layer_stride);
        match copy {
            Copy::Raw { unit } => {
                deswizzle(ctx, base, image.layout, row_bytes, rows, unit, &mut bytes)?
            }
            Copy::FloatDepth => {
                let mut texels = Vec::with_capacity(source_row_bytes as usize * rows as usize);
                deswizzle(
                    ctx,
                    base,
                    image.layout,
                    source_row_bytes,
                    rows,
                    8,
                    &mut texels,
                )?;
                for texel in texels.as_chunks::<8>().0 {
                    bytes.extend_from_slice(&texel[..4]);
                }
            }
            Copy::Expand565 => {
                let mut texels = Vec::with_capacity(source_row_bytes as usize * rows as usize);
                deswizzle(
                    ctx,
                    base,
                    image.layout,
                    source_row_bytes,
                    rows,
                    2,
                    &mut texels,
                )?;
                for texel in texels.as_chunks::<2>().0 {
                    let packed = u16::from_le_bytes(*texel);
                    let expand = |value: u16, bits: u32| {
                        let max = (1u32 << bits) - 1;
                        ((u32::from(value) * 255 + max / 2) / max) as u8
                    };
                    bytes.extend_from_slice(&[
                        expand(packed >> 11, 5),
                        expand((packed >> 5) & 0x3f, 6),
                        expand(packed & 0x1f, 5),
                        255,
                    ]);
                }
            }
            Copy::Decode { codec } => decode_blocks(ctx, image, base, codec, &mut bytes)?,
        }
    }
    Ok(bytes)
}

/// The image's bytes once copied out, as many as the device texture takes.
fn upload_bytes(image: &Texture) -> Result<u64> {
    let (_, row_bytes, rows) = image_copy(image)?.shape(image);
    Ok(u64::from(row_bytes) * u64::from(rows) * u64::from(image.layers.max(1)))
}

/// The image, or its largest mip level under [`MAX_UPLOAD`] and how many levels that drops.
fn fitting_level(image: &Texture) -> Result<(Texture, u32)> {
    let total = upload_bytes(image)?;
    if total <= MAX_UPLOAD {
        return Ok((*image, 0));
    }
    for level in 1..image.levels {
        let Some(smaller) = image.level(level) else {
            break;
        };
        if upload_bytes(&smaller)? <= MAX_UPLOAD {
            return Ok((smaller, level));
        }
    }
    let (format, row_bytes, rows) = image_copy(image)?.shape(image);
    Err(Error::Gpu(format!(
        "upload: texture {}x{} is {total} bytes, past the {MAX_UPLOAD}-byte cap \
         ({} {format:?} layers of {row_bytes}x{rows} bytes, {} levels)",
        image.width,
        image.height,
        image.layers.max(1),
        image.levels
    )))
}

impl TextureUpload {
    /// The texels, unless [`Cached::Defer`] left them in guest memory.
    pub fn bytes(&self) -> Option<&std::sync::Arc<[u8]>> {
        match &self.texels {
            Texels::Read(bytes) => Some(bytes),
            Texels::Unread(_) => None,
        }
    }

    /// The texels, read from guest memory now if they were left there.
    pub fn read_texels(&self, ctx: &ExecCtx) -> Result<std::sync::Arc<[u8]>> {
        match &self.texels {
            Texels::Read(bytes) => Ok(bytes.clone()),
            Texels::Unread(levels) => read_levels(ctx, levels),
        }
    }

    /// How many bytes [`TextureUpload::read_texels`] gives, without reading them.
    pub fn texel_len(&self) -> Result<usize> {
        let levels = match &self.texels {
            Texels::Read(bytes) => return Ok(bytes.len()),
            Texels::Unread(levels) => levels,
        };
        let Some(base) = levels.first() else {
            return Ok(0);
        };
        let copy = image_copy(base)?;
        Ok(levels
            .iter()
            .map(|level| {
                let (_, row_bytes, rows) = copy.shape(level);
                row_bytes as usize * rows as usize * level.layers.max(1) as usize
            })
            .sum())
    }

    /// Whether this stands in for a null image.
    pub fn is_null(&self) -> bool {
        self.key.addr == 0
    }

    /// A null image's stand-in as `layers` layers of one transparent texel, for a view that
    /// takes several, such as a cube.
    pub fn null_layers(&self, layers: u32) -> TextureUpload {
        let mut upload = null_texture(self.stage, self.slot, self.handle, self.sampler);
        upload.layers = layers;
        upload.key.layers = layers;
        upload.key.layer_stride = 4;
        upload.texels = Texels::Read(std::sync::Arc::from(vec![0u8; 4 * layers as usize]));
        upload
    }
}

/// One transparent texel: what every read of a null image answers.
fn null_texture(
    stage: ShaderStage,
    slot: TextureSlot,
    handle: u32,
    sampler: Sampler,
) -> TextureUpload {
    let format = Format::Rgba8Unorm;
    TextureUpload {
        stage,
        slot,
        handle,
        format,
        width: 1,
        height: 1,
        layers: 1,
        row_bytes: 4,
        rows: 1,
        texels: Texels::Read(std::sync::Arc::from([0u8; 4])),
        key: TextureKey {
            addr: 0,
            width: 1,
            height: 1,
            layers: 1,
            layer_stride: 0,
            row_bytes: 4,
            rows: 1,
            block_depth_gobs: 1,
            layout: Layout::Pitch { pitch: 4 },
            format,
            srgb: false,
            levels: 1,
        },
        mips: Vec::new(),
        source_len: 0,
        swizzle: [
            SwizzleSource::R,
            SwizzleSource::G,
            SwizzleSource::B,
            SwizzleSource::A,
        ],
        sampler,
        shrink: 0,
        raw: true,
    }
}

#[derive(Debug, Clone, Copy)]
enum Copy {
    /// Deswizzled in the surface's own units, BC codecs staying compressed.
    Raw { unit: u32 },
    /// Decoded to `Rgba8Unorm`, for codecs WebGPU cannot name.
    Decode { codec: Codec },
    /// 16-bit 565, which WebGPU cannot name, expanded to `Rgba8Unorm`.
    Expand565,
    /// `ZF32_X24S8`'s depth, the low half of each 8-byte texel, as `R32Float`.
    FloatDepth,
}

impl Copy {
    /// Bytes per row in guest memory, which differs from the copy's own rows where it narrows texels.
    fn source_row_bytes(self, row_bytes: u32) -> u32 {
        match self {
            Copy::FloatDepth => row_bytes * 2,
            Copy::Expand565 => row_bytes / 2,
            Copy::Raw { .. } | Copy::Decode { .. } => row_bytes,
        }
    }

    fn shape(self, image: &Texture) -> (Format, u32, u32) {
        match self {
            Copy::Raw { unit } => match image.kind {
                TexelKind::Plain(plain) => (
                    plain_format(plain, image.srgb),
                    image.width * unit,
                    image.height,
                ),
                TexelKind::Block(codec) => {
                    let (block_w, block_h) = codec.block_size();
                    (
                        block_format(codec, image.srgb),
                        image.width.div_ceil(block_w) * unit,
                        image.height.div_ceil(block_h),
                    )
                }
                // The words as they are; the device converts them. See `Widen::PackedDepth`.
                TexelKind::Depth(DepthTexel::S8D24Uint) => {
                    (Format::PackedDepth, image.width * unit, image.height)
                }
                TexelKind::Depth(DepthTexel::F32X24S8) => {
                    unreachable!("a float depth texel is copied as FloatDepth")
                }
            },
            Copy::Decode { .. } => {
                let format = if image.srgb {
                    Format::Rgba8UnormSrgb
                } else {
                    Format::Rgba8Unorm
                };
                (format, image.width * 4, image.height)
            }
            Copy::FloatDepth => (Format::R32Float, image.width * 4, image.height),
            Copy::Expand565 => (Format::Rgba8Unorm, image.width * 4, image.height),
        }
    }
}

/// How far past `base` reading `level` reaches: its last row's last byte plus a GOB, or its
/// dense size, whichever is larger.
fn level_reach(copy: Copy, base: u64, level: &Texture) -> u64 {
    let (_, row_bytes, rows) = copy.shape(level);
    let source_row_bytes = copy.source_row_bytes(row_bytes);
    let layers = level.layers.max(1);
    let dense = u64::from(source_row_bytes) * u64::from(rows) * u64::from(layers);
    let last = u64::from(level.layout.offset(
        source_row_bytes.saturating_sub(1),
        rows.saturating_sub(1),
        source_row_bytes,
    ));
    let strided =
        last + GOB_BYTES + u64::from(level.layer_stride) * u64::from(layers.saturating_sub(1));
    level.addr - base + dense.max(strided)
}

/// The GPU range `image` and every level of its chain can be read from. A pitch image ends at
/// its last row's last byte, so the next one can start right after it.
pub fn image_span(image: &Texture) -> Result<std::ops::Range<u64>> {
    let copy = image_copy(image)?;
    if let crate::gpu::surface::Layout::Pitch { .. } = image.layout {
        let (_, row_bytes, rows) = copy.shape(image);
        let source_row_bytes = copy.source_row_bytes(row_bytes);
        let last = u64::from(image.layout.offset(
            source_row_bytes.saturating_sub(1),
            rows.saturating_sub(1),
            source_row_bytes,
        ));
        let layers = u64::from(image.layers.max(1) - 1);
        return Ok(image.addr..image.addr + last + 1 + u64::from(image.layer_stride) * layers);
    }
    let reach = (1..image.levels)
        .filter_map(|level| image.level(level))
        .map(|level| level_reach(copy, image.addr, &level))
        .fold(level_reach(copy, image.addr, image), u64::max);
    Ok(image.addr..image.addr + reach)
}

fn image_copy(image: &Texture) -> Result<Copy> {
    Ok(match image.kind {
        TexelKind::Plain(plain) if plain.raw == 0xE8 => Copy::Expand565,
        TexelKind::Plain(plain) => {
            crate::gpu::pipeline::color_format(plain)
                .map_err(|e| Error::Gpu(format!("upload: texture format: {e}")))?;
            Copy::Raw {
                unit: plain.bytes_per_pixel,
            }
        }
        TexelKind::Depth(DepthTexel::F32X24S8) => Copy::FloatDepth,
        TexelKind::Depth(DepthTexel::S8D24Uint) => Copy::Raw { unit: 4 },
        // Desktop browsers lack `texture-compression-astc`, so ASTC is decoded.
        TexelKind::Block(codec @ Codec::Astc { .. }) => Copy::Decode { codec },
        TexelKind::Block(codec) => {
            let (block_w, block_h) = codec.block_size();
            // WebGPU needs whole blocks; partial ones (the Home Menu's 1x1 BC4/BC5) are decoded.
            if image.width.is_multiple_of(block_w) && image.height.is_multiple_of(block_h) {
                Copy::Raw {
                    unit: codec.bytes_per_block(),
                }
            } else {
                Copy::Decode { codec }
            }
        }
    })
}

/// `srgb` is the TIC's flag. Infallible: [`image_copy`] refused unnamed formats.
fn plain_format(plain: ColorFormat, srgb: bool) -> Format {
    let format = crate::gpu::pipeline::color_format(plain).unwrap_or(Format::Rgba8Unorm);
    match (format, srgb) {
        (Format::Rgba8Unorm, true) => Format::Rgba8UnormSrgb,
        (Format::Bgra8Unorm, true) => Format::Bgra8UnormSrgb,
        (format, _) => format,
    }
}

/// Infallible: ASTC is decoded rather than named.
fn block_format(codec: Codec, srgb: bool) -> Format {
    match (codec, srgb) {
        (Codec::Bc1, false) => Format::Bc1RgbaUnorm,
        (Codec::Bc1, true) => Format::Bc1RgbaUnormSrgb,
        (Codec::Bc2, false) => Format::Bc2RgbaUnorm,
        (Codec::Bc2, true) => Format::Bc2RgbaUnormSrgb,
        (Codec::Bc3, false) => Format::Bc3RgbaUnorm,
        (Codec::Bc3, true) => Format::Bc3RgbaUnormSrgb,
        (Codec::Bc4Unorm, _) => Format::Bc4RUnorm,
        (Codec::Bc4Snorm, _) => Format::Bc4RSnorm,
        (Codec::Bc5Unorm, _) => Format::Bc5RgUnorm,
        (Codec::Bc5Snorm, _) => Format::Bc5RgSnorm,
        (Codec::Bc6hUf16, _) => Format::Bc6hRgbUfloat,
        (Codec::Bc6hSf16, _) => Format::Bc6hRgbFloat,
        (Codec::Bc7, false) => Format::Bc7RgbaUnorm,
        (Codec::Bc7, true) => Format::Bc7RgbaUnormSrgb,
        (Codec::Astc { .. }, true) => Format::Rgba8UnormSrgb,
        (Codec::Astc { .. }, false) => Format::Rgba8Unorm,
    }
}

/// Decode a compressed surface to `Rgba8Unorm`, keeping its sRGB encoding.
fn decode_blocks(
    ctx: &ExecCtx,
    image: &Texture,
    base: u64,
    codec: Codec,
    out: &mut Vec<u8>,
) -> Result<()> {
    let (block_w, block_h) = codec.block_size();
    let bytes = codec.bytes_per_block();
    let blocks_wide = image.width.div_ceil(block_w);
    let width_bytes = match image.layout {
        Layout::Pitch { pitch } => pitch,
        Layout::BlockLinear { .. } => blocks_wide * bytes,
    };
    // A row of blocks at a time, into buffers reused across blocks.
    let mut strip: Vec<[f32; 4]> = vec![[0.0; 4]; (blocks_wide * block_w * block_h) as usize];
    let mut block = [[0.0f32; 4]; crate::gpu::bcn::MAX_TEXELS];
    for block_y in 0..image.height.div_ceil(block_h) {
        for block_x in 0..blocks_wide {
            let at = base + u64::from(image.layout.offset(block_x * bytes, block_y, width_bytes));
            let raw = ctx.read_pixel(at, bytes)?.to_le_bytes();
            crate::gpu::bcn::decode_into(codec, &raw[..bytes as usize], &mut block)?;
            for y in 0..block_h {
                for x in 0..block_w {
                    let into = (y * blocks_wide * block_w + block_x * block_w + x) as usize;
                    strip[into] = block[(y * block_w + x) as usize];
                }
            }
        }
        for y in 0..block_h {
            if block_y * block_h + y >= image.height {
                break;
            }
            for x in 0..image.width {
                let texel = strip[(y * blocks_wide * block_w + x) as usize];
                for channel in texel {
                    out.push((channel.clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
                }
            }
        }
    }
    Ok(())
}

/// Walk a swizzled surface once and write it out as rows of `unit`s
/// (a texel, or a whole block when compressed).
fn deswizzle(
    ctx: &ExecCtx,
    base: u64,
    layout: Layout,
    row_bytes: u32,
    rows: u32,
    unit: u32,
    out: &mut Vec<u8>,
) -> Result<()> {
    if unit == 0 {
        return Err(Error::Gpu(
            "upload: a texture with no bytes per texel".into(),
        ));
    }
    let per_row = row_bytes / unit;
    // One translation when one mapping holds the surface. See [`ExecCtx::span`].
    let swizzled = u64::from(layout.layer_stride(row_bytes, rows));
    if let Some(cpu) = ctx.span(base, swizzled) {
        let mut raw = vec![0u8; swizzled as usize];
        ctx.read_span(cpu, &mut raw)?;
        let runs = RowRuns::new(layout, row_bytes, per_row * unit);
        out.reserve((per_row * unit * rows) as usize);
        for y in 0..rows {
            runs.row(y, |at, _, take| out.extend_from_slice(&raw[at..at + take]));
        }
        return Ok(());
    }
    for y in 0..rows {
        for x in 0..per_row {
            let at = base + u64::from(layout.offset(x * unit, y, row_bytes));
            let value = ctx.read_pixel(at, unit)?;
            out.extend_from_slice(&value.to_le_bytes()[..unit as usize]);
        }
    }
    Ok(())
}

/// Read a draw's indices, widening the 8-bit form WebGPU does not have.
fn read_indices(
    ctx: &ExecCtx,
    base: u64,
    first: u32,
    count: u32,
    format: u32,
) -> Result<IndexUpload> {
    let (width, out_format) = match format {
        0 => (1u64, IndexFormat::Uint16),
        1 => (2, IndexFormat::Uint16),
        2 => (4, IndexFormat::Uint32),
        other => return Err(Error::Gpu(format!("upload: unknown index format {other}"))),
    };
    let out_width = if out_format == IndexFormat::Uint16 {
        2
    } else {
        4
    };
    if u64::from(count) * out_width > MAX_UPLOAD {
        return Err(Error::Gpu(format!(
            "upload: {count} indices is past the {MAX_UPLOAD}-byte cap"
        )));
    }

    // Read as one range: an address translation per index was most of a draw's upload time.
    let read = read_range(
        ctx,
        base + u64::from(first) * width,
        u64::from(count) * width,
        "index array",
    )?;
    let mut bytes = Vec::with_capacity(count as usize * out_width as usize);
    let mut lowest = u32::MAX;
    let mut highest = 0u32;
    for index in read.chunks_exact(width as usize) {
        let value = match *index {
            [a] => u32::from(a),
            [a, b] => u32::from(u16::from_le_bytes([a, b])),
            [a, b, c, d] => u32::from_le_bytes([a, b, c, d]),
            _ => unreachable!("index widths are 1, 2 and 4"),
        };
        lowest = lowest.min(value);
        highest = highest.max(value);
        match out_format {
            IndexFormat::Uint16 => bytes.extend_from_slice(&(value as u16).to_le_bytes()),
            IndexFormat::Uint32 => bytes.extend_from_slice(&value.to_le_bytes()),
        }
    }
    if count == 0 {
        lowest = 0;
    }
    Ok(IndexUpload {
        format: out_format,
        bytes,
        lowest,
        highest,
    })
}

/// `len` bytes from a GPU virtual address, one mapping at a time.
fn read_range(ctx: &ExecCtx, gpu_va: u64, len: u64, what: &str) -> Result<Vec<u8>> {
    if len > MAX_UPLOAD {
        return Err(Error::Gpu(format!(
            "upload: {what} at {gpu_va:#x} is {len} bytes, past the {MAX_UPLOAD}-byte cap"
        )));
    }
    let mut out = vec![0; len as usize];
    let mut at = 0;
    while at < out.len() {
        let va = gpu_va + at as u64;
        let Some((_, left)) = ctx.vmm.translate(va) else {
            return Err(match ctx.vmm.unmapped(va) {
                Error::Gpu(why) => Error::Gpu(format!("{what}: {why}")),
                other => other,
            });
        };
        let end = out
            .len()
            .min(at.saturating_add(usize::try_from(left).unwrap_or(usize::MAX)));
        ctx.vmm.read_into(ctx.mem, va, &mut out[at..end])?;
        at = end;
    }
    Ok(out)
}

/// A constant bank's bytes, with unmapped and lent-out pages read as zero. A bank is bound at
/// its full size while only what its shaders read need be mapped, so the tail can run past it.
fn read_constant_bank(ctx: &ExecCtx, gpu_va: u64, len: u64) -> Result<Vec<u8>> {
    const PAGE: u64 = 0x1000;
    if len > MAX_UPLOAD {
        return Err(Error::Gpu(format!(
            "upload: constant bank at {gpu_va:#x} is {len} bytes, past the {MAX_UPLOAD}-byte cap"
        )));
    }
    let mut out = vec![0; len as usize];
    let mut at = 0;
    while at < len {
        let va = gpu_va + at;
        let end = len.min((va | (PAGE - 1)) + 1 - gpu_va);
        if let Some((cpu, _)) = ctx.vmm.translate(va) {
            if !ctx.mem.lent_out(cpu, cpu + (end - at)) {
                ctx.vmm
                    .read_into(ctx.mem, va, &mut out[at as usize..end as usize])?;
            }
        }
        at = end;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::vmm::AddressSpace;
    use crate::gpu::{GpuStats, Host1x};
    use crate::mem::Memory;
    #[test]
    fn texels_left_in_guest_memory_are_read_with_their_mip_levels() {
        use crate::gpu::testing::{self as harness, Harness as Engine};
        let mut h = Engine::new();
        h.bindless_mip_texture(2, 0, 0, 0xfff);
        let engine = &h.engine;
        let bank = |bank: u8| engine.bound_constbuf(ShaderStage::Fragment, u32::from(bank));
        let pools = || TexturePools {
            stage: ShaderStage::Fragment,
            tex_cb_index: engine.tex_cb_index(),
            header_pool: engine.tex_header_pool(),
            sampler_pool: engine.tex_sampler_pool(),
            bank: &bank,
        };
        let slot = TextureSlot::Bindless {
            bank: harness::BINDLESS_HANDLE_BANK as u8,
            offset: harness::BINDLESS_HANDLE_OFFSET as u16,
        };
        let ctx = ExecCtx {
            mem: &h.mem,
            vmm: &h.vmm,
            as_id: h.as_id,
            host1x: &mut h.host1x,
            stats: &mut h.stats,
            trace: false,
        };
        let read = read_textures(pools(), &ctx, &[slot], &mut |_| Cached::Read).unwrap();
        let left = read_textures(pools(), &ctx, &[slot], &mut |_| Cached::Defer).unwrap();
        let (read, left) = (&read[0], &left[0]);
        assert_eq!(left.mips, read.mips);
        assert_eq!(read.mips.len(), 1, "the sampler reads level 1");
        // What a deferred read keeps is what the next draw finds cached under the same key.
        assert_eq!(
            left.read_texels(&ctx).unwrap(),
            read.read_texels(&ctx).unwrap()
        );
        assert_eq!(
            left.texel_len().unwrap(),
            read.read_texels(&ctx).unwrap().len(),
            "texels left unread know their length"
        );
    }

    #[test]
    fn a_texture_read_again_follows_its_rewritten_descriptors() {
        use crate::gpu::testing::{self as harness, Harness as Engine};
        fn read(h: &mut Engine) -> TextureUpload {
            let engine = &h.engine;
            let bank = |bank: u8| engine.bound_constbuf(ShaderStage::Fragment, u32::from(bank));
            let pools = TexturePools {
                stage: ShaderStage::Fragment,
                tex_cb_index: engine.tex_cb_index(),
                header_pool: engine.tex_header_pool(),
                sampler_pool: engine.tex_sampler_pool(),
                bank: &bank,
            };
            let slot = TextureSlot::Bindless {
                bank: harness::BINDLESS_HANDLE_BANK as u8,
                offset: harness::BINDLESS_HANDLE_OFFSET as u16,
            };
            let ctx = ExecCtx {
                mem: &h.mem,
                vmm: &h.vmm,
                as_id: h.as_id,
                host1x: &mut h.host1x,
                stats: &mut h.stats,
                trace: false,
            };
            read_textures(pools, &ctx, &[slot], &mut |_| Cached::Read)
                .unwrap()
                .remove(0)
        }
        let mut h = Engine::new();
        h.bindless_mip_texture(2, 0, 0, 0xfff);
        let first = read(&mut h);
        assert_eq!(read(&mut h), first);
        assert_eq!(first.mips.len(), 1, "the sampler reads level 1");
        h.bindless_mip_texture(0, 0, 0, 0xfff);
        let rewritten = read(&mut h);
        assert!(rewritten.mips.is_empty(), "the sampler reads no levels now");
        assert_ne!(rewritten.sampler, first.sampler);
    }

    struct Harness {
        mem: Memory,
        vmm: AddressSpace,
        host1x: Host1x,
        stats: GpuStats,
        base: u64,
    }

    impl Harness {
        fn new(size: u32) -> Harness {
            let mem = Memory::new();
            mem.map_zero(0x3000_0000, u64::from(size)).unwrap();
            let mut vmm = AddressSpace::new();
            let base = vmm
                .map(0x3000_0000, size as u64, 1, 0, 0x1000, 0, 0)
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

        fn write(&mut self, offset: u64, bytes: &[u8]) {
            for (i, &byte) in bytes.iter().enumerate() {
                self.mem
                    .write_u8(0x3000_0000 + offset + i as u64, byte)
                    .unwrap();
            }
        }
    }

    #[test]
    fn an_eight_bit_index_is_widened_because_webgpu_has_no_such_format() {
        let mut h = Harness::new(0x1000);
        h.write(0, &[3, 1, 2]);
        let base = h.base;
        let indices = read_indices(&h.ctx(), base, 0, 3, 0).unwrap();
        assert_eq!(indices.format, IndexFormat::Uint16);
        assert_eq!(indices.bytes, vec![3, 0, 1, 0, 2, 0]);
    }

    #[test]
    fn the_last_vertex_reaches_only_as_far_as_its_attributes() {
        use crate::gpu::pipeline::{VertexAttribute, VertexFormat};
        let attribute = |offset, format| VertexAttribute {
            format,
            offset,
            location: 0,
            is_bgra: false,
            scaled: false,
        };
        // Two 32-byte elements using 16 bytes each reach 48 bytes.
        let buffer = VertexBuffer {
            index: 0,
            stride: 32,
            step: StepMode::Vertex,
            attributes: vec![
                attribute(0, VertexFormat::Float32x2),
                attribute(8, VertexFormat::Unorm16x4),
            ],
        };
        assert_eq!(vertex_span(2, &buffer), 32 + 16);
        assert_eq!(vertex_span(1, &buffer), 16);
        // With nothing read, the element is taken whole.
        let bare = VertexBuffer {
            attributes: Vec::new(),
            ..buffer
        };
        assert_eq!(vertex_span(2, &bare), 64);
    }

    #[test]
    fn the_index_range_is_what_bounds_a_vertex_upload() {
        // The index range bounds an indexed draw's vertex reads.
        let mut h = Harness::new(0x1000);
        h.write(0, &[9, 0, 5, 0, 7, 0]);
        let base = h.base;
        let indices = read_indices(&h.ctx(), base, 0, 3, 1).unwrap();
        assert_eq!((indices.lowest, indices.highest), (5, 9));
    }

    #[test]
    fn a_thirty_two_bit_index_is_passed_through() {
        let mut h = Harness::new(0x1000);
        h.write(0, &1u32.to_le_bytes());
        h.write(4, &0x1234_5678u32.to_le_bytes());
        let base = h.base;
        let indices = read_indices(&h.ctx(), base, 0, 2, 2).unwrap();
        assert_eq!(indices.format, IndexFormat::Uint32);
        assert_eq!(indices.lowest, 1);
        assert_eq!(indices.highest, 0x1234_5678);
    }

    #[test]
    fn the_first_index_is_an_offset_into_the_index_buffer() {
        // For an indexed draw `first` counts indices.
        let mut h = Harness::new(0x1000);
        h.write(0, &[0, 0, 0, 42, 0, 0]);
        let base = h.base;
        let indices = read_indices(&h.ctx(), base, 3, 1, 0).unwrap();
        assert_eq!((indices.lowest, indices.highest), (42, 42));
    }

    #[test]
    fn an_index_count_past_the_ceiling_is_reported_rather_than_allocated() {
        let mut h = Harness::new(0x1000);
        let base = h.base;
        assert!(read_indices(&h.ctx(), base, 0, u32::MAX, 2).is_err());
    }

    #[test]
    fn a_range_past_the_ceiling_is_reported_before_it_is_read() {
        let mut h = Harness::new(0x1000);
        let base = h.base;
        assert!(read_range(&h.ctx(), base, MAX_UPLOAD + 1, "test").is_err());
    }

    #[test]
    fn a_range_reads_the_same_bytes_however_it_is_aligned() {
        // The word and byte paths must agree.
        let mut h = Harness::new(0x1000);
        let bytes: Vec<u8> = (0..32u8).collect();
        h.write(0, &bytes);
        let base = h.base;
        let ctx = h.ctx();
        assert_eq!(read_range(&ctx, base, 32, "test").unwrap(), bytes);
        assert_eq!(
            read_range(&ctx, base + 1, 30, "test").unwrap(),
            bytes[1..31]
        );
        assert_eq!(read_range(&ctx, base + 3, 5, "test").unwrap(), bytes[3..8]);
        assert_eq!(read_range(&ctx, base, 0, "test").unwrap(), Vec::<u8>::new());
    }

    #[test]
    fn a_constant_bank_past_its_mapping_reads_zero_there() {
        let mut h = Harness::new(0x1000);
        let bytes: Vec<u8> = (1..=16u8).collect();
        h.write(0xff0, &bytes);
        let base = h.base;
        let read = read_constant_bank(&h.ctx(), base + 0xff0, 0x20).unwrap();
        assert_eq!(read[..16], bytes[..], "the mapped part");
        assert_eq!(read[16..], [0; 16], "past the mapping");
    }

    #[test]
    fn a_constant_bank_over_a_lent_out_page_reads_zero_there() {
        let mut h = Harness::new(0x2000);
        let bytes: Vec<u8> = (1..=16u8).collect();
        h.write(0xff0, &bytes);
        h.mem.revoke(0x3000_1000, 0x3000_2000);
        let base = h.base;
        let read = read_constant_bank(&h.ctx(), base + 0xff0, 0x20).unwrap();
        assert_eq!(read[..16], bytes[..], "the guest's part");
        assert_eq!(read[16..], [0; 16], "the lent-out page");
    }

    /// Past the cap, the largest level under it stands in; without one the image is refused.
    #[test]
    fn an_array_past_the_cap_uploads_its_largest_level_under_it() {
        let rgba8 = TexelKind::Plain(ColorFormat::from_raw(0xD5).unwrap());
        let array = |levels| Texture {
            layout: Layout::BlockLinear {
                block_height_gobs: 16,
                block_depth_gobs: 1,
            },
            layers: 8,
            layer_stride: 4096 * 4096 * 4 * 2,
            levels,
            ..image(rgba8, 4096, 4096, false)
        };
        let (level, shrink) = fitting_level(&array(3)).unwrap();
        assert_eq!((level.width, level.height, shrink), (1024, 1024, 2));
        assert!(upload_bytes(&level).unwrap() <= MAX_UPLOAD);
        let (level, shrink) = fitting_level(&image(rgba8, 1024, 1024, false)).unwrap();
        assert_eq!((level.width, shrink), (1024, 0));

        let refused = fitting_level(&array(1)).unwrap_err();
        assert!(
            format!("{refused:?}").contains("8 Rgba8Unorm layers"),
            "{refused:?}"
        );
    }

    fn image(kind: TexelKind, width: u32, height: u32, srgb: bool) -> Texture {
        Texture {
            addr: 0,
            width,
            height,
            layout: Layout::Pitch { pitch: 0 },
            kind,
            srgb,
            swizzle: [
                SwizzleSource::R,
                SwizzleSource::G,
                SwizzleSource::B,
                SwizzleSource::A,
            ],
            layer_stride: 0,
            layers: 1,
            block_depth_gobs: 1,
            levels: 1,
        }
    }

    #[test]
    fn mip_levels_smaller_than_a_block_stay_whole_blocks() {
        let mut h = Harness::new(0x10000);
        let base = Texture {
            addr: h.base,
            layout: Layout::BlockLinear {
                block_height_gobs: 1,
                block_depth_gobs: 1,
            },
            levels: 4,
            ..image(TexelKind::Block(Codec::Bc5Unorm), 8, 8, false)
        };
        let levels: Vec<Texture> = std::iter::once(base)
            .chain((1..4).map(|level| base.level(level).unwrap()))
            .collect();
        assert_eq!((levels[3].width, levels[3].height), (1, 1));
        let bytes = read_levels(&h.ctx(), &levels).unwrap();
        // 2x2 blocks, then one block for each of 4x4, 2x2 and 1x1.
        assert_eq!(bytes.len(), 16 * (4 + 1 + 1 + 1));
    }

    #[test]
    fn a_bc_texture_stays_compressed() {
        let bc1 = image(TexelKind::Block(Codec::Bc1), 64, 64, false);
        let copy = image_copy(&bc1).unwrap();
        assert!(matches!(copy, Copy::Raw { unit: 8 }), "{copy:?}");
        // 16 blocks of 8 bytes across, 16 rows of blocks down.
        assert_eq!(copy.shape(&bc1), (Format::Bc1RgbaUnorm, 128, 16));
    }

    #[test]
    fn a_compressed_texture_that_is_not_whole_blocks_is_decoded() {
        // A partial block is decoded rather than rounded up.
        let stub = image(TexelKind::Block(Codec::Bc4Unorm), 1, 1, false);
        assert!(matches!(image_copy(&stub).unwrap(), Copy::Decode { .. }));
        assert_eq!(
            image_copy(&stub).unwrap().shape(&stub),
            (Format::Rgba8Unorm, 4, 1)
        );
        let whole = image(TexelKind::Block(Codec::Bc4Unorm), 8, 8, false);
        assert!(matches!(image_copy(&whole).unwrap(), Copy::Raw { unit: 8 }));
    }

    #[test]
    fn an_astc_texture_is_decoded_because_no_desktop_browser_can_sample_one() {
        // ASTC is decoded.
        let astc = image(
            TexelKind::Block(Codec::Astc {
                width: 4,
                height: 4,
            }),
            64,
            64,
            false,
        );
        let copy = image_copy(&astc).unwrap();
        assert!(matches!(copy, Copy::Decode { .. }), "{copy:?}");
        assert_eq!(copy.shape(&astc), (Format::Rgba8Unorm, 256, 64));
    }

    #[test]
    fn the_tics_srgb_flag_picks_the_format_not_the_format_code() {
        let srgb = image(TexelKind::Block(Codec::Bc7), 8, 8, true);
        assert_eq!(
            image_copy(&srgb).unwrap().shape(&srgb).0,
            Format::Bc7RgbaUnormSrgb
        );
        let linear = image(TexelKind::Block(Codec::Bc7), 8, 8, false);
        assert_eq!(
            image_copy(&linear).unwrap().shape(&linear).0,
            Format::Bc7RgbaUnorm
        );
        // A decoded image keeps its sRGB encoding.
        let astc = image(
            TexelKind::Block(Codec::Astc {
                width: 4,
                height: 4,
            }),
            8,
            8,
            true,
        );
        assert_eq!(
            image_copy(&astc).unwrap().shape(&astc).0,
            Format::Rgba8UnormSrgb
        );
    }

    #[test]
    fn a_texture_format_nothing_can_sample_is_reported() {
        let unknown = image(
            TexelKind::Plain(ColorFormat::from_raw(0xE9).unwrap()),
            8,
            8,
            false,
        );
        assert!(image_copy(&unknown).is_err(), "BGR5A1 has no WebGPU format");
    }

    #[test]
    fn a_565_texture_is_expanded_to_rgba8_rows_twice_as_wide() {
        let packed = image(
            TexelKind::Plain(ColorFormat::from_raw(0xE8).unwrap()),
            8,
            8,
            false,
        );
        let copy = image_copy(&packed).unwrap();
        assert!(matches!(copy, Copy::Expand565), "{copy:?}");
        assert_eq!(copy.shape(&packed), (Format::Rgba8Unorm, 32, 8));
        assert_eq!(copy.source_row_bytes(32), 16);
    }

    #[test]
    fn a_float_depth_texture_with_stencil_is_its_depth_in_rows_half_as_wide() {
        let depth = image(TexelKind::Depth(DepthTexel::F32X24S8), 16, 8, false);
        let copy = image_copy(&depth).unwrap();
        assert!(matches!(copy, Copy::FloatDepth), "{copy:?}");
        assert_eq!(copy.shape(&depth), (Format::R32Float, 64, 8));
        assert_eq!(copy.source_row_bytes(64), 128);
    }

    #[test]
    fn a_packed_depth_texture_is_its_words_as_they_are() {
        let packed = image(TexelKind::Depth(DepthTexel::S8D24Uint), 16, 8, false);
        let copy = image_copy(&packed).unwrap();
        assert!(matches!(copy, Copy::Raw { unit: 4 }), "{copy:?}");
        assert_eq!(copy.shape(&packed), (Format::PackedDepth, 64, 8));
        assert_eq!(copy.source_row_bytes(64), 64);
    }

    #[test]
    fn a_pitch_surface_comes_out_as_the_rows_it_already_was() {
        let mut h = Harness::new(0x1000);
        let bytes: Vec<u8> = (0..48u8).collect();
        h.write(0, &bytes);
        let base = h.base;
        let mut out = Vec::new();
        // Four 4-byte texels per row, three rows, 16 bytes apart.
        deswizzle(
            &h.ctx(),
            base,
            Layout::Pitch { pitch: 16 },
            16,
            3,
            4,
            &mut out,
        )
        .unwrap();
        assert_eq!(out, bytes);
    }

    #[test]
    fn a_deswizzled_surface_reads_the_same_texels_the_rasterizer_samples() {
        // The two walks must agree.
        let mut h = Harness::new(0x4000);
        let bytes: Vec<u8> = (0..=255u8).cycle().take(0x2000).collect();
        h.write(0, &bytes);
        let base = h.base;
        let layout = Layout::BlockLinear {
            block_height_gobs: 2,
            block_depth_gobs: 1,
        };
        let texture = Texture {
            addr: base,
            width: 16,
            height: 16,
            layout,
            kind: TexelKind::Plain(ColorFormat::from_raw(0xD5).unwrap()),
            srgb: false,
            swizzle: [
                SwizzleSource::R,
                SwizzleSource::G,
                SwizzleSource::B,
                SwizzleSource::A,
            ],
            layer_stride: 0,
            layers: 1,
            block_depth_gobs: 1,
            levels: 1,
        };
        let mut out = Vec::new();
        deswizzle(&h.ctx(), base, layout, 16 * 4, 16, 4, &mut out).unwrap();
        let ctx = h.ctx();
        for y in 0..16u32 {
            for x in 0..16u32 {
                let sampled = texture.texel_cached(x, y, 0, &ctx).unwrap();
                let at = ((y * 16 + x) * 4) as usize;
                let copied = [
                    out[at] as f32 / 255.0,
                    out[at + 1] as f32 / 255.0,
                    out[at + 2] as f32 / 255.0,
                    out[at + 3] as f32 / 255.0,
                ];
                for c in 0..4 {
                    assert!(
                        (sampled[c] - copied[c]).abs() < 1.0 / 255.0,
                        "texel ({x}, {y}) channel {c}: sampled {sampled:?}, copied {copied:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_surface_survives_a_round_trip_through_linear_rows() {
        // Read and write must be inverse walks.
        let mut h = Harness::new(0x8000);
        let original: Vec<u8> = (0..=255u8).cycle().take(16 * 16 * 4).collect();
        let target = Target {
            format: Format::Rgba8Unorm,
            addr: h.base,
            width: 16,
            height: 16,
            layout: Layout::BlockLinear {
                block_height_gobs: 2,
                block_depth_gobs: 1,
            },
            row_bytes: 16 * 4,
            rows: 16,
            unit: 4,
            depth: None,
        };
        target.write(&mut h.ctx(), &original).unwrap();
        assert_eq!(target.read(&h.ctx()).unwrap(), original);
        // The bytes really were swizzled.
        let mut linear = Vec::new();
        let base = h.base;
        deswizzle(
            &h.ctx(),
            base,
            Layout::Pitch { pitch: 64 },
            64,
            16,
            4,
            &mut linear,
        )
        .unwrap();
        assert_ne!(linear, original, "a block-linear surface is not rows");
    }

    fn packed_depth_target(addr: u64) -> Target {
        let format = DepthLayout {
            bytes: 4,
            depth_bits: 24,
            depth_shift: 8,
            stencil_shift: Some(0),
        };
        Target {
            format: Format::Depth24PlusStencil8,
            addr,
            width: 4,
            height: 4,
            layout: Layout::Pitch { pitch: 16 },
            row_bytes: 16,
            rows: 4,
            unit: 4,
            depth: Some(format),
        }
    }

    #[test]
    fn a_packed_depth_surface_round_trips_through_a_device_format() {
        // 24-bit depth survives the f32 round trip exactly.
        let mut h = Harness::new(0x1000);
        let target = packed_depth_target(h.base);
        let mut original = Vec::new();
        for i in 0..16u32 {
            let depth = i * 0x11_1111;
            original.extend_from_slice(&((depth << 8) | (u32::from(i as u8) + 1)).to_le_bytes());
        }
        target.write(&mut h.ctx(), &original).unwrap();
        let device = target.read_depth(&h.ctx(), target.width).unwrap();
        assert_eq!(device.len(), 16 * 4);
        target
            .write_depth(&mut h.ctx(), &device, None, target.width)
            .unwrap();
        assert_eq!(target.read(&h.ctx()).unwrap(), original);
    }

    #[test]
    fn device_stencil_bytes_replace_the_guests_on_the_way_back() {
        let mut h = Harness::new(0x1000);
        let target = packed_depth_target(h.base);
        let words: Vec<u8> = (0..16u32)
            .flat_map(|i| ((i * 0x10_0000) << 8 | 0xAA).to_le_bytes())
            .collect();
        target.write(&mut h.ctx(), &words).unwrap();
        assert_eq!(
            target.read_stencil(&h.ctx(), target.width).unwrap(),
            [0xAA; 16]
        );
        let device = target.read_depth(&h.ctx(), target.width).unwrap();
        let stencil: Vec<u8> = (0..16).collect();
        target
            .write_depth(&mut h.ctx(), &device, Some(&stencil), target.width)
            .unwrap();
        let back = target.read(&h.ctx()).unwrap();
        for (i, word) in back.as_chunks::<4>().0.iter().enumerate() {
            let word = u32::from_le_bytes(*word);
            assert_eq!(word & 0xFF, i as u32, "stencil of texel {i}");
            assert_eq!(word >> 8, i as u32 * 0x10_0000, "depth of texel {i}");
        }
        // Only the leftmost columns asked for.
        assert_eq!(
            target.read_stencil(&h.ctx(), 2).unwrap(),
            [0, 1, 4, 5, 8, 9, 12, 13]
        );
    }

    /// The device bytes `read_depth` makes of each guest packing, whole rows and a window.
    #[test]
    fn reading_depth_converts_each_packing() {
        use crate::gpu::engine::threed::depth_format_layout;
        let f32s = |v: f32, tail: &[u8]| [&v.to_le_bytes()[..], tail].concat();
        // Two guest texels per format, then the device bytes each one reads as.
        let cases = [
            (
                0x0A,
                [f32s(0.75, &[]), vec![0x01, 0x02, 0x03, 0x7F]],
                [f32s(0.75, &[]), vec![0x01, 0x02, 0x03, 0x7F]],
            ),
            (
                0x13,
                [vec![0x34, 0x12], vec![0xFF, 0xFF]],
                [vec![0x34, 0x12], vec![0xFF, 0xFF]],
            ),
            (
                0x14,
                [vec![0x12, 0xFF, 0xFF, 0xFF], vec![0xFF, 0, 0, 0]],
                [f32s(1.0, &[]), f32s(0.0, &[])],
            ),
            (
                0x15,
                [vec![0xFF, 0xFF, 0xFF, 0xAB], vec![0, 0, 0, 0xCD]],
                [f32s(1.0, &[]), f32s(0.0, &[])],
            ),
            (
                0x16,
                [vec![0xFF, 0xFF, 0xFF, 0xAB], vec![0, 0, 0, 0xCD]],
                [f32s(1.0, &[]), f32s(0.0, &[])],
            ),
            (
                0x19,
                [f32s(0.25, &[0x12, 0, 0, 0]), f32s(0.0, &[0xFF, 0, 0, 0])],
                [f32s(0.25, &[]), f32s(0.0, &[])],
            ),
        ];
        for (raw, guest, device) in cases {
            let layout = depth_format_layout(raw).unwrap();
            let unit = layout.bytes as u32;
            let mut h = Harness::new(0x1000);
            let target = Target {
                format: if unit == 2 {
                    Format::Depth16Unorm
                } else {
                    Format::Depth24PlusStencil8
                },
                addr: h.base,
                width: 8,
                height: 8,
                layout: Layout::Pitch { pitch: 8 * unit },
                row_bytes: 8 * unit,
                rows: 8,
                unit,
                depth: Some(layout),
            };
            let texels = (0..8usize).flat_map(|y| (0..8usize).map(move |x| (x + y) % 2));
            let bytes: Vec<u8> = texels.clone().flat_map(|i| guest[i].clone()).collect();
            let want: Vec<u8> = texels.flat_map(|i| device[i].clone()).collect();
            target.write(&mut h.ctx(), &bytes).unwrap();
            assert_eq!(
                target.read_depth(&h.ctx(), target.width).unwrap(),
                want,
                "format {raw:#x}"
            );
            let out_unit = device[0].len();
            let window: Vec<u8> = want
                .chunks_exact(8 * out_unit)
                .flat_map(|row| row[..3 * out_unit].to_vec())
                .collect();
            assert_eq!(
                target.read_depth(&h.ctx(), 3).unwrap(),
                window,
                "format {raw:#x}, three columns"
            );
        }
    }

    #[test]
    fn writing_depth_back_leaves_the_stencil_byte_alone() {
        // The stencil byte is preserved.
        let mut h = Harness::new(0x1000);
        let target = packed_depth_target(h.base);
        let original: Vec<u8> = (0..16)
            .flat_map(|i: u32| (0x00AB_CD00 | (i + 1)).to_le_bytes())
            .collect();
        target.write(&mut h.ctx(), &original).unwrap();
        target
            .write_depth(&mut h.ctx(), &[0u8; 16 * 4], None, target.width)
            .unwrap();
        let after = target.read(&h.ctx()).unwrap();
        for (i, pixel) in after.as_chunks::<4>().0.iter().enumerate() {
            let value = u32::from_le_bytes([pixel[0], pixel[1], pixel[2], pixel[3]]);
            assert_eq!(value >> 8, 0, "texel {i} kept a depth it was told to clear");
            assert_eq!(value & 0xFF, i as u32 + 1, "texel {i} lost its stencil");
        }
    }

    #[test]
    fn writing_a_window_of_depth_leaves_the_rest_of_each_row_alone() {
        let mut h = Harness::new(0x1000);
        let target = packed_depth_target(h.base);
        let original: Vec<u8> = (0..16)
            .flat_map(|i: u32| (0x00AB_CD00 | (i + 1)).to_le_bytes())
            .collect();
        target.write(&mut h.ctx(), &original).unwrap();
        // Two columns of four rows, all depth zero.
        target
            .write_depth(&mut h.ctx(), &[0u8; 2 * 4 * 4], None, 2)
            .unwrap();
        let after = target.read(&h.ctx()).unwrap();
        for (i, pixel) in after.as_chunks::<4>().0.iter().enumerate() {
            let value = u32::from_le_bytes(*pixel);
            let want = if i % 4 < 2 {
                i as u32 + 1
            } else {
                0x00AB_CD00 | (i as u32 + 1)
            };
            assert_eq!(value, want, "texel {i}");
        }
    }

    #[test]
    fn a_sixteen_bit_depth_surface_stays_sixteen_bit_on_a_device() {
        // Z16 is the one packing a copy may write into the device.
        let format = DepthLayout {
            bytes: 2,
            depth_bits: 16,
            depth_shift: 0,
            stencil_shift: None,
        };
        assert_eq!(DepthKind::of(format), DepthKind::Unorm16);
        assert_eq!(DepthKind::Unorm16.unit(), 2);
        let mut h = Harness::new(0x1000);
        let target = Target {
            format: Format::Depth16Unorm,
            addr: h.base,
            width: 4,
            height: 2,
            layout: Layout::Pitch { pitch: 8 },
            row_bytes: 8,
            rows: 2,
            unit: 2,
            depth: Some(format),
        };
        let original: Vec<u8> = (0..8u16).flat_map(|i| (i * 0x1234).to_le_bytes()).collect();
        target.write(&mut h.ctx(), &original).unwrap();
        let device = target.read_depth(&h.ctx(), target.width).unwrap();
        assert_eq!(
            device, original,
            "a Z16 texel is already what the device holds"
        );
        target
            .write_depth(&mut h.ctx(), &device, None, target.width)
            .unwrap();
        assert_eq!(target.read(&h.ctx()).unwrap(), original);
    }

    #[test]
    fn asking_a_colour_target_for_its_depth_packing_is_reported() {
        let mut h = Harness::new(0x1000);
        let target = Target {
            format: Format::Rgba8Unorm,
            addr: h.base,
            width: 4,
            height: 4,
            layout: Layout::Pitch { pitch: 16 },
            row_bytes: 16,
            rows: 4,
            unit: 4,
            depth: None,
        };
        assert!(target.depth_kind().is_none());
        assert!(target.read_depth(&h.ctx(), target.width).is_err());
    }

    #[test]
    fn writing_back_less_than_a_surface_is_reported() {
        let mut h = Harness::new(0x1000);
        let target = Target {
            format: Format::Rgba8Unorm,
            addr: h.base,
            width: 4,
            height: 4,
            layout: Layout::Pitch { pitch: 16 },
            row_bytes: 16,
            rows: 4,
            unit: 4,
            depth: None,
        };
        assert_eq!(target.len(), 64);
        assert!(target.write(&mut h.ctx(), &[0; 32]).is_err());
    }
}
