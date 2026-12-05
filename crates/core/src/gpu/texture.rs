//! Texture Image Control (TIC) / Texture Sampler Control (TSC) descriptors
//! and sampling.
//!
//! Layouts are from envytools' `gm200_texture.xml` (TIC) and `g80_texture.xml`
//! (TSC). Bindless handles are `imageId | samplerId << 20`, as deko3d's
//! `dkMakeTextureHandle`. A `texs` immediate indexes the bank in `TexCbIndex`
//! ([`Engine3D::tex_cb_index`](crate::gpu::engine::threed::Engine3D::tex_cb_index)).

use crate::gpu::bcn::{self, Codec};
use crate::gpu::exec::ExecCtx;
use crate::gpu::surface::{self, bilinear, ColorFormat, Layout};
use crate::{Error, Result};
use std::cell::RefCell;
use switch_shader::interp::Lod;
use switch_shader::isa::{SurfaceData, SurfaceSize};
use switch_shader::texture::{lambda, LodRange, MipFilter, SwizzleSource};

pub fn image_id(handle: u32) -> u32 {
    handle & 0xF_FFFF
}

pub fn sampler_id(handle: u32) -> u32 {
    handle >> 20
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Wrap {
    Repeat,
    Mirror,
    ClampToEdge,
    ClampToBorder,
}

fn decode_wrap(bits: u32) -> Wrap {
    match bits & 0x7 {
        0 => Wrap::Repeat,
        1 => Wrap::Mirror,
        2 => Wrap::ClampToEdge,
        _ => Wrap::ClampToBorder,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Sampler {
    pub wrap_u: Wrap,
    pub wrap_v: Wrap,
    /// `address_p`, the third axis.
    pub wrap_w: Wrap,
    pub mag_linear: bool,
    pub min_linear: bool,
    /// `depth_compare_enable` and `depth_compare_op`: a shadow sampler.
    pub compare: Option<Compare>,
    /// The mip filter, bias and level range.
    pub lod: LodRange,
}

/// In `depth_compare_op` order (GL's).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Compare {
    Never,
    Less,
    Equal,
    LessEqual,
    Greater,
    NotEqual,
    GreaterEqual,
    Always,
}

impl Compare {
    /// Whether `reference` passes against the depth that was fetched.
    pub fn passes(self, reference: f32, depth: f32) -> bool {
        match self {
            Compare::Never => false,
            Compare::Less => reference < depth,
            Compare::Equal => reference == depth,
            Compare::LessEqual => reference <= depth,
            Compare::Greater => reference > depth,
            Compare::NotEqual => reference != depth,
            Compare::GreaterEqual => reference >= depth,
            Compare::Always => true,
        }
    }
}

fn decode_compare(bits: u32) -> Compare {
    match bits & 0x7 {
        0 => Compare::Never,
        1 => Compare::Less,
        2 => Compare::Equal,
        3 => Compare::LessEqual,
        4 => Compare::Greater,
        5 => Compare::NotEqual,
        6 => Compare::GreaterEqual,
        _ => Compare::Always,
    }
}

/// Parse one 32-byte TSC entry (`g80_texture.xml`'s `TSC` domain).
pub fn read_sampler(ctx: &ExecCtx, addr: u64) -> Result<Sampler> {
    let w0 = ctx.read_u32(addr)?;
    let w1 = ctx.read_u32(addr + 4)?;
    let w2 = ctx.read_u32(addr + 8)?;
    Ok(Sampler {
        wrap_u: decode_wrap(w0),
        wrap_v: decode_wrap(w0 >> 3),
        wrap_w: decode_wrap(w0 >> 6),
        mag_linear: (w1 & 0x3) == 2,
        min_linear: ((w1 >> 4) & 0x3) == 2,
        // `depth_compare_enable` at bit 9, the function in the three bits above.
        compare: ((w0 >> 9) & 1 != 0).then(|| decode_compare(w0 >> 10)),
        lod: LodRange {
            filter: match (w1 >> 6) & 0x3 {
                2 => MipFilter::Nearest,
                3 => MipFilter::Linear,
                _ => MipFilter::None,
            },
            // A signed 13-bit fixed-point bias, 8 bits of fraction.
            bias: ((w1 >> 12) as i32) << 19 >> 19,
            min: w2 & 0xfff,
            max: (w2 >> 12) & 0xfff,
        },
    })
}

fn decode_swizzle_source(bits: u32) -> Result<SwizzleSource> {
    match bits & 0x7 {
        0 => Ok(SwizzleSource::Zero),
        2 => Ok(SwizzleSource::R),
        3 => Ok(SwizzleSource::G),
        4 => Ok(SwizzleSource::B),
        5 => Ok(SwizzleSource::A),
        // ONE_INT and ONE_FLOAT; 1 is not a documented value.
        6 | 7 => Ok(SwizzleSource::One),
        other => Err(Error::Gpu(format!(
            "texture: unknown TIC swizzle source {other}"
        ))),
    }
}

/// How a texture's texels are stored. Compressed surfaces are swizzled in blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TexelKind {
    Plain(ColorFormat),
    Block(Codec),
    /// A depth surface sampled as a texture.
    Depth(DepthTexel),
}

impl TexelKind {
    /// Whether its channels reach the shader as integer bits rather than numbers.
    pub fn is_integer(self) -> bool {
        match self {
            TexelKind::Plain(format) => format.is_integer(),
            TexelKind::Depth(depth) => depth.is_integer(),
            TexelKind::Block(_) => false,
        }
    }
}

/// A depth texel's layout; sampling returns the depth alone.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DepthTexel {
    /// `ZF32_X24S8`: a 32-bit float, 24 unused bits and a stencil byte.
    F32X24S8,
    /// `S8D24` as an unsigned integer: stencil in red, depth (unorm) in green.
    S8D24Uint,
}

impl DepthTexel {
    pub fn bytes_per_texel(self) -> u32 {
        match self {
            DepthTexel::F32X24S8 => 8,
            DepthTexel::S8D24Uint => 4,
        }
    }

    /// The depth in red; the TIC's swizzle decides the rest.
    pub(crate) fn decode(self, raw: u128) -> [f32; 4] {
        match self {
            DepthTexel::F32X24S8 => [f32::from_bits(raw as u32), 0.0, 0.0, 1.0],
            // Integer channels reach the shader as bits.
            DepthTexel::S8D24Uint => [
                f32::from_bits(raw as u32 & 0xff),
                ((raw as u32) >> 8) as f32 / 16_777_215.0,
                0.0,
                1.0,
            ],
        }
    }

    /// Integer channels cannot be filtered.
    fn is_integer(self) -> bool {
        matches!(self, DepthTexel::S8D24Uint)
    }
}

/// A parsed TIC.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Texture {
    pub addr: u64,
    /// Extent in texels, not blocks.
    pub width: u32,
    pub height: u32,
    pub layout: Layout,
    pub kind: TexelKind,
    pub srgb: bool,
    pub swizzle: [SwizzleSource; 4],
    /// Bytes between array layers; zero for a plain 2D image.
    pub layer_stride: u32,
    /// Array layers; 1 for a plain 2D image.
    pub layers: u32,
    /// GOBs of depth per block. Above 1 the image is a volume whose slices
    /// interleave; see [`crate::gpu::surface::block_linear_volume_offset`].
    pub block_depth_gobs: u32,
    /// Mip levels in each layer, level 0 included; 1 for a volume, whose smaller levels
    /// shrink in depth too and are not addressed here.
    pub levels: u32,
}

impl Texture {
    /// Mip level `level` of every layer, or `None` past the chain or for a pitch image or
    /// volume, whose smaller levels are not laid out as a 2D layer's are.
    pub fn level(&self, level: u32) -> Option<Texture> {
        let Layout::BlockLinear {
            block_height_gobs, ..
        } = self.layout
        else {
            return None;
        };
        if level >= self.levels || self.block_depth_gobs > 1 {
            return None;
        }
        let offset: u64 = (0..level)
            .map(|smaller| {
                u64::from(
                    level_layout(
                        self.kind,
                        self.width,
                        self.height,
                        block_height_gobs,
                        smaller,
                    )
                    .1,
                )
            })
            .sum();
        let (layout, _) =
            level_layout(self.kind, self.width, self.height, block_height_gobs, level);
        Some(Texture {
            addr: self.addr + offset,
            width: (self.width >> level).max(1),
            height: (self.height >> level).max(1),
            layout,
            levels: self.levels - level,
            ..*self
        })
    }

    /// Where texel `(x, y)` of `layer` starts in an uncompressed image of `bpp`-byte texels.
    fn unit_address(&self, x: u32, y: u32, layer: u32, bpp: u32) -> u64 {
        let width_bytes = match self.layout {
            Layout::Pitch { pitch } => pitch,
            Layout::BlockLinear { .. } => self.width * bpp,
        };
        match self.layout {
            Layout::BlockLinear {
                block_height_gobs, ..
            } if self.block_depth_gobs > 1 => {
                self.addr
                    + u64::from(crate::gpu::surface::block_linear_volume_offset(
                        x * bpp,
                        y,
                        layer,
                        width_bytes,
                        self.height,
                        block_height_gobs,
                        self.block_depth_gobs,
                    ))
            }
            // Array slices sit back to back, each a whole surface.
            _ => {
                self.addr
                    + u64::from(layer) * u64::from(self.layer_stride)
                    + self.layout.offset(x * bpp, y, width_bytes) as u64
            }
        }
    }

    /// A surface access's texel address and size, or `None` outside the image.
    /// `at` is `x`, `y` and the layer or slice.
    pub(crate) fn surface_texel(&self, at: [u32; 3]) -> Result<Option<(u64, u32)>> {
        let bytes = match self.kind {
            TexelKind::Plain(format) => format.bytes_per_pixel,
            TexelKind::Depth(depth) => depth.bytes_per_texel(),
            TexelKind::Block(codec) => {
                return Err(Error::Gpu(format!(
                    "texture: a surface access to a {codec:?}-compressed image, which has \
                     no texel of its own to address"
                )))
            }
        };
        let [x, y, layer] = at;
        if x >= self.width || y >= self.height || layer >= self.layers.max(1) {
            return Ok(None);
        }
        Ok(Some((self.unit_address(x, y, layer, bytes), bytes)))
    }

    /// Fetch and decode one texel, clamped to the texture's extent.
    pub fn texel(
        &self,
        x: u32,
        y: u32,
        layer: u32,
        ctx: &ExecCtx,
        blocks: &RefCell<BlockCache>,
    ) -> Result<[f32; 4]> {
        let x = x.min(self.width.saturating_sub(1));
        let y = y.min(self.height.saturating_sub(1));
        let layer_base = self.addr + u64::from(layer) * u64::from(self.layer_stride);
        let mut texel = match self.kind {
            TexelKind::Plain(format) => {
                let bpp = format.bytes_per_pixel;
                format.decode(ctx.read_pixel(self.unit_address(x, y, layer, bpp), bpp)?)?
            }
            TexelKind::Depth(depth) => {
                let bytes = depth.bytes_per_texel();
                depth.decode(ctx.read_pixel(self.unit_address(x, y, layer, bytes), bytes)?)
            }
            TexelKind::Block(codec) => {
                // Swizzled in blocks: a row is as many bytes as it has blocks.
                let bytes = codec.bytes_per_block();
                let (block_w, block_h) = codec.block_size();
                let blocks_wide = self.width.div_ceil(block_w);
                let width_bytes = match self.layout {
                    Layout::Pitch { pitch } => pitch,
                    Layout::BlockLinear { .. } => blocks_wide * bytes,
                };
                let va = layer_base
                    + self
                        .layout
                        .offset((x / block_w) * bytes, y / block_h, width_bytes)
                        as u64;
                let index = ((y % block_h) * block_w + (x % block_w)) as usize;
                // Bilinear and neighbouring fetches usually hit the same block. Bound
                // to a local so the `borrow()` ends before the miss arm borrows mutably.
                let cached = blocks.borrow().get(va).map(|block| block[index]);
                match cached {
                    Some(texel) => texel,
                    None => {
                        let raw = ctx.read_pixel(va, bytes)?.to_le_bytes();
                        let mut cache = blocks.borrow_mut();
                        // Decode straight into the cache way (an ASTC block is 2.3 KiB).
                        let way = cache.claim();
                        bcn::decode_into(codec, &raw[..bytes as usize], &mut cache.texels[way])?;
                        cache.va[way] = Some(va);
                        cache.texels[way][index]
                    }
                }
            }
        };
        if self.srgb {
            // Alpha is never sRGB-encoded.
            for channel in texel.iter_mut().take(3) {
                *channel = surface::srgb_to_linear(*channel);
            }
        }
        Ok(texel)
    }

    /// [`Texture::texel`] with its own cache, for tests.
    #[cfg(test)]
    pub fn texel_cached(&self, x: u32, y: u32, layer: u32, ctx: &ExecCtx) -> Result<[f32; 4]> {
        self.texel(x, y, layer, ctx, &RefCell::new(BlockCache::default()))
    }

    pub fn sample_point(
        &self,
        u: f64,
        v: f64,
        layer: u32,
        ctx: &ExecCtx,
        blocks: &RefCell<BlockCache>,
    ) -> Result<[f32; 4]> {
        self.texel(u.max(0.0) as u32, v.max(0.0) as u32, layer, ctx, blocks)
    }

    pub fn sample_bilinear(
        &self,
        u: f64,
        v: f64,
        layer: u32,
        ctx: &ExecCtx,
        blocks: &RefCell<BlockCache>,
    ) -> Result<[f32; 4]> {
        bilinear(u, v, |x, y| self.texel(x, y, layer, ctx, blocks))
    }
}

/// How many decoded blocks [`BlockCache`] keeps.
const BLOCK_CACHE_WAYS: usize = 4;

/// The most recently decoded compressed blocks, keyed by address. Four ways
/// for a bilinear footprint straddling a block corner; round-robin replacement.
pub struct BlockCache {
    va: [Option<u64>; BLOCK_CACHE_WAYS],
    texels: Box<[[[f32; 4]; bcn::MAX_TEXELS]; BLOCK_CACHE_WAYS]>,
    next: usize,
}

impl Default for BlockCache {
    fn default() -> BlockCache {
        BlockCache {
            va: [None; BLOCK_CACHE_WAYS],
            texels: Box::new([[[0.0; 4]; bcn::MAX_TEXELS]; BLOCK_CACHE_WAYS]),
            next: 0,
        }
    }
}

impl BlockCache {
    fn get(&self, va: u64) -> Option<&[[f32; 4]; bcn::MAX_TEXELS]> {
        let way = self.va.iter().position(|held| *held == Some(va))?;
        Some(&self.texels[way])
    }

    /// The next way to decode into, invalid until the caller sets its address.
    fn claim(&mut self) -> usize {
        let way = self.next;
        self.va[way] = None;
        self.next = (self.next + 1) % BLOCK_CACHE_WAYS;
        way
    }
}

/// Map a TIC's `COMPONENTS_SIZES` and `R_DATA_TYPE` to a texel kind. Uncompressed
/// sizes name channels most significant first, like [`ColorFormat`];
/// compressed ones are deko3d's `ImageFormat` values.
fn texel_kind_for(components_sizes: u32, data_type: u32) -> Result<TexelKind> {
    fn astc(width: u8, height: u8) -> Codec {
        Codec::Astc { width, height }
    }
    const SNORM: u32 = 1;
    const UNORM: u32 = 2;
    const FLOAT: u32 = 7;
    let codec = match (components_sizes, data_type) {
        (0x24, UNORM) => Some(Codec::Bc1),      // DXT1
        (0x25, UNORM) => Some(Codec::Bc2),      // DXT23
        (0x26, UNORM) => Some(Codec::Bc3),      // DXT45
        (0x27, UNORM) => Some(Codec::Bc4Unorm), // DXN1
        (0x27, SNORM) => Some(Codec::Bc4Snorm),
        (0x28, UNORM) => Some(Codec::Bc5Unorm), // DXN2
        (0x28, SNORM) => Some(Codec::Bc5Snorm),
        (0x17, UNORM) => Some(Codec::Bc7),
        (0x10, FLOAT) => Some(Codec::Bc6hSf16), // signed half
        (0x11, FLOAT) => Some(Codec::Bc6hUf16), // unsigned half
        // deko3d's `ImageFormat_ASTC_2D_*`; 0x43 is not one.
        (0x40, UNORM) => Some(astc(4, 4)),
        (0x41, UNORM) => Some(astc(5, 5)),
        (0x42, UNORM) => Some(astc(6, 6)),
        (0x44, UNORM) => Some(astc(8, 8)),
        (0x45, UNORM) => Some(astc(10, 10)),
        (0x46, UNORM) => Some(astc(12, 12)),
        (0x50, UNORM) => Some(astc(5, 4)),
        (0x51, UNORM) => Some(astc(6, 5)),
        (0x52, UNORM) => Some(astc(8, 6)),
        (0x53, UNORM) => Some(astc(10, 8)),
        (0x54, UNORM) => Some(astc(12, 10)),
        (0x55, UNORM) => Some(astc(8, 5)),
        (0x56, UNORM) => Some(astc(10, 5)),
        (0x57, UNORM) => Some(astc(10, 6)),
        _ => None,
    };
    if let Some(codec) = codec {
        return Ok(TexelKind::Block(codec));
    }
    if matches!((components_sizes, data_type), (0x30 | 0x05, FLOAT)) {
        return Ok(TexelKind::Depth(DepthTexel::F32X24S8)); // ZF32_X24S8, R32_B24G8
    }
    const UINT: u32 = 4;
    // Z24S8 and G24R8 share one layout: stencil in the low byte, depth above it.
    if matches!((components_sizes, data_type), (0x29 | 0x0E, UINT)) {
        return Ok(TexelKind::Depth(DepthTexel::S8D24Uint));
    }
    // Float and packed render targets sampled back (HDR tonemapping, composites).
    let raw = match (components_sizes, data_type) {
        (0x08, UNORM) => 0xD5, // A8B8G8R8          -> RGBA8Unorm
        (0x09, UNORM) => 0xD1, // A2B10G10R10       -> RGB10A2Unorm
        (0x18, UNORM) => 0xEA, // G8R8              -> RG8Unorm
        (0x1D, UNORM) => 0xF3, // R8                -> R8Unorm
        (0x1D, UINT) => 0xF6,  // R8                -> R8Uint
        (0x01, FLOAT) => 0xC0, // R32_G32_B32_A32   -> RGBA32Float
        (0x01, UINT) => 0xC2,  // R32_G32_B32_A32   -> RGBA32Uint
        (0x03, FLOAT) => 0xCA, // R16_G16_B16_A16   -> RGBA16Float
        (0x03, UNORM) => 0xC6, // R16_G16_B16_A16   -> RGBA16Unorm
        (0x04, FLOAT) => 0xCB, // R32_G32           -> RG32Float
        (0x0C, FLOAT) => 0xDE, // R16_G16           -> RG16Float
        (0x0C, UNORM) => 0xDA, // R16_G16           -> RG16Unorm
        (0x0C, SNORM) => 0xDB, // R16_G16           -> RG16Snorm
        (0x0F, FLOAT) => 0xE5, // R32               -> R32Float
        (0x0F, UINT) => 0xE4,  // R32               -> R32Uint
        (0x1B, FLOAT) => 0xF2, // R16               -> R16Float
        (0x1B, UNORM) => 0xEE, // R16               -> R16Unorm
        (0x21, FLOAT) => 0xE0, // B10G11R11         -> B10G11R11Float
        (0x15, UNORM) => 0xE8, // B5G6R5            -> 16-bit 565, red in the high bits
        // `ZF32` sampled as a colour is exactly an `R32` texel.
        (0x2F, FLOAT) => 0xE5, // ZF32              -> R32Float
        // `Z16` sampled as a colour is an unsigned-normalized `R16` texel.
        (0x3A, UNORM) => 0xEE, // Z16               -> R16Unorm
        (other, UNORM) => {
            return Err(Error::Gpu(format!(
                "texture: unsupported TIC COMPONENTS_SIZES {other:#x}"
            )))
        }
        _ => {
            return Err(Error::Gpu(format!(
                "texture: unsupported TIC R_DATA_TYPE {data_type} for COMPONENTS_SIZES \
                 {components_sizes:#x}"
            )))
        }
    };
    Ok(TexelKind::Plain(ColorFormat::from_raw(raw)?))
}

/// Parse one 32-byte TIC entry (`gm200_texture.xml`'s `TIC2` domain).
pub fn read_image(ctx: &ExecCtx, addr: u64) -> Result<Texture> {
    let dw = |i: u64| -> Result<u32> { ctx.read_u32(addr + i * 4) };
    let dw0 = dw(0)?;
    let dw1 = dw(1)?;
    let dw2 = dw(2)?;
    let dw3 = dw(3)?;
    let dw4 = dw(4)?;
    let dw5 = dw(5)?;
    let dw6 = dw(6)?;
    let dw7 = dw(7)?;

    let kind = texel_kind_for(dw0 & 0x7f, (dw0 >> 7) & 0x7)?;
    let swizzle = [
        decode_swizzle_source(dw0 >> 19)?,
        decode_swizzle_source(dw0 >> 22)?,
        decode_swizzle_source(dw0 >> 25)?,
        decode_swizzle_source(dw0 >> 28)?,
    ];

    let header_version = (dw2 >> 21) & 0x7;
    let (addr_low, layout) = match header_version {
        3 | 4 => {
            // BLOCKLINEAR[_COLORKEY]: 27 address MSBs, 512B-aligned.
            let block_height_gobs = 1u32 << ((dw3 >> 3) & 0x7);
            // A volume's depth is the texture's own `block_depth_gobs`.
            let layout = Layout::BlockLinear {
                block_height_gobs,
                block_depth_gobs: 1,
            };
            ((dw1 >> 9) << 9, layout)
        }
        1 | 2 => {
            // PITCH[_COLORKEY]: 27 address MSBs, 32B-aligned; pitch is 16 bits in 32B units.
            let pitch = (dw3 & 0xffff) << 5;
            ((dw1 >> 5) << 5, Layout::Pitch { pitch })
        }
        other => {
            return Err(Error::Gpu(format!(
                "texture: unsupported TIC HEADER_VERSION {} (only PITCH/BLOCKLINEAR)",
                other
            )))
        }
    };
    let addr_hi = (dw2 & 0xffff) as u64;
    let tex_addr = (addr_hi << 32) | addr_low as u64;

    // `TextureType` (Eden's `video_core/textures/texture.h`): 1 `_2D`, 7
    // `_2DNoMipmap`, 2 `_3D`; 3, 5 and 8 (cube, 2D array, cube array) decode
    // as 2D slices a layer stride apart. 1D types are refused.
    let texture_type = (dw4 >> 23) & 0xF;
    const THREE_D: u32 = 2;
    if !matches!(texture_type, 1 | THREE_D | 3 | 5 | 7 | 8) {
        return Err(Error::Gpu(format!(
            "texture: TIC TextureType {texture_type} is not a 2D, 3D, array or cube image"
        )));
    }
    // Block depth in GOBs; above one the image is a volume.
    let block_depth_gobs = if texture_type == THREE_D && header_version >= 3 {
        1u32 << ((dw3 >> 6) & 0x7)
    } else {
        1
    };
    let srgb = (dw4 >> 22) & 1 != 0;
    let width = (dw4 & 0xffff) + 1;
    let height = (dw5 & 0xffff) + 1;
    // `DEPTH_MINUS_ONE` is only meaningful with a third dimension. Cubemaps
    // hold 1 there but have six faces.
    const CUBE: u32 = 3;
    const CUBE_ARRAY: u32 = 8;
    let depth = ((dw5 >> 16) & 0x3fff) + 1;
    let layers = match texture_type {
        CUBE => 6,
        CUBE_ARRAY => depth * 6,
        THREE_D | 5 => depth,
        _ => 1,
    };
    // The layer stride is one swizzled slice including its mip chain.
    // `MAX_MIP_LEVEL` is the top nibble of dword 3.
    let levels = (dw3 >> 28) + 1;
    let layer_stride = match layout {
        Layout::BlockLinear {
            block_height_gobs, ..
        } if levels > 1 && layers > 1 && texture_type != THREE_D => {
            mipmapped_layer_stride(kind, width, height, block_height_gobs, levels)
        }
        _ => layout.layer_stride(width_bytes(kind, width), layer_rows(kind, height)),
    };

    let texture = Texture {
        addr: tex_addr,
        width,
        height,
        layout,
        kind,
        srgb,
        swizzle,
        layer_stride,
        layers,
        block_depth_gobs,
        levels: if texture_type == THREE_D { 1 } else { levels },
    };
    if crate::dump::wants(crate::dump::Artefact::Texture) {
        dump_texture(&texture, ctx)?;
    }
    if trace_textures() {
        crate::traceln!(
            "[tex] {addr:#x} dw={dw0:#010x},{dw1:#010x},{dw2:#010x},{dw3:#010x},{dw4:#010x},\
             {dw5:#010x},{dw6:#010x},{dw7:#010x} sizes={:#04x} type={:#x} -> {texture:x?}",
            dw0 & 0x7f,
            (dw0 >> 7) & 0x7,
        );
    }
    Ok(texture)
}

/// Bytes in a row (a row of blocks when compressed).
fn width_bytes(kind: TexelKind, width: u32) -> u32 {
    match kind {
        TexelKind::Plain(format) => width * format.bytes_per_pixel,
        TexelKind::Depth(depth) => width * depth.bytes_per_texel(),
        TexelKind::Block(codec) => {
            let (block_w, _) = codec.block_size();
            width.div_ceil(block_w) * codec.bytes_per_block()
        }
    }
}

/// Rows in an image (rows of blocks when compressed).
fn layer_rows(kind: TexelKind, height: u32) -> u32 {
    match kind {
        TexelKind::Plain(_) | TexelKind::Depth(_) => height,
        TexelKind::Block(codec) => {
            let (_, block_h) = codec.block_size();
            height.div_ceil(block_h)
        }
    }
}

/// The block height in GOBs for `rows` rows: halved while half still holds every row.
fn fitted_block_height(block_height_gobs: u32, rows: u32) -> u32 {
    let mut gobs = block_height_gobs.max(1);
    while gobs > 1 && rows <= (gobs / 2) * surface::GOB_HEIGHT {
        gobs /= 2;
    }
    gobs
}

/// The distance between layers of a block-linear array or cube with `levels`
/// mip levels, per Eden's `CalculateLayerSize` and `AlignLayerSize`.
fn mipmapped_layer_stride(
    kind: TexelKind,
    width: u32,
    height: u32,
    block_height_gobs: u32,
    levels: u32,
) -> u32 {
    let total: u32 = (0..levels)
        .map(|level| level_layout(kind, width, height, block_height_gobs, level).1)
        .sum();
    let block =
        surface::GOB_SIZE * fitted_block_height(block_height_gobs, layer_rows(kind, height));
    total.div_ceil(block) * block
}

/// Mip level `level`'s block-linear layout and the bytes it takes, its block height
/// fitted to its rows as Eden's `AdjustMipBlockSize` fits it.
fn level_layout(
    kind: TexelKind,
    width: u32,
    height: u32,
    block_height_gobs: u32,
    level: u32,
) -> (Layout, u32) {
    let rows = layer_rows(kind, (height >> level).max(1));
    let layout = Layout::BlockLinear {
        block_height_gobs: fitted_block_height(block_height_gobs, rows),
        block_depth_gobs: 1,
    };
    (
        layout,
        layout.layer_stride(width_bytes(kind, (width >> level).max(1)), rows),
    )
}

/// Decode a whole texture through the sampling path and hand it to the dump sink.
fn dump_texture(texture: &Texture, ctx: &ExecCtx) -> Result<()> {
    let (w, h) = (texture.width.min(4096), texture.height.min(4096));
    let mut ppm = format!("P6\n{w} {h}\n255\n").into_bytes();
    let blocks = RefCell::new(BlockCache::default());
    for y in 0..h {
        for x in 0..w {
            let texel = texture.texel(x, y, 0, ctx, &blocks)?;
            for channel in &texel[..3] {
                ppm.push((channel.clamp(0.0, 1.0) * 255.0).round() as u8);
            }
        }
    }
    let name = format!("tex_{:x}_{w}x{h}.ppm", texture.addr);
    crate::dump::keep(crate::dump::Artefact::Texture, &name, &ppm);
    crate::traceln!("[tex] dumped {name}");
    Ok(())
}

/// `--trace tex`: print every TIC as it is parsed.
pub(crate) fn trace_textures() -> bool {
    crate::trace::enabled(crate::trace::Trace::Tex)
}

/// `texel` through `texture`'s swizzle. One is one in the format's own type, as Eden maps
/// both of the TIC's ones: an integer texel's channels reach the shader as bits.
fn apply_swizzle(texture: &Texture, texel: [f32; 4]) -> [f32; 4] {
    let one = if texture.kind.is_integer() {
        f32::from_bits(1)
    } else {
        1.0
    };
    texture.swizzle.map(|source| match source {
        SwizzleSource::Zero => 0.0,
        SwizzleSource::R => texel[0],
        SwizzleSource::G => texel[1],
        SwizzleSource::B => texel[2],
        SwizzleSource::A => texel[3],
        SwizzleSource::One => one,
    })
}

/// The registers a `suld` reads from texel `at`: converted channels for a
/// formatted load, low-first words for a raw one.
pub fn surface_load(
    ctx: &ExecCtx,
    texture: &Texture,
    at: [u32; 3],
    data: SurfaceData,
) -> Result<[u32; 4]> {
    let Some((addr, bytes)) = texture.surface_texel(at)? else {
        return Ok([0; 4]);
    };
    surface_registers(texture, bytes, ctx.read_pixel(addr, bytes)?, data)
}

/// The registers a `suld` reads from a texel of `bytes` bytes holding `raw`.
pub fn surface_registers(
    texture: &Texture,
    bytes: u32,
    raw: u128,
    data: SurfaceData,
) -> Result<[u32; 4]> {
    match data {
        SurfaceData::Formatted(_) => match texture.kind {
            TexelKind::Plain(format) => format.decode_registers(raw),
            _ => Err(formatted_depth_access(texture)),
        },
        SurfaceData::Raw(size) => {
            check_raw_size(size, bytes)?;
            let mut words: [u32; 4] = std::array::from_fn(|i| (raw >> (32 * i)) as u32);
            // A narrow signed load fills the register with its sign.
            match size {
                SurfaceSize::S8 => words[0] = words[0] as i8 as u32,
                SurfaceSize::S16 => words[0] = words[0] as i16 as u32,
                _ => {}
            }
            Ok(words)
        }
    }
}

/// Write a `sust`'s registers to texel `at`; see [`surface_load`].
pub fn surface_store(
    ctx: &mut ExecCtx,
    texture: &Texture,
    at: [u32; 3],
    data: SurfaceData,
    regs: [u32; 4],
) -> Result<()> {
    match surface_write(texture, at, data, regs)? {
        Some((addr, bytes, raw)) => ctx.write_pixel(addr, bytes, raw),
        None => Ok(()),
    }
}

/// What a `sust` writes: the texel's address, its size and its bytes, or `None` outside the
/// image.
pub fn surface_write(
    texture: &Texture,
    at: [u32; 3],
    data: SurfaceData,
    regs: [u32; 4],
) -> Result<Option<(u64, u32, u128)>> {
    let Some((addr, bytes)) = texture.surface_texel(at)? else {
        return Ok(None);
    };
    let raw = match data {
        SurfaceData::Formatted(_) => match texture.kind {
            TexelKind::Plain(format) => format.encode_registers(regs)?,
            _ => return Err(formatted_depth_access(texture)),
        },
        SurfaceData::Raw(size) => {
            check_raw_size(size, bytes)?;
            regs.iter()
                .enumerate()
                .fold(0u128, |raw, (i, &word)| raw | u128::from(word) << (32 * i))
        }
    };
    Ok(Some((addr, bytes, raw)))
}

/// A raw access must move whole texels.
fn check_raw_size(size: SurfaceSize, texel_bytes: u32) -> Result<()> {
    if size.bytes() == texel_bytes {
        return Ok(());
    }
    Err(Error::Gpu(format!(
        "texture: a raw {}-byte surface access to an image of {texel_bytes}-byte texels",
        size.bytes()
    )))
}

fn formatted_depth_access(texture: &Texture) -> Error {
    Error::Gpu(format!(
        "texture: a formatted surface access to a depth image ({:?}), whose texel no \
         register form describes",
        texture.kind
    ))
}

/// A bindless handle's parsed TIC and TSC.
#[derive(Debug, Clone, Copy)]
pub struct Descriptors {
    pub texture: Texture,
    pub sampler: Sampler,
}

/// Descriptors parsed during one draw or dispatch, keyed by handle; `None` is a null image.
pub type DescriptorCache = crate::IdMap<u32, Option<Descriptors>>;

/// What every sample, gather and load of a null image reads.
pub const NULL_TEXEL: [f32; 4] = [0.0; 4];

/// [`read_image`], or `None` when the TIC entry's address is 0. Eden binds a null
/// view for such an entry (`IsValidEntry`): samples read zero and stores are dropped.
pub fn read_bound_image(ctx: &ExecCtx, addr: u64) -> Result<Option<Texture>> {
    let address_low = ctx.read_u32(addr + 4)?;
    let address_high = ctx.read_u32(addr + 8)? & 0xffff;
    if address_low == 0 && address_high == 0 {
        return Ok(None);
    }
    read_image(ctx, addr).map(Some)
}

/// Resolve a bindless `handle` against the bound TIC/TSC pools; `None` is a null image.
pub fn read_descriptors(
    ctx: &ExecCtx,
    tex_header_pool: u64,
    tex_sampler_pool: u64,
    handle: u32,
) -> Result<Option<Descriptors>> {
    let Some(texture) = read_bound_image(ctx, tex_header_pool + image_id(handle) as u64 * 32)?
    else {
        return Ok(None);
    };
    let mut sampler = read_sampler(ctx, tex_sampler_pool + sampler_id(handle) as u64 * 32)?;
    // Integer textures are always read at the nearest texel.
    if texture.kind.is_integer() {
        sampler.mag_linear = false;
        sampler.min_linear = false;
    }
    Ok(Some(Descriptors { texture, sampler }))
}

/// Resolve a bindless `handle` and sample at normalized `(u, v)`.
pub fn sample(
    ctx: &ExecCtx,
    tex_header_pool: u64,
    tex_sampler_pool: u64,
    handle: u32,
    u: f64,
    v: f64,
    layer: u32,
) -> Result<[f32; 4]> {
    let Some(descriptors) = read_descriptors(ctx, tex_header_pool, tex_sampler_pool, handle)?
    else {
        return Ok(NULL_TEXEL);
    };
    sample_with(
        ctx,
        &descriptors,
        u,
        v,
        layer,
        &RefCell::new(BlockCache::default()),
    )
}

/// A normalized coordinate wrapped into `size` texels.
fn wrap_coord(mode: Wrap, t: f64, size: u32) -> f64 {
    let t = match mode {
        Wrap::Repeat => t - t.floor(),
        Wrap::Mirror => {
            let period = t.rem_euclid(2.0);
            if period > 1.0 {
                2.0 - period
            } else {
                period
            }
        }
        Wrap::ClampToEdge | Wrap::ClampToBorder => t.clamp(0.0, 1.0),
    };
    t * size as f64
}

/// Sample resolved descriptors at normalized `(u, v)` of array layer `layer`, at level 0
/// before the sampler's bias.
pub fn sample_with(
    ctx: &ExecCtx,
    d: &Descriptors,
    u: f64,
    v: f64,
    layer: u32,
    blocks: &RefCell<BlockCache>,
) -> Result<[f32; 4]> {
    sample_lod_with(ctx, d, u, v, layer, Lod::Level(0.0), blocks)
}

/// How many mip levels the sampler reads from `texture`: one without a mip filter, or where
/// the smaller levels are not addressed.
pub fn mip_count(d: &Descriptors) -> u32 {
    if d.sampler.lod.filter == MipFilter::None || d.texture.level(1).is_none() {
        1
    } else {
        d.texture.levels
    }
}

/// The level of detail `lod` asks of a 2D image of `width` by `height` texels.
fn plane_lambda(lod: Lod, width: u32, height: u32) -> f32 {
    match lod {
        Lod::Level(level) => level,
        Lod::Gradient { dx, dy, bias } => {
            let texels = |d: [f32; 3]| [d[0] * width as f32, d[1] * height as f32, 0.0];
            lambda(texels(dx), texels(dy)) + bias
        }
    }
}

/// The level of detail `lod` asks of a cube's face `size` texels a side: the footprint of the
/// direction's derivatives on the face it hits.
fn cube_lambda(lod: Lod, direction: [f32; 3], size: u32) -> f32 {
    let Lod::Gradient { dx, dy, bias } = lod else {
        return plane_lambda(lod, size, size);
    };
    let a = direction.map(f32::abs);
    let major = if a[0] >= a[1] && a[0] >= a[2] {
        0
    } else if a[1] >= a[2] {
        1
    } else {
        2
    };
    let m = direction[major];
    if m == 0.0 {
        return bias;
    }
    let scale = 0.5 * size as f32 / m;
    let on_face = |d: [f32; 3]| {
        let along = |axis: usize| (d[axis] - direction[axis] / m * d[major]) * scale;
        [along((major + 1) % 3), along((major + 2) % 3), 0.0]
    };
    lambda(on_face(dx), on_face(dy)) + bias
}

/// The levels a sample at `level` reads and how far it is from the first to the second.
fn mip_taps(filter: MipFilter, level: f32, levels: u32) -> (u32, u32, f32) {
    match filter {
        MipFilter::Linear => {
            let first = (level.floor().max(0.0) as u32).min(levels - 1);
            (first, (first + 1).min(levels - 1), level - first as f32)
        }
        _ => {
            let nearest = ((level + 0.5).ceil() - 1.0).max(0.0) as u32;
            (nearest.min(levels - 1), 0, 0.0)
        }
    }
}

/// Sample at level `level` of `d`'s image with the filter the sampler gives that level's
/// magnification or minification.
fn sample_level(
    ctx: &ExecCtx,
    d: &Descriptors,
    level: u32,
    (u, v, layer): (f64, f64, u32),
    linear: bool,
    blocks: &RefCell<BlockCache>,
) -> Result<[f32; 4]> {
    let image = match level {
        0 => d.texture,
        _ => d.texture.level(level).unwrap_or(d.texture),
    };
    let px = wrap_coord(d.sampler.wrap_u, u, image.width);
    let py = wrap_coord(d.sampler.wrap_v, v, image.height);
    if linear {
        image.sample_bilinear(px, py, layer, ctx, blocks)
    } else {
        image.sample_point(px, py, layer, ctx, blocks)
    }
}

/// Sample at normalized `(u, v)` of array layer `layer`, in the mip level or levels `lod` and
/// the sampler choose: magnified with the sampler's magnification filter at level 0 or below,
/// minified with its minification filter past it.
pub fn sample_lod_with(
    ctx: &ExecCtx,
    d: &Descriptors,
    u: f64,
    v: f64,
    layer: u32,
    lod: Lod,
    blocks: &RefCell<BlockCache>,
) -> Result<[f32; 4]> {
    let sampler = d.sampler;
    let levels = mip_count(d);
    let lambda = plane_lambda(lod, d.texture.width, d.texture.height);
    let level = sampler.lod.level(lambda, levels);
    let linear = if level > 0.0 {
        sampler.min_linear
    } else {
        sampler.mag_linear
    };
    let (first, second, fraction) = mip_taps(sampler.lod.filter, level, levels);
    // Filtering before the swizzle is equivalent.
    let mut texel = sample_level(ctx, d, first, (u, v, layer), linear, blocks)?;
    if fraction > 0.0 {
        let far = sample_level(ctx, d, second, (u, v, layer), linear, blocks)?;
        for (near, far) in texel.iter_mut().zip(far) {
            *near += (far - *near) * fraction;
        }
    }
    Ok(apply_swizzle(&d.texture, texel))
}

/// The raw level of detail and the level a sample would read, as `tmml` answers them: the level
/// fractional where the sampler blends two levels, a whole one where it picks.
pub fn level_of(d: &Descriptors, lod: Lod, direction: Option<[f32; 3]>) -> [f32; 2] {
    let texture = &d.texture;
    let lambda = match direction {
        Some(direction) => cube_lambda(lod, direction, texture.width),
        None => plane_lambda(lod, texture.width, texture.height),
    };
    let level = d.sampler.lod.level(lambda, mip_count(d));
    let level = match d.sampler.lod.filter {
        MipFilter::Nearest => ((level + 0.5).ceil() - 1.0).max(0.0),
        _ => level,
    };
    [d.sampler.lod.raw(lambda), level]
}

/// Gather post-swizzle channel `component` of the four texels a bilinear sample
/// at `(u, v)` would blend, in `textureGather` order `(u0,v1) (u1,v1) (u1,v0) (u0,v0)`.
pub fn gather_with(
    ctx: &ExecCtx,
    d: &Descriptors,
    u: f64,
    v: f64,
    layer: u32,
    component: usize,
    blocks: &RefCell<BlockCache>,
) -> Result<[f32; 4]> {
    let (texture, sampler) = (&d.texture, d.sampler);
    // The corner can precede the first texel; the sampler's wrap resolves it.
    let x0 = (wrap_coord(sampler.wrap_u, u, texture.width) - 0.5).floor() as i64;
    let y0 = (wrap_coord(sampler.wrap_v, v, texture.height) - 0.5).floor() as i64;
    let at = |x: i64, y: i64| -> Result<f32> {
        let x = wrap_index(sampler.wrap_u, x, texture.width);
        let y = wrap_index(sampler.wrap_v, y, texture.height);
        let texel = texture.texel(x, y, layer, ctx, blocks)?;
        Ok(apply_swizzle(texture, texel)[component & 3])
    };
    Ok([
        at(x0, y0 + 1)?,
        at(x0 + 1, y0 + 1)?,
        at(x0 + 1, y0)?,
        at(x0, y0)?,
    ])
}

/// `tlds`: the texel at integer `(x, y, layer)` of level 0, through the descriptor's swizzle.
/// Outside the image it is zero.
pub fn fetch_with(
    ctx: &ExecCtx,
    d: &Descriptors,
    at: [u32; 3],
    blocks: &RefCell<BlockCache>,
) -> Result<[f32; 4]> {
    let texture = &d.texture;
    let [x, y, layer] = at;
    if x >= texture.width || y >= texture.height || layer >= texture.layers.max(1) {
        return Ok([0.0; 4]);
    }
    Ok(apply_swizzle(
        texture,
        texture.texel(x, y, layer, ctx, blocks)?,
    ))
}

/// A shadow gather: [`gather_with`]'s footprint, each texel's depth compared against
/// `reference` as 1.0 or 0.0.
pub fn gather_compare_with(
    ctx: &ExecCtx,
    d: &Descriptors,
    u: f64,
    v: f64,
    layer: u32,
    reference: f32,
    blocks: &RefCell<BlockCache>,
) -> Result<[f32; 4]> {
    let (texture, sampler) = (&d.texture, d.sampler);
    let compare = sampler.compare.unwrap_or(Compare::Always);
    let x0 = (wrap_coord(sampler.wrap_u, u, texture.width) - 0.5).floor() as i64;
    let y0 = (wrap_coord(sampler.wrap_v, v, texture.height) - 0.5).floor() as i64;
    let at = |x: i64, y: i64| -> Result<f32> {
        let x = wrap_index(sampler.wrap_u, x, texture.width);
        let y = wrap_index(sampler.wrap_v, y, texture.height);
        let depth = texture.texel(x, y, layer, ctx, blocks)?[0];
        Ok(f32::from(u8::from(compare.passes(reference, depth))))
    };
    Ok([
        at(x0, y0 + 1)?,
        at(x0 + 1, y0 + 1)?,
        at(x0 + 1, y0)?,
        at(x0, y0)?,
    ])
}

/// The texel index `i` reads under `mode` when outside `0..size`.
fn wrap_index(mode: Wrap, i: i64, size: u32) -> u32 {
    let size = i64::from(size.max(1));
    let i = match mode {
        Wrap::Repeat => i.rem_euclid(size),
        Wrap::Mirror => {
            let folded = i.rem_euclid(2 * size);
            if folded >= size {
                2 * size - 1 - folded
            } else {
                folded
            }
        }
        Wrap::ClampToEdge | Wrap::ClampToBorder => i.clamp(0, size - 1),
    };
    i as u32
}

/// Sample a 3D image at a normalized third coordinate; linear samplers also
/// filter between slices.
pub fn sample_3d_with(
    ctx: &ExecCtx,
    d: &Descriptors,
    u: f64,
    v: f64,
    w: f64,
    blocks: &RefCell<BlockCache>,
) -> Result<[f32; 4]> {
    let depth = d.texture.layers.max(1);
    let last = depth - 1;
    let t = wrap_coord(d.sampler.wrap_w, w, depth);
    if !d.sampler.mag_linear {
        return sample_with(ctx, d, u, v, (t.max(0.0) as u32).min(last), blocks);
    }
    let t = (t - 0.5).max(0.0);
    let z0 = (t as u32).min(last);
    let z1 = (z0 + 1).min(last);
    let f = (t - z0 as f64) as f32;
    let near = sample_with(ctx, d, u, v, z0, blocks)?;
    if z1 == z0 || f == 0.0 {
        return Ok(near);
    }
    let far = sample_with(ctx, d, u, v, z1, blocks)?;
    let mut out = [0.0f32; 4];
    for i in 0..4 {
        out[i] = near[i] + (far[i] - near[i]) * f;
    }
    Ok(out)
}

/// The face a cube direction hits, in OpenGL's order and signs, and the normalized coordinates on
/// it. A zero direction is the centre of face 0.
fn cube_face(s: f64, t: f64, r: f64) -> (u32, f64, f64) {
    let (face, sc, tc, ma) = if s.abs() >= t.abs() && s.abs() >= r.abs() {
        if s >= 0.0 {
            (0, -r, -t, s)
        } else {
            (1, r, -t, -s)
        }
    } else if t.abs() >= r.abs() {
        if t >= 0.0 {
            (2, s, r, t)
        } else {
            (3, s, -r, -t)
        }
    } else if r >= 0.0 {
        (4, s, -t, r)
    } else {
        (5, -s, -t, -r)
    };
    if ma == 0.0 {
        return (0, 0.5, 0.5);
    }
    (face, (sc / ma + 1.0) * 0.5, (tc / ma + 1.0) * 0.5)
}

/// Which array layer face `face` of cube `cube` is, kept inside the image.
fn cube_layer(d: &Descriptors, cube: u32, face: u32) -> u32 {
    cube.saturating_mul(6)
        .saturating_add(face)
        .min(d.texture.layers.saturating_sub(1))
}

/// Sample a cubemap by direction, with OpenGL's face order and signs. Edge
/// texels clamp inside the face rather than filtering across the seam. `cube`
/// selects a cube of a cube array.
pub fn sample_cube_with(
    ctx: &ExecCtx,
    d: &Descriptors,
    s: f64,
    t: f64,
    r: f64,
    cube: u32,
    blocks: &RefCell<BlockCache>,
) -> Result<[f32; 4]> {
    sample_cube_lod_with(ctx, d, [s, t, r], cube, Lod::Level(0.0), blocks)
}

/// [`sample_cube_with`] in the level `lod` picks.
pub fn sample_cube_lod_with(
    ctx: &ExecCtx,
    d: &Descriptors,
    direction: [f64; 3],
    cube: u32,
    lod: Lod,
    blocks: &RefCell<BlockCache>,
) -> Result<[f32; 4]> {
    let [s, t, r] = direction;
    let (face, u, v) = cube_face(s, t, r);
    let lod = match lod {
        Lod::Gradient { .. } => Lod::Level(cube_lambda(
            lod,
            direction.map(|c| c as f32),
            d.texture.width,
        )),
        level => level,
    };
    sample_lod_with(ctx, d, u, v, cube_layer(d, cube, face), lod, blocks)
}

/// The face `face`'s plane extended past its edge: the face and texel the direction through
/// texel `(x, y)` of `face` hits, with `size` texels a side. A footprint past a corner has no
/// single neighbour; it takes the face the larger overshoot names.
fn cube_neighbour(face: u32, x: i64, y: i64, size: u32) -> (u32, u32, u32) {
    let size = i64::from(size.max(1));
    let (sc, tc) = (
        ((2 * x + 1) as f64) / size as f64 - 1.0,
        ((2 * y + 1) as f64) / size as f64 - 1.0,
    );
    let (s, t, r) = match face {
        0 => (1.0, -tc, -sc),
        1 => (-1.0, -tc, sc),
        2 => (sc, 1.0, tc),
        3 => (sc, -1.0, -tc),
        4 => (sc, -tc, 1.0),
        _ => (-sc, -tc, -1.0),
    };
    let (face, u, v) = cube_face(s, t, r);
    let index = |c: f64| ((c * size as f64) as i64).clamp(0, size - 1) as u32;
    (face, index(u), index(v))
}

/// The four texels `(layer, x, y)` of a gather of a cube direction, in `textureGather` order.
/// A footprint over a face's edge reads the neighbouring face, as a seamless cube does.
fn cube_gather_taps(d: &Descriptors, direction: [f64; 3], cube: u32) -> [(u32, u32, u32); 4] {
    let (face, u, v) = cube_face(direction[0], direction[1], direction[2]);
    let size = d.texture.width;
    let x0 = (u * f64::from(size) - 0.5).floor() as i64;
    let y0 = (v * f64::from(d.texture.height) - 0.5).floor() as i64;
    [(x0, y0 + 1), (x0 + 1, y0 + 1), (x0 + 1, y0), (x0, y0)].map(|(x, y)| {
        let (face, x, y) = cube_neighbour(face, x, y, size);
        (cube_layer(d, cube, face), x, y)
    })
}

/// [`gather_with`] of a cube direction.
pub fn gather_cube_with(
    ctx: &ExecCtx,
    d: &Descriptors,
    direction: [f64; 3],
    cube: u32,
    component: usize,
    blocks: &RefCell<BlockCache>,
) -> Result<[f32; 4]> {
    let mut out = [0.0; 4];
    for (value, (layer, x, y)) in out.iter_mut().zip(cube_gather_taps(d, direction, cube)) {
        let texel = d.texture.texel(x, y, layer, ctx, blocks)?;
        *value = apply_swizzle(&d.texture, texel)[component & 3];
    }
    Ok(out)
}

/// [`gather_compare_with`] of a cube direction.
pub fn gather_compare_cube_with(
    ctx: &ExecCtx,
    d: &Descriptors,
    direction: [f64; 3],
    cube: u32,
    reference: f32,
    blocks: &RefCell<BlockCache>,
) -> Result<[f32; 4]> {
    let compare = d.sampler.compare.unwrap_or(Compare::Always);
    let mut out = [0.0; 4];
    for (value, (layer, x, y)) in out.iter_mut().zip(cube_gather_taps(d, direction, cube)) {
        let depth = d.texture.texel(x, y, layer, ctx, blocks)?[0];
        *value = f32::from(u8::from(compare.passes(reference, depth)));
    }
    Ok(out)
}

/// A shadow sample: compare each texel against `reference`, then filter the
/// results (PCF). Returns `[c, c, c, 1.0]` without the image swizzle, like
/// Eden's `texture_fetch_swizzled`.
pub fn sample_compare_with(
    ctx: &ExecCtx,
    d: &Descriptors,
    u: f64,
    v: f64,
    layer: u32,
    reference: f32,
    blocks: &RefCell<BlockCache>,
) -> Result<[f32; 4]> {
    let (image, sampler) = (&d.texture, d.sampler);
    // `texs.dc` asks for a comparison even when the sampler enables none.
    let compare = sampler.compare.unwrap_or(Compare::Always);
    let px = wrap_coord(sampler.wrap_u, u, image.width);
    let py = wrap_coord(sampler.wrap_v, v, image.height);
    let tap = |x: u32, y: u32| -> Result<[f32; 4]> {
        let depth = image.texel(x, y, layer, ctx, blocks)?[0];
        let passed = f32::from(u8::from(compare.passes(reference, depth)));
        Ok([passed, passed, passed, 1.0])
    };
    if sampler.mag_linear {
        crate::gpu::surface::bilinear(px, py, tap)
    } else {
        tap(px.max(0.0) as u32, py.max(0.0) as u32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::syncpt::Host1x;
    use crate::gpu::vmm::{AddressSpace, SMALL_PAGE_SIZE};
    use crate::mem::Memory;

    /// The identity swizzle in TIC dword 0.
    const IDENTITY_SWIZZLE: u32 = (2 << 19) | (3 << 22) | (4 << 25) | (5 << 28);
    /// `TextureType_2D` in dword4.
    const TYPE_2D: u32 = 1 << 23;

    #[test]
    fn a_cube_texel_past_a_face_edge_lies_on_the_neighbouring_face() {
        // Faces in GL order: +x, -x, +y, -y, +z, -z; the rows are 8 texels of 8.
        assert_eq!(cube_neighbour(4, 2, 5, 8), (4, 2, 5), "inside stays put");
        assert_eq!(
            cube_neighbour(4, 8, 3, 8),
            (0, 0, 3),
            "+z right edge, onto +x"
        );
        assert_eq!(
            cube_neighbour(4, -1, 3, 8),
            (1, 7, 3),
            "+z left edge, onto -x"
        );
        assert_eq!(
            cube_neighbour(0, -1, 3, 8),
            (4, 7, 3),
            "+x left edge, onto +z"
        );
        assert_eq!(cube_neighbour(4, 3, -1, 8).0, 2, "+z top edge, onto +y");
        assert_eq!(cube_neighbour(4, 3, 8, 8).0, 3, "+z bottom edge, onto -y");
    }

    fn harness() -> (Memory, AddressSpace, u64) {
        let mem = Memory::new();
        mem.map_zero(0x8000_0000, 0x2000).unwrap();
        let mut vmm = AddressSpace::new();
        let base = vmm
            .map(0x8000_0000, 0x2000, 1, 0, SMALL_PAGE_SIZE, 0, 0)
            .unwrap();
        (mem, vmm, base)
    }

    #[test]
    fn reads_a_pitch_a8b8g8r8_unorm_tic() {
        let (mut mem, vmm, base) = harness();
        let tex_addr = base + 0x400;
        // dword0: COMPONENTS_SIZES=A8B8G8R8(0x08), R_DATA_TYPE=UNORM(2)@bit7.
        vmm.write_u32(&mem, base, 0x08 | (2 << 7) | IDENTITY_SWIZZLE)
            .unwrap();
        // dword1: pitch-aligned low address bits (32B units).
        vmm.write_u32(&mem, base + 4, ((tex_addr as u32) >> 5) << 5)
            .unwrap();
        // dword2: HEADER_VERSION=PITCH(2)@bits21-23, plus address hi16.
        vmm.write_u32(&mem, base + 8, ((tex_addr >> 32) as u32) | (2 << 21))
            .unwrap();
        // dword3: pitch = 64 bytes, in 32B units -> 2.
        vmm.write_u32(&mem, base + 12, 2).unwrap();
        // dword4: width - 1 = 15 (width 16).
        vmm.write_u32(&mem, base + 16, 15 | TYPE_2D).unwrap();
        // dword5: height - 1 = 7 (height 8).
        vmm.write_u32(&mem, base + 20, 7).unwrap();

        let mut host1x = Host1x::new();
        let mut stats = Default::default();
        let ctx = ExecCtx {
            mem: &mut mem,
            vmm: &vmm,
            as_id: 0,
            host1x: &mut host1x,
            stats: &mut stats,
            trace: false,
        };
        let image = read_image(&ctx, base).unwrap();
        assert_eq!(image.addr, tex_addr);
        assert_eq!(image.width, 16);
        assert_eq!(image.height, 8);
        assert_eq!(image.layout, Layout::Pitch { pitch: 64 });
    }

    #[test]
    fn a_float_depth_surface_samples_as_one_float_channel() {
        const FLOAT: u32 = 7;
        assert_eq!(
            texel_kind_for(0x2f, FLOAT).unwrap(),
            texel_kind_for(0x0f, FLOAT).unwrap(),
        );
    }

    #[test]
    fn a_g24r8_texture_samples_as_stencil_and_depth() {
        const UINT: u32 = 4;
        assert_eq!(
            texel_kind_for(0x0e, UINT).unwrap(),
            texel_kind_for(0x29, UINT).unwrap(),
        );
    }

    #[test]
    fn a_16_bit_depth_surface_samples_as_one_normalized_channel() {
        const UNORM: u32 = 2;
        assert_eq!(
            texel_kind_for(0x3a, UNORM).unwrap(),
            texel_kind_for(0x1b, UNORM).unwrap(),
        );
    }

    /// TIC entry 0, all zeros, samples as Eden's null view; an entry with an address and no
    /// known format is still refused.
    #[test]
    fn a_tic_entry_with_no_address_is_a_null_image() {
        use crate::gpu::shader::sources::MemoryTextures;
        use switch_shader::interp::TextureSource;
        let (mut mem, vmm, base) = harness();
        let tic_pool = base;
        let tsc_pool = base + 0x100;
        let mut host1x = Host1x::new();
        let mut stats = Default::default();
        let ctx = ExecCtx {
            mem: &mut mem,
            vmm: &vmm,
            as_id: 0,
            host1x: &mut host1x,
            stats: &mut stats,
            trace: false,
        };
        assert!(read_bound_image(&ctx, tic_pool).unwrap().is_none());
        assert!(read_descriptors(&ctx, tic_pool, tsc_pool, 0)
            .unwrap()
            .is_none());

        let descriptors = RefCell::new(DescriptorCache::default());
        let blocks = RefCell::new(BlockCache::default());
        let textures = MemoryTextures {
            ctx: &ctx,
            tex_header_pool: tic_pool,
            tex_sampler_pool: tsc_pool,
            descriptors: &descriptors,
            blocks: &blocks,
            surface_stores: None,
        };
        assert_eq!(textures.sample(0, 0.5, 0.5, 0).unwrap(), NULL_TEXEL);
        assert_eq!(textures.sample_cube(0, 1.0, 0.0, 0.0).unwrap(), NULL_TEXEL);
        assert_eq!(textures.gather(0, 0.5, 0.5, 0, 0).unwrap(), NULL_TEXEL);
        assert_eq!(textures.dimensions(0).unwrap(), [0; 4]);

        ctx.vmm.write_u32(ctx.mem, tic_pool + 4, 0x1000).unwrap();
        let refused = read_bound_image(&ctx, tic_pool).unwrap_err().to_string();
        assert!(refused.contains("R_DATA_TYPE 0"), "{refused}");
    }

    /// A swizzle's one is one in the texel's own type: integer bits for an integer format.
    #[test]
    fn a_swizzled_one_is_the_integer_for_an_integer_texel() {
        let (mut mem, vmm, base) = harness();
        let one_int = (2 << 19) | (0 << 22) | (6 << 25) | (7 << 28);
        let read = |mem: &mut Memory, word0: u32| {
            for (i, word) in [word0, 0x400, 2 << 21, 0, 1 << 23, 0, 0, 0]
                .iter()
                .enumerate()
            {
                vmm.write_u32(mem, base + i as u64 * 4, *word).unwrap();
            }
            let mut host1x = Host1x::new();
            let mut stats = Default::default();
            let ctx = ExecCtx {
                mem,
                vmm: &vmm,
                as_id: 0,
                host1x: &mut host1x,
                stats: &mut stats,
                trace: false,
            };
            let texture = read_image(&ctx, base).unwrap();
            apply_swizzle(&texture, [f32::from_bits(9), 0.0, 0.0, 0.0])
        };
        // R32 of UINT, then of FLOAT.
        let integer = read(&mut mem, 0x0f | 4 << 7 | one_int);
        assert_eq!(integer.map(f32::to_bits), [9, 0, 1, 1]);
        let float = read(&mut mem, 0x0f | 7 << 7 | one_int);
        assert_eq!(
            float.map(f32::to_bits),
            [9, 0, 1.0f32.to_bits(), 1.0f32.to_bits()]
        );
    }

    /// A texel fetch of a smaller level reads that level's texels, and past the chain reads zero.
    #[test]
    fn a_texel_fetch_reads_the_level_it_names() {
        use crate::gpu::shader::sources::MemoryTextures;
        use switch_shader::interp::TextureSource;
        let (mut mem, vmm, base) = harness();
        let (tic_pool, tsc_pool, tex_addr) = (base, base + 0x100, base + 0x400);
        // 16x16 block-linear R32 float, one GOB high, two levels.
        let tic = [
            0x0f | 7 << 7 | IDENTITY_SWIZZLE,
            tex_addr as u32,
            (tex_addr >> 32) as u32 | 3 << 21,
            1 << 28,
            15 | 1 << 23,
            15,
            0,
            0,
        ];
        for (i, word) in tic.iter().enumerate() {
            vmm.write_u32(&mem, tic_pool + i as u64 * 4, *word).unwrap();
        }
        let mut host1x = Host1x::new();
        let mut stats = Default::default();
        let ctx = ExecCtx {
            mem: &mut mem,
            vmm: &vmm,
            as_id: 0,
            host1x: &mut host1x,
            stats: &mut stats,
            trace: false,
        };
        let image = read_bound_image(&ctx, tic_pool).unwrap().unwrap();
        let level = image.level(1).unwrap();
        for (from, to, value) in [
            (image.addr, level.addr, 0.25f32),
            (level.addr, level.addr + 0x200, 0.75),
        ] {
            for at in (from..to).step_by(4) {
                ctx.vmm.write_u32(ctx.mem, at, value.to_bits()).unwrap();
            }
        }
        let descriptors = RefCell::new(DescriptorCache::default());
        let blocks = RefCell::new(BlockCache::default());
        let textures = MemoryTextures {
            ctx: &ctx,
            tex_header_pool: tic_pool,
            tex_sampler_pool: tsc_pool,
            descriptors: &descriptors,
            blocks: &blocks,
            surface_stores: None,
        };
        assert_eq!(textures.fetch_level(0, [9, 9, 0], 0).unwrap()[0], 0.25);
        assert_eq!(textures.fetch_level(0, [5, 6, 0], 1).unwrap()[0], 0.75);
        assert_eq!(textures.fetch_level(0, [9, 0, 0], 1).unwrap(), [0.0; 4]);
        assert_eq!(textures.fetch_level(0, [0, 0, 0], 2).unwrap(), [0.0; 4]);
    }

    /// A TSC's mip filter, bias and level range read from its second and third words.
    #[test]
    fn a_sampler_reads_its_mip_filter_bias_and_level_range() {
        let (mut mem, vmm, base) = harness();
        // Linear mips, a bias of -0.5 (13-bit two's complement 0x1f80), levels 1.0 to 3.5.
        let w1 = 2 | 2 << 4 | 3 << 6 | 0x1f80 << 12;
        vmm.write_u32(&mem, base + 4, w1).unwrap();
        vmm.write_u32(&mem, base + 8, 0x100 | 0x380 << 12).unwrap();
        let mut host1x = Host1x::new();
        let mut stats = Default::default();
        let ctx = ExecCtx {
            mem: &mut mem,
            vmm: &vmm,
            as_id: 0,
            host1x: &mut host1x,
            stats: &mut stats,
            trace: false,
        };
        let sampler = read_sampler(&ctx, base).unwrap();
        assert_eq!(
            sampler.lod,
            LodRange {
                filter: MipFilter::Linear,
                bias: -128,
                min: 256,
                max: 896,
            }
        );
        // Filter 1 is none and 2 nearest.
        vmm.write_u32(ctx.mem, base + 4, 1 << 6).unwrap();
        assert_eq!(
            read_sampler(&ctx, base).unwrap().lod.filter,
            MipFilter::None
        );
        vmm.write_u32(ctx.mem, base + 4, 2 << 6).unwrap();
        assert_eq!(
            read_sampler(&ctx, base).unwrap().lod.filter,
            MipFilter::Nearest
        );
    }

    /// Level 0 of a 16x16 image holds 0.25 and level 1 holds 0.75; the sampler and the sample's
    /// own LOD choose between them.
    #[test]
    fn a_sample_reads_the_mip_levels_its_lod_and_sampler_choose() {
        use crate::gpu::shader::sources::MemoryTextures;
        use switch_shader::interp::{SampleAt, TextureSource};
        let (mut mem, vmm, base) = harness();
        let (tic_pool, tsc_pool, tex_addr) = (base, base + 0x100, base + 0x400);
        let tic = [
            0x0f | 7 << 7 | IDENTITY_SWIZZLE,
            tex_addr as u32,
            (tex_addr >> 32) as u32 | 3 << 21,
            1 << 28,
            15 | 1 << 23,
            15,
            0,
            0,
        ];
        for (i, word) in tic.iter().enumerate() {
            vmm.write_u32(&mem, tic_pool + i as u64 * 4, *word).unwrap();
        }
        let mut host1x = Host1x::new();
        let mut stats = Default::default();
        let ctx = ExecCtx {
            mem: &mut mem,
            vmm: &vmm,
            as_id: 0,
            host1x: &mut host1x,
            stats: &mut stats,
            trace: false,
        };
        let image = read_bound_image(&ctx, tic_pool).unwrap().unwrap();
        let level = image.level(1).unwrap();
        for (from, to, value) in [
            (image.addr, level.addr, 0.25f32),
            (level.addr, level.addr + 0x200, 0.75),
        ] {
            for at in (from..to).step_by(4) {
                ctx.vmm.write_u32(ctx.mem, at, value.to_bits()).unwrap();
            }
        }
        // Clamped, nearest texels, and the mip filter (1 none, 2 nearest, 3 linear), bias in
        // 1/256 and level range in 1/256.
        let sample = |mip: u32, bias: u32, min: u32, max: u32, lod: Lod| {
            vmm.write_u32(ctx.mem, tsc_pool, 2 | 2 << 3).unwrap();
            vmm.write_u32(ctx.mem, tsc_pool + 4, 1 | 1 << 4 | mip << 6 | bias << 12)
                .unwrap();
            vmm.write_u32(ctx.mem, tsc_pool + 8, min | max << 12)
                .unwrap();
            let descriptors = RefCell::new(DescriptorCache::default());
            let blocks = RefCell::new(BlockCache::default());
            let textures = MemoryTextures {
                ctx: &ctx,
                tex_header_pool: tic_pool,
                tex_sampler_pool: tsc_pool,
                descriptors: &descriptors,
                blocks: &blocks,
                surface_stores: None,
            };
            let at = SampleAt::Plane {
                u: 0.5,
                v: 0.5,
                layer: 0,
            };
            (
                textures.sample_at(0, at, lod).unwrap()[0],
                textures.level_at(0, at, lod).unwrap(),
                textures.dimensions(0).unwrap()[3],
            )
        };
        let all = (0, 0, 0xfff);
        let linear = |lod| sample(3, all.0, all.1, all.2, lod);
        assert_eq!(linear(Lod::Level(0.0)), (0.25, [0.0, 0.0], 2));
        assert_eq!(linear(Lod::Level(1.0)), (0.75, [1.0, 1.0], 2));
        assert_eq!(linear(Lod::Level(0.5)), (0.5, [0.5, 0.5], 2));
        assert_eq!(linear(Lod::Level(0.25)), (0.375, [0.25, 0.25], 2));
        assert_eq!(
            linear(Lod::Level(5.0)).0,
            0.75,
            "past the chain is its last level"
        );
        assert_eq!(linear(Lod::Level(-3.0)).0, 0.25);

        // A footprint of two texels is level 1; one texel level 0; a bias moves it.
        let footprint = |texels: f32, bias: f32| Lod::Gradient {
            dx: [texels / 16.0, 0.0, 0.0],
            dy: [0.0, texels / 16.0, 0.0],
            bias,
        };
        assert_eq!(linear(footprint(2.0, 0.0)).0, 0.75);
        assert_eq!(linear(footprint(1.0, 0.0)).0, 0.25);
        assert_eq!(linear(footprint(2.0, -1.0)).0, 0.25);
        assert_eq!(
            linear(footprint(0.0, 0.0)).0,
            0.25,
            "no footprint is level 0"
        );
        // The longer of the two edges decides.
        let skewed = Lod::Gradient {
            dx: [2.0 / 16.0, 0.0, 0.0],
            dy: [0.0, 1.0 / 16.0, 0.0],
            bias: 0.0,
        };
        assert_eq!(linear(skewed).0, 0.75);

        // Nearest rounds half down.
        let nearest = |lod| sample(2, 0, 0, 0xfff, lod);
        assert_eq!(nearest(Lod::Level(0.5)), (0.25, [0.5, 0.0], 2));
        assert_eq!(nearest(Lod::Level(0.75)), (0.75, [0.75, 1.0], 2));
        // No mip filter reads level 0 whatever the LOD, and the image has one level.
        assert_eq!(
            sample(1, 0, 0, 0xfff, Lod::Level(1.0)),
            (0.25, [0.0, 0.0], 1)
        );
        // The raw level of detail is before the range and the chain clamp, after the bias.
        assert_eq!(linear(Lod::Level(5.0)).1, [5.0, 1.0]);
        assert_eq!(sample(3, 256, 0, 0xfff, Lod::Level(0.5)).1, [1.5, 1.0]);

        // The sampler's bias and range apply to the sample's level.
        assert_eq!(sample(3, 256, 0, 0xfff, Lod::Level(0.0)).0, 0.75);
        assert_eq!(
            sample(3, 0x1f00, 0, 0xfff, Lod::Level(1.0)).0,
            0.25,
            "bias -1"
        );
        assert_eq!(sample(3, 0, 256, 0xfff, Lod::Level(0.0)).0, 0.75, "min 1");
        assert_eq!(sample(3, 0, 0, 0, Lod::Level(1.0)).0, 0.25, "max 0");
    }

    /// A cube's footprint is the direction's change over the face it hits, in texels: half the face's
    /// size for a change of 1 in a minor axis at unit distance.
    #[test]
    fn a_cube_sample_reads_the_level_of_its_footprint_on_a_face() {
        let gradient = |dx: [f32; 3], dy: [f32; 3]| Lod::Gradient { dx, dy, bias: 0.0 };
        let still = [0.0; 3];
        // Along +z, a step of 0.125 in s is 0.125 * 64 / 2 = 4 texels on a 64-texel face.
        let look = [0.0, 0.0, 1.0];
        assert_eq!(
            cube_lambda(gradient([0.125, 0.0, 0.0], still), look, 64),
            2.0
        );
        assert_eq!(
            cube_lambda(gradient(still, [0.0, 0.125, 0.0]), look, 64),
            2.0
        );
        assert_eq!(
            cube_lambda(gradient([0.125, 0.0, 0.0], [0.0, 0.0625, 0.0]), look, 64),
            2.0
        );
        // Moving along the axis it looks down changes nothing on the face.
        assert_eq!(
            cube_lambda(gradient([0.0, 0.0, 0.5], still), look, 64),
            -128.0
        );
        // Off the axis, moving toward the face's plane slides the point across it: 0.5 * 1 * 32.
        let slanted = [0.5, 0.0, 1.0];
        assert_eq!(
            cube_lambda(gradient([0.0, 0.0, 1.0], still), slanted, 64),
            4.0
        );
        // The face is the one the larger component names, so the same step reads another there.
        let sideways = [1.0, 0.0, 0.5];
        assert_eq!(
            cube_lambda(gradient([0.0, 0.125, 0.0], still), sideways, 64),
            2.0
        );
        // An explicit level and a bias pass through.
        assert_eq!(cube_lambda(Lod::Level(1.5), look, 64), 1.5);
        let biased = Lod::Gradient {
            dx: [0.125, 0.0, 0.0],
            dy: still,
            bias: -1.0,
        };
        assert_eq!(cube_lambda(biased, look, 64), 1.0);
    }

    /// `S8D24` as an unsigned integer: stencil bits and unorm depth, never blended.
    #[test]
    fn an_integer_stencil_texture_reads_the_nearest_texel_bits() {
        let (mut mem, vmm, base) = harness();
        let tic_addr = base;
        let tsc_addr = base + 0x100;
        let tex_addr = base + 0x400;

        const UINT: u32 = 4;
        vmm.write_u32(&mem, tic_addr, 0x29 | (UINT << 7) | IDENTITY_SWIZZLE)
            .unwrap();
        vmm.write_u32(&mem, tic_addr + 4, ((tex_addr as u32) >> 5) << 5)
            .unwrap();
        vmm.write_u32(&mem, tic_addr + 8, ((tex_addr >> 32) as u32) | (2 << 21))
            .unwrap();
        vmm.write_u32(&mem, tic_addr + 12, 1).unwrap();
        vmm.write_u32(&mem, tic_addr + 16, 1 | TYPE_2D).unwrap();
        vmm.write_u32(&mem, tic_addr + 20, 0).unwrap();
        // Left: stencil 3, depth 0. Right: stencil 200, depth 1.
        vmm.write_u32(&mem, tex_addr, 3).unwrap();
        vmm.write_u32(&mem, tex_addr + 4, 0xffff_ff00 | 200)
            .unwrap();
        // Linear on both filters, clamped.
        vmm.write_u32(&mem, tsc_addr, 2 | (2 << 3)).unwrap();
        vmm.write_u32(&mem, tsc_addr + 4, 2 | (2 << 4)).unwrap();

        let mut host1x = Host1x::new();
        let mut stats = Default::default();
        let ctx = ExecCtx {
            mem: &mut mem,
            vmm: &vmm,
            as_id: 0,
            host1x: &mut host1x,
            stats: &mut stats,
            trace: false,
        };
        let d = read_descriptors(&ctx, tic_addr, tsc_addr, 0)
            .unwrap()
            .unwrap();
        let blocks = RefCell::new(BlockCache::default());
        let left = sample_with(&ctx, &d, 0.45, 0.5, 0, &blocks).unwrap();
        assert_eq!(left[0].to_bits(), 3);
        assert_eq!(left[1], 0.0);
        let right = sample_with(&ctx, &d, 0.55, 0.5, 0, &blocks).unwrap();
        assert_eq!(right[0].to_bits(), 200);
        assert_eq!(right[1], 1.0);
    }

    /// An environment cube array: 11 cubes of 64x64 `R11G11B10F`
    /// faces with seven mips, 0x6000 apart (0x4000 with one level).
    #[test]
    fn a_mipmapped_cube_array_keeps_each_faces_mip_chain_in_its_layer() {
        const TIC: [u32; 8] = [
            0x78d7ffa1, 0x5f400000, 0x00600003, 0x60070018, 0xec00003f, 0x800a003f, 0x03000000,
            0x00000060,
        ];
        let (mut mem, vmm, base) = harness();
        let read = |mem: &Memory, words: [u32; 8]| {
            for (i, word) in words.iter().enumerate() {
                vmm.write_u32(mem, base + i as u64 * 4, *word).unwrap();
            }
            let mut host1x = Host1x::new();
            let mut stats = Default::default();
            let ctx = ExecCtx {
                mem,
                vmm: &vmm,
                as_id: 0,
                host1x: &mut host1x,
                stats: &mut stats,
                trace: false,
            };
            read_image(&ctx, base).unwrap()
        };
        let image = read(&mut mem, TIC);
        assert_eq!((image.width, image.height, image.layers), (64, 64, 66));
        assert_eq!(image.layer_stride, 0x6000);

        // The same image with one level.
        let mut one_level = TIC;
        one_level[3] &= 0x0fff_ffff;
        assert_eq!(read(&mut mem, one_level).layer_stride, 0x4000);

        // Level 1 follows level 0's 0x4000 bytes in each face, a layer stride apart as before.
        let level = image.level(1).unwrap();
        assert_eq!(level.addr, image.addr + 0x4000);
        assert_eq!((level.width, level.height, level.layers), (32, 32, 66));
        assert_eq!(
            (level.layer_stride, level.levels),
            (0x6000, image.levels - 1)
        );
        assert!(image.level(image.levels).is_none());
    }

    /// A BC1 block with equal endpoints decodes to one flat colour.
    fn flat_bc1_block(rgb565: u16) -> u64 {
        rgb565 as u64 | ((rgb565 as u64) << 16)
    }

    const RED: u16 = 0xF800;
    const GREEN: u16 = 0x07E0;
    const BLUE: u16 = 0x001F;
    const WHITE: u16 = 0xFFFF;

    /// Write a BC1 TIC for a `width` x `height` texel image at `tex_addr`.
    fn write_bc1_tic(
        mem: &Memory,
        vmm: &AddressSpace,
        tic_addr: u64,
        tex_addr: u64,
        width: u32,
        height: u32,
        pitch_bytes: Option<u32>,
    ) {
        // COMPONENTS_SIZES = DXT1 (0x24), R_DATA_TYPE = UNORM.
        vmm.write_u32(mem, tic_addr, 0x24 | (2 << 7) | IDENTITY_SWIZZLE)
            .unwrap();
        match pitch_bytes {
            Some(pitch) => {
                vmm.write_u32(mem, tic_addr + 4, ((tex_addr as u32) >> 5) << 5)
                    .unwrap();
                vmm.write_u32(mem, tic_addr + 8, ((tex_addr >> 32) as u32) | (2 << 21))
                    .unwrap();
                vmm.write_u32(mem, tic_addr + 12, pitch / 32).unwrap();
            }
            None => {
                vmm.write_u32(mem, tic_addr + 4, ((tex_addr as u32) >> 9) << 9)
                    .unwrap();
                vmm.write_u32(mem, tic_addr + 8, ((tex_addr >> 32) as u32) | (3 << 21))
                    .unwrap();
                vmm.write_u32(mem, tic_addr + 12, 0).unwrap(); // block_height_gobs = 1
            }
        }
        vmm.write_u32(mem, tic_addr + 16, (width - 1) | TYPE_2D)
            .unwrap();
        vmm.write_u32(mem, tic_addr + 20, height - 1).unwrap();
    }

    /// Four 4x4 BC1 blocks across a 16-texel row sit at 8-byte steps.
    #[test]
    fn a_pitch_bc1_texture_is_addressed_in_blocks() {
        let (mut mem, vmm, base) = harness();
        let tic_addr = base;
        let tex_addr = base + 0x400;
        write_bc1_tic(&mem, &vmm, tic_addr, tex_addr, 16, 8, Some(32));

        // Row 0: red, green, blue, white. Row 1 starts one 32-byte pitch on.
        for (i, colour) in [RED, GREEN, BLUE, WHITE].into_iter().enumerate() {
            vmm.write_u64(&mem, tex_addr + i as u64 * 8, flat_bc1_block(colour))
                .unwrap();
        }
        vmm.write_u64(&mem, tex_addr + 32, flat_bc1_block(GREEN))
            .unwrap();

        let mut host1x = Host1x::new();
        let mut stats = Default::default();
        let ctx = ExecCtx {
            mem: &mut mem,
            vmm: &vmm,
            as_id: 0,
            host1x: &mut host1x,
            stats: &mut stats,
            trace: false,
        };
        let texture = read_image(&ctx, tic_addr).unwrap();
        assert_eq!(texture.kind, TexelKind::Block(Codec::Bc1));
        assert_eq!(texture.width, 16);

        // Every texel of a block reads as that block's colour.
        assert_eq!(
            texture.texel_cached(0, 0, 0, &ctx).unwrap(),
            [1.0, 0.0, 0.0, 1.0]
        );
        assert_eq!(
            texture.texel_cached(3, 3, 0, &ctx).unwrap(),
            [1.0, 0.0, 0.0, 1.0]
        );
        assert_eq!(
            texture.texel_cached(4, 0, 0, &ctx).unwrap(),
            [0.0, 1.0, 0.0, 1.0]
        );
        assert_eq!(
            texture.texel_cached(8, 2, 0, &ctx).unwrap(),
            [0.0, 0.0, 1.0, 1.0]
        );
        assert_eq!(
            texture.texel_cached(15, 3, 0, &ctx).unwrap(),
            [1.0, 1.0, 1.0, 1.0]
        );
        // The next block *row* is one pitch on, not one block on.
        assert_eq!(
            texture.texel_cached(0, 4, 0, &ctx).unwrap(),
            [0.0, 1.0, 0.0, 1.0]
        );
    }

    /// Swizzled: a GOB holds eight block rows, not eight texel rows.
    #[test]
    fn a_block_linear_bc1_texture_swizzles_in_blocks() {
        use crate::gpu::surface::block_linear_offset;
        let (mut mem, vmm, base) = harness();
        let tic_addr = base;
        let tex_addr = base + 0x600; // 512-byte aligned, as BLOCKLINEAR requires
        write_bc1_tic(&mem, &vmm, tic_addr, tex_addr, 16, 8, None);

        let width_bytes = 4 * 8; // four blocks per row, eight bytes each
        let place = |mem: &Memory, bx: u32, by: u32, colour: u16| {
            let at = block_linear_offset(bx * 8, by, width_bytes, 1);
            vmm.write_u64(mem, tex_addr + at as u64, flat_bc1_block(colour))
                .unwrap();
        };
        place(&mut mem, 0, 0, RED);
        place(&mut mem, 3, 0, WHITE);
        place(&mut mem, 0, 1, BLUE);

        let mut host1x = Host1x::new();
        let mut stats = Default::default();
        let ctx = ExecCtx {
            mem: &mut mem,
            vmm: &vmm,
            as_id: 0,
            host1x: &mut host1x,
            stats: &mut stats,
            trace: false,
        };
        let texture = read_image(&ctx, tic_addr).unwrap();
        assert_eq!(
            texture.layout,
            Layout::BlockLinear {
                block_height_gobs: 1,
                block_depth_gobs: 1,
            }
        );
        assert_eq!(
            texture.texel_cached(1, 1, 0, &ctx).unwrap(),
            [1.0, 0.0, 0.0, 1.0]
        );
        assert_eq!(
            texture.texel_cached(13, 2, 0, &ctx).unwrap(),
            [1.0, 1.0, 1.0, 1.0]
        );
        assert_eq!(
            texture.texel_cached(2, 5, 0, &ctx).unwrap(),
            [0.0, 0.0, 1.0, 1.0]
        );
    }

    /// sRGB decoding, and an 8x5 ASTC footprint addressed in blocks.
    #[test]
    fn an_astc_texture_is_addressed_by_its_own_footprint() {
        let (mut mem, vmm, base) = harness();
        let tic_addr = base;
        let tex_addr = base + 0x400;
        // COMPONENTS_SIZES = ASTC_2D_8X5 (0x55), UNORM, pitch layout.
        vmm.write_u32(&mem, tic_addr, 0x55 | (2 << 7) | IDENTITY_SWIZZLE)
            .unwrap();
        vmm.write_u32(&mem, tic_addr + 4, ((tex_addr as u32) >> 5) << 5)
            .unwrap();
        vmm.write_u32(&mem, tic_addr + 8, ((tex_addr >> 32) as u32) | (2 << 21))
            .unwrap();
        vmm.write_u32(&mem, tic_addr + 12, 1).unwrap(); // pitch 32 bytes = two blocks
        vmm.write_u32(&mem, tic_addr + 16, 15 | TYPE_2D).unwrap(); // width 16
        vmm.write_u32(&mem, tic_addr + 20, 9).unwrap(); // height 10

        // Void-extent blocks: one flat colour each.
        let place = |mem: &Memory, at: u64, r: u16, g: u16, b: u16| {
            let low: u64 =
                0x1FC | (0x1FFF << 12) | (0x1FFF << 25) | (0x1FFF << 38) | (0x1FFF << 51);
            let high: u64 =
                r as u64 | ((g as u64) << 16) | ((b as u64) << 32) | ((0xFFFFu64) << 48);
            vmm.write_u64(mem, tex_addr + at, low).unwrap();
            vmm.write_u64(mem, tex_addr + at + 8, high).unwrap();
        };
        place(&mut mem, 0, 65535, 0, 0); // block (0, 0) red
        place(&mut mem, 16, 0, 65535, 0); // block (1, 0) green
        place(&mut mem, 32, 0, 0, 65535); // block (0, 1) blue
        place(&mut mem, 48, 65535, 65535, 65535); // block (1, 1) white

        let mut host1x = Host1x::new();
        let mut stats = Default::default();
        let ctx = ExecCtx {
            mem: &mut mem,
            vmm: &vmm,
            as_id: 0,
            host1x: &mut host1x,
            stats: &mut stats,
            trace: false,
        };
        let texture = read_image(&ctx, tic_addr).unwrap();
        assert_eq!(
            texture.kind,
            TexelKind::Block(Codec::Astc {
                width: 8,
                height: 5
            })
        );

        assert_eq!(
            texture.texel_cached(0, 0, 0, &ctx).unwrap(),
            [1.0, 0.0, 0.0, 1.0]
        );
        assert_eq!(
            texture.texel_cached(7, 4, 0, &ctx).unwrap(),
            [1.0, 0.0, 0.0, 1.0],
            "last texel of it"
        );
        assert_eq!(
            texture.texel_cached(8, 0, 0, &ctx).unwrap(),
            [0.0, 1.0, 0.0, 1.0],
            "next block across"
        );
        // Row 5 is the second block row of a 5-tall footprint.
        assert_eq!(
            texture.texel_cached(0, 5, 0, &ctx).unwrap(),
            [0.0, 0.0, 1.0, 1.0]
        );
        assert_eq!(
            texture.texel_cached(15, 9, 0, &ctx).unwrap(),
            [1.0, 1.0, 1.0, 1.0]
        );
    }

    #[test]
    fn an_srgb_texture_samples_in_linear_light() {
        let (mut mem, vmm, base) = harness();
        let tic_addr = base;
        let tex_addr = base + 0x400;
        write_bc1_tic(&mem, &vmm, tic_addr, tex_addr, 16, 8, Some(32));
        // Mid grey: 0x8410 is RGB565's closest to 50% in every channel.
        vmm.write_u64(&mem, tex_addr, flat_bc1_block(0x8410))
            .unwrap();

        let mut host1x = Host1x::new();
        let mut stats = Default::default();
        let ctx = ExecCtx {
            mem: &mut mem,
            vmm: &vmm,
            as_id: 0,
            host1x: &mut host1x,
            stats: &mut stats,
            trace: false,
        };
        let linear = read_image(&ctx, tic_addr).unwrap();
        assert!(!linear.srgb);
        let plain = linear.texel_cached(0, 0, 0, &ctx).unwrap()[0];

        // Set the sRGB bit and read the same bytes again.
        vmm.write_u32(&mem, tic_addr + 16, 15 | TYPE_2D | (1 << 22))
            .unwrap();
        let ctx = ExecCtx {
            mem: &mut mem,
            vmm: &vmm,
            as_id: 0,
            host1x: &mut host1x,
            stats: &mut stats,
            trace: false,
        };
        let encoded = read_image(&ctx, tic_addr).unwrap();
        assert!(encoded.srgb);
        let converted = encoded.texel_cached(0, 0, 0, &ctx).unwrap();
        assert!(converted[0] < plain, "sRGB decoding darkens a mid grey");
        // 565 mid grey is 132/255; linear is ((0.5176 + 0.055) / 1.055) ^ 2.4.
        assert!(
            (converted[0] - 0.2307).abs() < 0.001,
            "got {}",
            converted[0]
        );
        assert_eq!(converted[3], 1.0, "alpha is never sRGB-encoded");
    }

    /// The decoder fills a buffer of `MAX_TEXELS`, so every footprint a TIC names must fit one.
    #[test]
    fn every_astc_footprint_a_tic_names_decodes() {
        use crate::gpu::bcn::{decode_into, MAX_TEXELS};
        let mut footprints = 0;
        for raw in 0..=0x7F {
            let Ok(TexelKind::Block(codec @ Codec::Astc { .. })) = texel_kind_for(raw, 2) else {
                continue;
            };
            footprints += 1;
            let block = vec![0u8; codec.bytes_per_block() as usize];
            let mut out = [[0.0f32; 4]; MAX_TEXELS];
            let decoded = decode_into(codec, &block, &mut out);
            assert!(decoded.is_ok(), "{codec:?}: {decoded:?}");
        }
        assert_ne!(footprints, 0);
    }

    #[test]
    fn mirrored_repeat_folds_alternate_periods_back() {
        // 1.25 mirrors to 0.75; plain repeat would give 0.25.
        let (mut mem, vmm, base) = harness();
        let tic_addr = base;
        let tsc_addr = base + 0x100;
        let tex_addr = base + 0x400;

        vmm.write_u32(&mem, tic_addr, 0x08 | (2 << 7) | IDENTITY_SWIZZLE)
            .unwrap();
        vmm.write_u32(&mem, tic_addr + 4, ((tex_addr as u32) >> 5) << 5)
            .unwrap();
        vmm.write_u32(&mem, tic_addr + 8, ((tex_addr >> 32) as u32) | (2 << 21))
            .unwrap();
        vmm.write_u32(&mem, tic_addr + 12, 1).unwrap(); // pitch 32
        vmm.write_u32(&mem, tic_addr + 16, 3 | TYPE_2D).unwrap(); // width 4
        vmm.write_u32(&mem, tic_addr + 20, 0).unwrap(); // height 1
                                                        // MIRROR on u, clamp on v; nearest on both.
        vmm.write_u32(&mem, tsc_addr, 1 | (2 << 3)).unwrap();
        vmm.write_u32(&mem, tsc_addr + 4, 1 | (1 << 4)).unwrap();
        for (i, colour) in [0xFF0000FFu32, 0xFF00FF00, 0xFFFF0000, 0xFFFFFFFF]
            .iter()
            .enumerate()
        {
            vmm.write_u32(&mem, tex_addr + 4 * i as u64, *colour)
                .unwrap();
        }

        let mut host1x = Host1x::new();
        let mut stats = Default::default();
        let ctx = ExecCtx {
            mem: &mut mem,
            vmm: &vmm,
            as_id: 0,
            host1x: &mut host1x,
            stats: &mut stats,
            trace: false,
        };

        // u = 1.9 mirrors to 0.1 -> texel 0 (red), not texel 3.
        assert_eq!(
            sample(&ctx, tic_addr, tsc_addr, 0, 1.9, 0.5, 0).unwrap(),
            [1.0, 0.0, 0.0, 1.0]
        );
        // u = -0.1 mirrors to 0.1 as well.
        assert_eq!(
            sample(&ctx, tic_addr, tsc_addr, 0, -0.1, 0.5, 0).unwrap(),
            [1.0, 0.0, 0.0, 1.0]
        );
        // Inside the first period nothing changes.
        assert_eq!(
            sample(&ctx, tic_addr, tsc_addr, 0, 0.9, 0.5, 0).unwrap(),
            [1.0, 1.0, 1.0, 1.0]
        );
    }

    #[test]
    fn reads_a_sampler_and_maps_repeat_and_linear() {
        let (mut mem, vmm, base) = harness();
        // ADDRESS_U=REPEAT(0), ADDRESS_V=CLAMP_TO_EDGE(2)@bits3-5.
        vmm.write_u32(&mem, base, 0 | (2 << 3)).unwrap();
        // MAG_FILTER=LINEAR(2), MIN_FILTER=LINEAR(2)@bits4-5.
        vmm.write_u32(&mem, base + 4, 2 | (2 << 4)).unwrap();

        let mut host1x = Host1x::new();
        let mut stats = Default::default();
        let ctx = ExecCtx {
            mem: &mut mem,
            vmm: &vmm,
            as_id: 0,
            host1x: &mut host1x,
            stats: &mut stats,
            trace: false,
        };
        let sampler = read_sampler(&ctx, base).unwrap();
        assert_eq!(sampler.wrap_u, Wrap::Repeat);
        assert_eq!(sampler.wrap_v, Wrap::ClampToEdge);
        assert!(sampler.mag_linear);
        assert!(sampler.min_linear);
    }

    #[test]
    fn samples_a_known_texture_at_known_normalized_uv() {
        let (mut mem, vmm, base) = harness();
        let tic_addr = base;
        let tsc_addr = base + 0x100;
        let tex_addr = base + 0x400;

        vmm.write_u32(&mem, tic_addr, 0x08 | (2 << 7) | IDENTITY_SWIZZLE)
            .unwrap();
        vmm.write_u32(&mem, tic_addr + 4, ((tex_addr as u32) >> 5) << 5)
            .unwrap();
        vmm.write_u32(&mem, tic_addr + 8, ((tex_addr >> 32) as u32) | (2 << 21))
            .unwrap();
        vmm.write_u32(&mem, tic_addr + 12, 1).unwrap(); // PITCH_BITS_20_TO_5 = 1 -> pitch = 32
        vmm.write_u32(&mem, tic_addr + 16, 1 | TYPE_2D).unwrap(); // width - 1 = 1 (width 2)
        vmm.write_u32(&mem, tic_addr + 20, 1).unwrap(); // height - 1 = 1 (height 2)

        // NEAREST filtering, both axes clamp-to-edge.
        vmm.write_u32(&mem, tsc_addr, 2 | (2 << 3)).unwrap();
        vmm.write_u32(&mem, tsc_addr + 4, 1 | (1 << 4)).unwrap();

        // A 2x2 RGBA8 texture: (0,0)=red, (1,0)=green, (0,1)=blue, (1,1)=white.
        vmm.write_u32(&mem, tex_addr, 0xFF0000FF).unwrap(); // r=1,g=0,b=0,a=1 (R in low byte)
        vmm.write_u32(&mem, tex_addr + 4, 0xFF00FF00).unwrap(); // g=1
        vmm.write_u32(&mem, tex_addr + 32, 0xFFFF0000).unwrap(); // b=1
        vmm.write_u32(&mem, tex_addr + 36, 0xFFFFFFFF).unwrap(); // white

        let mut host1x = Host1x::new();
        let mut stats = Default::default();
        let ctx = ExecCtx {
            mem: &mut mem,
            vmm: &vmm,
            as_id: 0,
            host1x: &mut host1x,
            stats: &mut stats,
            trace: false,
        };

        let handle = 0u32; // imageId=0, samplerId=0; both pools point straight at our entries.
        let red = sample(&ctx, tic_addr, tsc_addr, handle, 0.25, 0.25, 0).unwrap();
        assert_eq!(red, [1.0, 0.0, 0.0, 1.0]);
        let green = sample(&ctx, tic_addr, tsc_addr, handle, 0.75, 0.25, 0).unwrap();
        assert_eq!(green, [0.0, 1.0, 0.0, 1.0]);
        let blue = sample(&ctx, tic_addr, tsc_addr, handle, 0.25, 0.75, 0).unwrap();
        assert_eq!(blue, [0.0, 0.0, 1.0, 1.0]);
    }

    /// Shadow samples compare each tap, then filter the results.
    #[test]
    fn a_shadow_sample_compares_before_it_filters() {
        let (mut mem, vmm, base) = harness();
        let tic_addr = base;
        let tsc_addr = base + 0x100;
        let tex_addr = base + 0x400;

        // A 2x2 R32F image: the left column is near, the right column far.
        vmm.write_u32(&mem, tic_addr, 0x0F | (7 << 7) | IDENTITY_SWIZZLE)
            .unwrap();
        vmm.write_u32(&mem, tic_addr + 4, ((tex_addr as u32) >> 5) << 5)
            .unwrap();
        vmm.write_u32(&mem, tic_addr + 8, ((tex_addr >> 32) as u32) | (2 << 21))
            .unwrap();
        vmm.write_u32(&mem, tic_addr + 12, 1).unwrap();
        vmm.write_u32(&mem, tic_addr + 16, 1 | TYPE_2D).unwrap();
        vmm.write_u32(&mem, tic_addr + 20, 1).unwrap();
        for (offset, depth) in [(0, 0.0f32), (4, 1.0), (32, 0.0), (36, 1.0)] {
            vmm.write_u32(&mem, tex_addr + offset, depth.to_bits())
                .unwrap();
        }

        // Clamp on both axes, `depth_compare_enable` with `less`.
        let compare_less = 1u32 << 9 | (1 << 10);
        let write_tsc = |mem: &Memory, linear: bool| {
            vmm.write_u32(mem, tsc_addr, 2 | (2 << 3) | compare_less)
                .unwrap();
            let filter = if linear { 2 | (2 << 4) } else { 1 | (1 << 4) };
            vmm.write_u32(mem, tsc_addr + 4, filter).unwrap();
        };

        let sample_at = |mem: &Memory, u: f64, reference: f32| {
            let mut host1x = Host1x::new();
            let mut stats = Default::default();
            let ctx = ExecCtx {
                mem,
                vmm: &vmm,
                as_id: 0,
                host1x: &mut host1x,
                stats: &mut stats,
                trace: false,
            };
            let d = read_descriptors(&ctx, tic_addr, tsc_addr, 0)
                .unwrap()
                .unwrap();
            sample_compare_with(
                &ctx,
                &d,
                u,
                0.5,
                0,
                reference,
                &RefCell::new(BlockCache::default()),
            )
            .unwrap()
        };

        // Nearest: 0.5 is nearer than the far column and not than the near one.
        write_tsc(&mut mem, false);
        assert_eq!(sample_at(&mut mem, 0.75, 0.5), [1.0, 1.0, 1.0, 1.0]);
        assert_eq!(sample_at(&mut mem, 0.25, 0.5), [0.0, 0.0, 0.0, 1.0]);

        // Linear, halfway: one tap passes, one fails, each weighted a half.
        write_tsc(&mut mem, true);
        let half = sample_at(&mut mem, 0.5, 0.5);
        assert_eq!(half[3], 1.0);
        assert!(
            half[..3].iter().all(|&c| (c - 0.5).abs() < 1e-6),
            "a filtered comparison, not a filtered depth: {half:?}"
        );
    }

    #[test]
    fn a_shadow_gather_and_a_fetch_read_the_footprint_texel_by_texel() {
        let (mut mem, vmm, base) = harness();
        let (tic_addr, tsc_addr, tex_addr) = (base, base + 0x100, base + 0x400);
        vmm.write_u32(&mem, tic_addr, 0x0F | (7 << 7) | IDENTITY_SWIZZLE)
            .unwrap();
        vmm.write_u32(&mem, tic_addr + 4, ((tex_addr as u32) >> 5) << 5)
            .unwrap();
        vmm.write_u32(&mem, tic_addr + 8, ((tex_addr >> 32) as u32) | (2 << 21))
            .unwrap();
        vmm.write_u32(&mem, tic_addr + 12, 1).unwrap();
        vmm.write_u32(&mem, tic_addr + 16, 1 | TYPE_2D).unwrap();
        vmm.write_u32(&mem, tic_addr + 20, 1).unwrap();
        for (offset, depth) in [(0, 0.0f32), (4, 1.0), (32, 0.0), (36, 1.0)] {
            vmm.write_u32(&mem, tex_addr + offset, depth.to_bits())
                .unwrap();
        }
        vmm.write_u32(&mem, tsc_addr, 2 | (2 << 3) | 1 << 9 | (1 << 10))
            .unwrap();
        vmm.write_u32(&mem, tsc_addr + 4, 1 | (1 << 4)).unwrap();

        let mut host1x = Host1x::new();
        let mut stats = Default::default();
        let ctx = ExecCtx {
            mem: &mut mem,
            vmm: &vmm,
            as_id: 0,
            host1x: &mut host1x,
            stats: &mut stats,
            trace: false,
        };
        let d = read_descriptors(&ctx, tic_addr, tsc_addr, 0)
            .unwrap()
            .unwrap();
        let blocks = RefCell::new(BlockCache::default());

        // Lower left, lower right, upper right, upper left of the footprint, as `gather_with`.
        let compared = gather_compare_with(&ctx, &d, 0.5, 0.5, 0, 0.5, &blocks).unwrap();
        assert_eq!(compared, [0.0, 1.0, 1.0, 0.0]);

        assert_eq!(fetch_with(&ctx, &d, [1, 0, 0], &blocks).unwrap()[0], 1.0);
        assert_eq!(fetch_with(&ctx, &d, [0, 1, 0], &blocks).unwrap()[0], 0.0);
        assert_eq!(fetch_with(&ctx, &d, [2, 0, 0], &blocks).unwrap(), [0.0; 4]);
        assert_eq!(fetch_with(&ctx, &d, [0, 2, 0], &blocks).unwrap(), [0.0; 4]);
        assert_eq!(fetch_with(&ctx, &d, [0, 0, 1], &blocks).unwrap(), [0.0; 4]);
    }

    #[test]
    fn a_fetch_reads_the_array_layer_or_volume_slice_it_names() {
        const ARRAY_2D: u32 = 5 << 23;
        const VOLUME: u32 = 2 << 23;
        let (mut mem, vmm, base) = harness();
        let (tic_addr, tsc_addr, tex_addr) = (base, base + 0x100, base + 0x400);
        let mut host1x = Host1x::new();
        let mut stats = Default::default();
        for kind in [ARRAY_2D, VOLUME] {
            vmm.write_u32(&mem, tic_addr, 0x0F | (7 << 7) | IDENTITY_SWIZZLE)
                .unwrap();
            vmm.write_u32(&mem, tic_addr + 4, ((tex_addr as u32) >> 5) << 5)
                .unwrap();
            vmm.write_u32(&mem, tic_addr + 8, ((tex_addr >> 32) as u32) | (2 << 21))
                .unwrap();
            vmm.write_u32(&mem, tic_addr + 12, 1).unwrap();
            vmm.write_u32(&mem, tic_addr + 16, 1 | kind).unwrap();
            // Two layers of 2x2.
            vmm.write_u32(&mem, tic_addr + 20, 1 | 1 << 16).unwrap();
            let ctx = ExecCtx {
                mem: &mut mem,
                vmm: &vmm,
                as_id: 0,
                host1x: &mut host1x,
                stats: &mut stats,
                trace: false,
            };
            let d = read_descriptors(&ctx, tic_addr, tsc_addr, 0)
                .unwrap()
                .unwrap();
            assert_eq!(d.texture.layers, 2);
            let stride = u64::from(d.texture.layer_stride);
            for (layer, value) in [(0u64, 1.0f32), (1, 2.0)] {
                for (x, y) in [(0u64, 0u64), (1, 1)] {
                    let at = tex_addr + layer * stride + y * 32 + x * 4;
                    ctx.vmm
                        .write_u32(ctx.mem, at, (value + (x + y) as f32).to_bits())
                        .unwrap();
                }
            }
            let blocks = RefCell::new(BlockCache::default());
            let fetch = |at| fetch_with(&ctx, &d, at, &blocks).unwrap()[0];
            assert_eq!(fetch([0, 0, 0]), 1.0);
            assert_eq!(fetch([1, 1, 0]), 3.0);
            assert_eq!(fetch([0, 0, 1]), 2.0);
            assert_eq!(fetch([1, 1, 1]), 4.0);
            assert_eq!(fetch([0, 0, 2]), 0.0, "past the last layer");
        }
    }

    /// An `RGBA32Uint` image is read at the nearest texel and gathered as raw words, whatever
    /// filter its sampler asks for.
    #[test]
    fn an_integer_colour_image_is_never_blended_and_gathers_its_words() {
        const UINT: u32 = 4;
        let (mut mem, vmm, base) = harness();
        let (tic_addr, tsc_addr, tex_addr) = (base, base + 0x100, base + 0x400);
        vmm.write_u32(&mem, tic_addr, 0x01 | (UINT << 7) | IDENTITY_SWIZZLE)
            .unwrap();
        vmm.write_u32(&mem, tic_addr + 4, ((tex_addr as u32) >> 5) << 5)
            .unwrap();
        vmm.write_u32(&mem, tic_addr + 8, ((tex_addr >> 32) as u32) | (2 << 21))
            .unwrap();
        vmm.write_u32(&mem, tic_addr + 12, 1).unwrap();
        vmm.write_u32(&mem, tic_addr + 16, 1 | TYPE_2D).unwrap();
        vmm.write_u32(&mem, tic_addr + 20, 0).unwrap();
        for (i, word) in [1u32, 2, 3, 4, 5, 6, 7, 8].into_iter().enumerate() {
            vmm.write_u32(&mem, tex_addr + 4 * i as u64, word).unwrap();
        }
        vmm.write_u32(&mem, tsc_addr, 2 | (2 << 3)).unwrap();
        vmm.write_u32(&mem, tsc_addr + 4, 2 | (2 << 4)).unwrap();

        let mut host1x = Host1x::new();
        let mut stats = Default::default();
        let ctx = ExecCtx {
            mem: &mut mem,
            vmm: &vmm,
            as_id: 0,
            host1x: &mut host1x,
            stats: &mut stats,
            trace: false,
        };
        let d = read_descriptors(&ctx, tic_addr, tsc_addr, 0)
            .unwrap()
            .unwrap();
        let blocks = RefCell::new(BlockCache::default());
        let bits = |texel: [f32; 4]| texel.map(f32::to_bits);
        let right = sample_with(&ctx, &d, 0.5, 0.5, 0, &blocks).unwrap();
        assert_eq!(
            bits(right),
            [5, 6, 7, 8],
            "a blend would sit between the texels"
        );
        for (component, words) in [(0, [1, 5, 5, 1]), (3, [4, 8, 8, 4])] {
            let gathered = gather_with(&ctx, &d, 0.5, 0.5, 0, component, &blocks).unwrap();
            assert_eq!(bits(gathered), words, "component {component}");
        }
    }

    /// A cube gather picks its face from the direction, and a cube array's cube from its index.
    #[test]
    fn a_cube_gather_reads_the_footprint_of_the_face_the_direction_hits() {
        const CUBE_ARRAY: u32 = 8 << 23;
        let (mut mem, vmm, base) = harness();
        let (tic_addr, tsc_addr, tex_addr) = (base, base + 0x100, base + 0x400);
        vmm.write_u32(&mem, tic_addr, 0x0F | (7 << 7) | IDENTITY_SWIZZLE)
            .unwrap();
        vmm.write_u32(&mem, tic_addr + 4, ((tex_addr as u32) >> 5) << 5)
            .unwrap();
        vmm.write_u32(&mem, tic_addr + 8, ((tex_addr >> 32) as u32) | (2 << 21))
            .unwrap();
        vmm.write_u32(&mem, tic_addr + 12, 1).unwrap();
        // Two cubes of 2x2 faces.
        vmm.write_u32(&mem, tic_addr + 16, 1 | CUBE_ARRAY).unwrap();
        vmm.write_u32(&mem, tic_addr + 20, 1 | 1 << 16).unwrap();
        // Clamped, nearest, and a shadow comparison that passes a reference below the depth.
        vmm.write_u32(&mem, tsc_addr, 2 | (2 << 3) | 1 << 9 | (1 << 10))
            .unwrap();
        vmm.write_u32(&mem, tsc_addr + 4, 0).unwrap();

        let mut host1x = Host1x::new();
        let mut stats = Default::default();
        let ctx = ExecCtx {
            mem: &mut mem,
            vmm: &vmm,
            as_id: 0,
            host1x: &mut host1x,
            stats: &mut stats,
            trace: false,
        };
        let d = read_descriptors(&ctx, tic_addr, tsc_addr, 0)
            .unwrap()
            .unwrap();
        assert_eq!(d.texture.layers, 12);
        let stride = u64::from(d.texture.layer_stride);
        // Texel (x, y) of layer `l` holds `10 * l + 2 * y + x`.
        for layer in 0..12u64 {
            for (x, y) in [(0u64, 0u64), (1, 0), (0, 1), (1, 1)] {
                let value = (layer * 10 + y * 2 + x) as f32;
                ctx.vmm
                    .write_u32(
                        ctx.mem,
                        tex_addr + layer * stride + y * 32 + x * 4,
                        value.to_bits(),
                    )
                    .unwrap();
            }
        }
        let blocks = RefCell::new(BlockCache::default());
        let gather =
            |direction, cube| gather_cube_with(&ctx, &d, direction, cube, 0, &blocks).unwrap();
        // Lower left, lower right, upper right, upper left of the face's centre.
        assert_eq!(gather([1.0, 0.0, 0.0], 0), [2.0, 3.0, 1.0, 0.0]);
        assert_eq!(gather([0.0, -1.0, 0.0], 0), [32.0, 33.0, 31.0, 30.0]);
        assert_eq!(gather([0.0, 0.0, -2.0], 0), [52.0, 53.0, 51.0, 50.0]);
        assert_eq!(gather([-1.0, 0.0, 0.0], 1), [72.0, 73.0, 71.0, 70.0]);
        assert_eq!(gather([0.0, 0.0, 0.0], 1), [62.0, 63.0, 61.0, 60.0]);

        // `Less` passes where the reference is below the texel's depth.
        let compared = |reference| {
            gather_compare_cube_with(&ctx, &d, [-1.0, 0.0, 0.0], 1, reference, &blocks).unwrap()
        };
        assert_eq!(compared(62.5), [1.0, 1.0, 1.0, 1.0]);
        assert_eq!(compared(71.5), [1.0, 1.0, 0.0, 0.0]);
        assert_eq!(compared(80.0), [0.0, 0.0, 0.0, 0.0]);
    }
}
