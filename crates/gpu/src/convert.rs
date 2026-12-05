//! Maxwell pipeline state mapped to wgpu names. Format lookups return `Result`
//! because not every guest format is available on the device.

use switch_core::gpu::pipeline::{self as state, Format};
use switch_core::gpu::upload::{DepthKind, IndexFormat, Target};
use switch_core::{Error, Result};
use switch_shader::wgsl;

pub(crate) fn topology(topology: state::Topology) -> wgpu::PrimitiveTopology {
    match topology {
        state::Topology::PointList => wgpu::PrimitiveTopology::PointList,
        state::Topology::LineList => wgpu::PrimitiveTopology::LineList,
        state::Topology::LineStrip => wgpu::PrimitiveTopology::LineStrip,
        state::Topology::TriangleList => wgpu::PrimitiveTopology::TriangleList,
        state::Topology::TriangleStrip => wgpu::PrimitiveTopology::TriangleStrip,
    }
}

pub(crate) fn index_format(format: IndexFormat) -> wgpu::IndexFormat {
    match format {
        IndexFormat::Uint16 => wgpu::IndexFormat::Uint16,
        IndexFormat::Uint32 => wgpu::IndexFormat::Uint32,
    }
}

pub(crate) fn write_mask(mask: [bool; 4]) -> wgpu::ColorWrites {
    let channels = [
        wgpu::ColorWrites::RED,
        wgpu::ColorWrites::GREEN,
        wgpu::ColorWrites::BLUE,
        wgpu::ColorWrites::ALPHA,
    ];
    let mut writes = wgpu::ColorWrites::empty();
    for (enabled, channel) in mask.into_iter().zip(channels) {
        if enabled {
            writes |= channel;
        }
    }
    writes
}

pub(crate) fn vertex_format(format: state::VertexFormat) -> wgpu::VertexFormat {
    match format {
        state::VertexFormat::Float32 => wgpu::VertexFormat::Float32,
        state::VertexFormat::Float32x2 => wgpu::VertexFormat::Float32x2,
        state::VertexFormat::Float32x3 => wgpu::VertexFormat::Float32x3,
        state::VertexFormat::Float32x4 => wgpu::VertexFormat::Float32x4,
        state::VertexFormat::Sint32 => wgpu::VertexFormat::Sint32,
        state::VertexFormat::Sint32x2 => wgpu::VertexFormat::Sint32x2,
        state::VertexFormat::Sint32x3 => wgpu::VertexFormat::Sint32x3,
        state::VertexFormat::Sint32x4 => wgpu::VertexFormat::Sint32x4,
        state::VertexFormat::Uint32 => wgpu::VertexFormat::Uint32,
        state::VertexFormat::Uint32x2 => wgpu::VertexFormat::Uint32x2,
        state::VertexFormat::Uint32x3 => wgpu::VertexFormat::Uint32x3,
        state::VertexFormat::Uint32x4 => wgpu::VertexFormat::Uint32x4,
        state::VertexFormat::Float16 => wgpu::VertexFormat::Float16,
        state::VertexFormat::Unorm16 => wgpu::VertexFormat::Unorm16,
        state::VertexFormat::Snorm16 => wgpu::VertexFormat::Snorm16,
        state::VertexFormat::Sint16 => wgpu::VertexFormat::Sint16,
        state::VertexFormat::Uint16 => wgpu::VertexFormat::Uint16,
        state::VertexFormat::Unorm8 => wgpu::VertexFormat::Unorm8,
        state::VertexFormat::Snorm8 => wgpu::VertexFormat::Snorm8,
        state::VertexFormat::Sint8 => wgpu::VertexFormat::Sint8,
        state::VertexFormat::Uint8 => wgpu::VertexFormat::Uint8,
        state::VertexFormat::Unorm8x2 => wgpu::VertexFormat::Unorm8x2,
        state::VertexFormat::Snorm8x2 => wgpu::VertexFormat::Snorm8x2,
        state::VertexFormat::Sint8x2 => wgpu::VertexFormat::Sint8x2,
        state::VertexFormat::Uint8x2 => wgpu::VertexFormat::Uint8x2,
        state::VertexFormat::Float16x2 => wgpu::VertexFormat::Float16x2,
        state::VertexFormat::Float16x4 => wgpu::VertexFormat::Float16x4,
        state::VertexFormat::Unorm16x2 => wgpu::VertexFormat::Unorm16x2,
        state::VertexFormat::Unorm16x4 => wgpu::VertexFormat::Unorm16x4,
        state::VertexFormat::Snorm16x2 => wgpu::VertexFormat::Snorm16x2,
        state::VertexFormat::Snorm16x4 => wgpu::VertexFormat::Snorm16x4,
        state::VertexFormat::Sint16x2 => wgpu::VertexFormat::Sint16x2,
        state::VertexFormat::Sint16x4 => wgpu::VertexFormat::Sint16x4,
        state::VertexFormat::Uint16x2 => wgpu::VertexFormat::Uint16x2,
        state::VertexFormat::Uint16x4 => wgpu::VertexFormat::Uint16x4,
        state::VertexFormat::Unorm8x4 => wgpu::VertexFormat::Unorm8x4,
        state::VertexFormat::Snorm8x4 => wgpu::VertexFormat::Snorm8x4,
        state::VertexFormat::Sint8x4 => wgpu::VertexFormat::Sint8x4,
        state::VertexFormat::Uint8x4 => wgpu::VertexFormat::Uint8x4,
        // WebGPU has no signed or integer 10-10-10-2 format; fetched as a word and unpacked in the entry point.
        state::VertexFormat::Packed1010102(_) => wgpu::VertexFormat::Uint32,
    }
}

pub(crate) fn blend_factor(factor: state::BlendFactor) -> wgpu::BlendFactor {
    match factor {
        state::BlendFactor::Zero => wgpu::BlendFactor::Zero,
        state::BlendFactor::One => wgpu::BlendFactor::One,
        state::BlendFactor::Src => wgpu::BlendFactor::Src,
        state::BlendFactor::OneMinusSrc => wgpu::BlendFactor::OneMinusSrc,
        state::BlendFactor::SrcAlpha => wgpu::BlendFactor::SrcAlpha,
        state::BlendFactor::OneMinusSrcAlpha => wgpu::BlendFactor::OneMinusSrcAlpha,
        state::BlendFactor::Dst => wgpu::BlendFactor::Dst,
        state::BlendFactor::OneMinusDst => wgpu::BlendFactor::OneMinusDst,
        state::BlendFactor::DstAlpha => wgpu::BlendFactor::DstAlpha,
        state::BlendFactor::OneMinusDstAlpha => wgpu::BlendFactor::OneMinusDstAlpha,
        state::BlendFactor::SrcAlphaSaturated => wgpu::BlendFactor::SrcAlphaSaturated,
        state::BlendFactor::Constant => wgpu::BlendFactor::Constant,
        state::BlendFactor::OneMinusConstant => wgpu::BlendFactor::OneMinusConstant,
    }
}

pub(crate) fn blend_operation(operation: state::BlendOperation) -> wgpu::BlendOperation {
    match operation {
        state::BlendOperation::Add => wgpu::BlendOperation::Add,
        state::BlendOperation::Subtract => wgpu::BlendOperation::Subtract,
        state::BlendOperation::ReverseSubtract => wgpu::BlendOperation::ReverseSubtract,
        state::BlendOperation::Min => wgpu::BlendOperation::Min,
        state::BlendOperation::Max => wgpu::BlendOperation::Max,
    }
}

pub(crate) fn compare(compare: state::Compare) -> wgpu::CompareFunction {
    match compare {
        state::Compare::Never => wgpu::CompareFunction::Never,
        state::Compare::Less => wgpu::CompareFunction::Less,
        state::Compare::Equal => wgpu::CompareFunction::Equal,
        state::Compare::LessEqual => wgpu::CompareFunction::LessEqual,
        state::Compare::Greater => wgpu::CompareFunction::Greater,
        state::Compare::NotEqual => wgpu::CompareFunction::NotEqual,
        state::Compare::GreaterEqual => wgpu::CompareFunction::GreaterEqual,
        state::Compare::Always => wgpu::CompareFunction::Always,
    }
}

/// The device depth format for a guest depth surface (see [`switch_core::gpu::upload::DepthKind`]),
/// with the stencil aspect a surface packing a stencil byte keeps where the device has one.
pub(crate) fn depth_texture_format(
    target: &Target,
    features: wgpu::Features,
) -> Option<wgpu::TextureFormat> {
    let layout = target.depth?;
    Some(match DepthKind::of(layout) {
        DepthKind::Unorm16 => wgpu::TextureFormat::Depth16Unorm,
        DepthKind::Float32
            if layout.packs_stencil()
                && features.contains(wgpu::Features::DEPTH32FLOAT_STENCIL8) =>
        {
            wgpu::TextureFormat::Depth32FloatStencil8
        }
        DepthKind::Float32 => wgpu::TextureFormat::Depth32Float,
    })
}

/// A depth texture holding 32-bit float depth, with or without a stencil aspect.
pub(crate) fn float_depth(format: wgpu::TextureFormat) -> bool {
    matches!(
        format,
        wgpu::TextureFormat::Depth32Float | wgpu::TextureFormat::Depth32FloatStencil8
    )
}

pub(crate) fn stencil_state(stencil: Option<state::Stencil>) -> wgpu::StencilState {
    let Some(stencil) = stencil else {
        return wgpu::StencilState::default();
    };
    let op = |op: state::StencilOp| match op {
        state::StencilOp::Keep => wgpu::StencilOperation::Keep,
        state::StencilOp::Zero => wgpu::StencilOperation::Zero,
        state::StencilOp::Replace => wgpu::StencilOperation::Replace,
        state::StencilOp::IncrementClamp => wgpu::StencilOperation::IncrementClamp,
        state::StencilOp::DecrementClamp => wgpu::StencilOperation::DecrementClamp,
        state::StencilOp::Invert => wgpu::StencilOperation::Invert,
        state::StencilOp::IncrementWrap => wgpu::StencilOperation::IncrementWrap,
        state::StencilOp::DecrementWrap => wgpu::StencilOperation::DecrementWrap,
    };
    let face = |face: state::StencilFaceOps| wgpu::StencilFaceState {
        compare: compare(face.compare),
        fail_op: op(face.fail),
        depth_fail_op: op(face.depth_fail),
        pass_op: op(face.pass),
    };
    wgpu::StencilState {
        front: face(stencil.front),
        back: face(stencil.back),
        read_mask: u32::from(stencil.read_mask),
        write_mask: u32::from(stencil.write_mask),
    }
}

pub(crate) fn blend(blend: state::Blend) -> wgpu::BlendState {
    let component = |c: state::BlendComponent| wgpu::BlendComponent {
        src_factor: blend_factor(c.src_factor),
        dst_factor: blend_factor(c.dst_factor),
        operation: blend_operation(c.operation),
    };
    wgpu::BlendState {
        color: component(blend.color),
        alpha: component(blend.alpha),
    }
}

/// The wgpu format for a resolved guest format, refused if the device lacks the
/// feature (creating it would panic), so the draw falls back to the rasterizer.
pub(crate) fn device_texture_format(
    features: wgpu::Features,
    format: Format,
) -> Result<wgpu::TextureFormat> {
    let wanted = texture_format(format)?;
    let needs = wanted.required_features();
    if !features.contains(needs) {
        return Err(Error::Gpu(format!(
            "the device was not given {needs:?}, which {wanted:?} needs"
        )));
    }
    Ok(wanted)
}

/// Whether a filtering sampler may read `format`: 32-bit floats need `float32-filterable`,
/// and binding one as filterable without it is a validation error, not a fallback.
pub(crate) fn can_filter(format: wgpu::TextureFormat, features: wgpu::Features) -> bool {
    let float32 = matches!(
        format,
        wgpu::TextureFormat::R32Float
            | wgpu::TextureFormat::Rg32Float
            | wgpu::TextureFormat::Rgba32Float
    );
    !float32 || features.contains(wgpu::Features::FLOAT32_FILTERABLE)
}

/// How sampled texels are rewritten for the format [`sampled_texture_format`] chose.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Widen {
    None,
    Unorm16,
    Snorm16,
    /// `S8D24` words, converted on the device to the stencil bits in red and the unorm depth in green.
    PackedDepth,
}

/// Device format for a sampled-only texture, widening 16-bit norm formats to
/// `f32` (exact) where the device lacks them, as every browser does.
pub(crate) fn sampled_texture_format(
    features: wgpu::Features,
    format: Format,
) -> Result<(wgpu::TextureFormat, Widen)> {
    if format == Format::PackedDepth {
        return Ok((wgpu::TextureFormat::Rg32Float, Widen::PackedDepth));
    }
    // Asked before every bind, so the refusal's message is built only when nothing replaces it.
    let wanted = texture_format(format)?;
    if features.contains(wanted.required_features()) {
        return Ok((wanted, Widen::None));
    }
    let widened = match format {
        Format::R16Unorm => Some((wgpu::TextureFormat::R32Float, Widen::Unorm16)),
        Format::R16Snorm => Some((wgpu::TextureFormat::R32Float, Widen::Snorm16)),
        Format::Rg16Unorm => Some((wgpu::TextureFormat::Rg32Float, Widen::Unorm16)),
        Format::Rg16Snorm => Some((wgpu::TextureFormat::Rg32Float, Widen::Snorm16)),
        Format::Rgba16Unorm => Some((wgpu::TextureFormat::Rgba32Float, Widen::Unorm16)),
        Format::Rgba16Snorm => Some((wgpu::TextureFormat::Rgba32Float, Widen::Snorm16)),
        _ => None,
    };
    match widened {
        Some(pair) if features.contains(wgpu::Features::FLOAT32_FILTERABLE) => Ok(pair),
        _ => device_texture_format(features, format).map(|wanted| (wanted, Widen::None)),
    }
}

/// Widen 16-bit channels to `f32`, row padding included, so the stride doubles.
pub(crate) fn widen(bytes: &[u8], widen: Widen) -> Vec<u8> {
    let mut out = Vec::with_capacity(bytes.len() * 2);
    for pair in bytes.as_chunks::<2>().0 {
        let raw = u16::from_le_bytes(*pair);
        let value = match widen {
            // Never called with these; zero rather than a panic mid-draw.
            Widen::None | Widen::PackedDepth => 0.0,
            Widen::Unorm16 => f32::from(raw) / 65535.0,
            // `i16::MIN` clamps to -1, as snorm sampling does.
            Widen::Snorm16 => (f32::from(raw as i16) / 32767.0).max(-1.0),
        };
        out.extend_from_slice(&value.to_le_bytes());
    }
    out
}

/// [`device_texture_format`] for a colour attachment, checked by allowed usages
/// rather than required features (e.g. `rg11b10ufloat`).
pub(crate) fn device_attachment_format(
    features: wgpu::Features,
    format: Format,
) -> Result<wgpu::TextureFormat> {
    let wanted = device_texture_format(features, format)?;
    let usages = wanted.guaranteed_format_features(features).allowed_usages;
    if !usages.contains(wgpu::TextureUsages::RENDER_ATTACHMENT) {
        return Err(Error::Gpu(format!(
            "this device cannot render into {wanted:?}"
        )));
    }
    Ok(wanted)
}

/// [`device_attachment_format`], or for a 16-bit unorm target the device lacks the 32-bit
/// float sibling [`sampled_texture_format`] widens it to, with [`Widen::Unorm16`]. Writes into
/// it are quantized to 16 bits (`wgsl::Layout::unorm16_targets`, [`quantize_unorm16`]).
pub(crate) fn held_attachment_format(
    features: wgpu::Features,
    format: Format,
) -> Result<(wgpu::TextureFormat, Widen)> {
    // Asked for every draw's targets, so the refusal's message is built only when nothing replaces it.
    let wanted = texture_format(format)?;
    if renders_into(features, wanted) {
        return Ok((wanted, Widen::None));
    }
    match sampled_texture_format(features, format) {
        Ok(widened @ (_, Widen::Unorm16)) => Ok(widened),
        _ => device_attachment_format(features, format).map(|wanted| (wanted, Widen::None)),
    }
}

/// Whether the device has `format` and may render into it.
fn renders_into(features: wgpu::Features, format: wgpu::TextureFormat) -> bool {
    features.contains(format.required_features())
        && format
            .guaranteed_format_features(features)
            .allowed_usages
            .contains(wgpu::TextureUsages::RENDER_ATTACHMENT)
}

/// The value a 16-bit unorm channel stores for `value`, rounded as the rasterizer rounds it.
pub(crate) fn quantize_unorm16(value: f32) -> f32 {
    f32::from(narrow_unorm16(value)) / 65535.0
}

/// A 16-bit unorm channel's bits for `value`; a NaN stores zero.
fn narrow_unorm16(value: f32) -> u16 {
    (value.clamp(0.0, 1.0) * 65535.0 + 0.5) as u16
}

/// [`widen`]'s inverse for [`Widen::Unorm16`]: `f32` channels back to 16-bit unorm.
pub(crate) fn narrow(bytes: &[u8]) -> Vec<u8> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .flat_map(|word| narrow_unorm16(f32::from_le_bytes(*word)).to_le_bytes())
        .collect()
}

pub(crate) fn texture_format(format: Format) -> Result<wgpu::TextureFormat> {
    use wgpu::TextureFormat as T;
    Ok(match format {
        Format::R8Unorm => T::R8Unorm,
        Format::R8Snorm => T::R8Snorm,
        Format::Rg8Unorm => T::Rg8Unorm,
        Format::Rg8Snorm => T::Rg8Snorm,
        Format::Rg11b10Ufloat => T::Rg11b10Ufloat,
        Format::Rgba8Unorm => T::Rgba8Unorm,
        Format::Rgba8Snorm => T::Rgba8Snorm,
        Format::Rgba8UnormSrgb => T::Rgba8UnormSrgb,
        Format::Bgra8Unorm => T::Bgra8Unorm,
        Format::Bgra8UnormSrgb => T::Bgra8UnormSrgb,
        Format::Rgb10a2Unorm => T::Rgb10a2Unorm,
        Format::R32Float => T::R32Float,
        Format::PackedDepth => T::R32Uint,
        Format::Rg32Float => T::Rg32Float,
        Format::R16Float => T::R16Float,
        Format::Rg16Float => T::Rg16Float,
        Format::R16Unorm => T::R16Unorm,
        Format::R16Snorm => T::R16Snorm,
        Format::Rg16Unorm => T::Rg16Unorm,
        Format::Rg16Snorm => T::Rg16Snorm,
        Format::Rgba16Unorm => T::Rgba16Unorm,
        Format::Rgba16Snorm => T::Rgba16Snorm,
        Format::Rgba16Float => T::Rgba16Float,
        Format::Rgba32Float => T::Rgba32Float,
        Format::R8Uint => T::R8Uint,
        Format::R32Uint => T::R32Uint,
        Format::Rgba16Uint => T::Rgba16Uint,
        Format::Rgba32Uint => T::Rgba32Uint,
        Format::Depth16Unorm => T::Depth16Unorm,
        Format::Depth24Plus => T::Depth24Plus,
        Format::Depth24PlusStencil8 => T::Depth24PlusStencil8,
        Format::Depth32Float => T::Depth32Float,
        Format::Depth32FloatStencil8 => T::Depth32FloatStencil8,
        Format::Bc1RgbaUnorm => T::Bc1RgbaUnorm,
        Format::Bc1RgbaUnormSrgb => T::Bc1RgbaUnormSrgb,
        Format::Bc2RgbaUnorm => T::Bc2RgbaUnorm,
        Format::Bc2RgbaUnormSrgb => T::Bc2RgbaUnormSrgb,
        Format::Bc3RgbaUnorm => T::Bc3RgbaUnorm,
        Format::Bc3RgbaUnormSrgb => T::Bc3RgbaUnormSrgb,
        Format::Bc4RUnorm => T::Bc4RUnorm,
        Format::Bc4RSnorm => T::Bc4RSnorm,
        Format::Bc5RgUnorm => T::Bc5RgUnorm,
        Format::Bc5RgSnorm => T::Bc5RgSnorm,
        Format::Bc6hRgbUfloat => T::Bc6hRgbUfloat,
        Format::Bc6hRgbFloat => T::Bc6hRgbFloat,
        Format::Bc7RgbaUnorm => T::Bc7RgbaUnorm,
        Format::Bc7RgbaUnormSrgb => T::Bc7RgbaUnormSrgb,
    })
}

/// The storage texel format a shader writes `format` through, from those WebGPU guarantees.
pub(crate) fn storage_format(format: wgpu::TextureFormat) -> Option<wgsl::StorageFormat> {
    use wgpu::TextureFormat as T;
    use wgsl::StorageNumeric::{Float, Sint, Uint};
    let (name, numeric) = match format {
        T::Rgba8Unorm => ("rgba8unorm", Float),
        T::Rgba8Snorm => ("rgba8snorm", Float),
        T::Rgba8Uint => ("rgba8uint", Uint),
        T::Rgba8Sint => ("rgba8sint", Sint),
        T::Rgba16Uint => ("rgba16uint", Uint),
        T::Rgba16Sint => ("rgba16sint", Sint),
        T::Rgba16Float => ("rgba16float", Float),
        T::R32Uint => ("r32uint", Uint),
        T::R32Sint => ("r32sint", Sint),
        T::R32Float => ("r32float", Float),
        T::Rg32Uint => ("rg32uint", Uint),
        T::Rg32Sint => ("rg32sint", Sint),
        T::Rg32Float => ("rg32float", Float),
        T::Rgba32Uint => ("rgba32uint", Uint),
        T::Rgba32Sint => ("rgba32sint", Sint),
        T::Rgba32Float => ("rgba32float", Float),
        _ => return None,
    };
    Some(wgsl::StorageFormat { name, numeric })
}

#[cfg(test)]
mod tests {
    use super::{held_attachment_format, sampled_texture_format, widen, Widen};
    use switch_core::gpu::pipeline::Format;
    use switch_core::gpu::surface::ColorFormat;

    /// Browser devices never report the 16-bit norm formats.
    #[test]
    fn a_sixteen_bit_norm_texture_is_widened_only_where_it_has_to_be() {
        let native = wgpu::Features::TEXTURE_FORMAT_16BIT_NORM;
        assert_eq!(
            sampled_texture_format(native, Format::R16Unorm).unwrap(),
            (wgpu::TextureFormat::R16Unorm, Widen::None),
            "a device that holds the format itself should be given it"
        );

        let web = wgpu::Features::FLOAT32_FILTERABLE;
        for (format, wanted, how) in [
            (
                Format::R16Unorm,
                wgpu::TextureFormat::R32Float,
                Widen::Unorm16,
            ),
            (
                Format::Rg16Snorm,
                wgpu::TextureFormat::Rg32Float,
                Widen::Snorm16,
            ),
            (
                Format::Rgba16Unorm,
                wgpu::TextureFormat::Rgba32Float,
                Widen::Unorm16,
            ),
        ] {
            assert_eq!(
                sampled_texture_format(web, format).unwrap(),
                (wanted, how),
                "{format:?} should widen where the device cannot hold it"
            );
        }

        assert!(sampled_texture_format(wgpu::Features::empty(), Format::R16Unorm).is_err());
        assert!(sampled_texture_format(web, Format::Bc1RgbaUnorm).is_err());
    }

    /// A target is held in its own format where the device renders into it, as the float
    /// sibling where only that is filterable, and refused where neither is.
    #[test]
    fn a_target_is_held_as_the_device_can_render_it() {
        // The feature makes the format sampleable, not renderable, and holds no stand-in.
        let native = wgpu::Features::TEXTURE_FORMAT_16BIT_NORM;
        assert!(held_attachment_format(native, Format::Rgba16Unorm).is_err());
        assert_eq!(
            held_attachment_format(wgpu::Features::empty(), Format::Rgba8Unorm).unwrap(),
            (wgpu::TextureFormat::Rgba8Unorm, Widen::None)
        );
        let web = wgpu::Features::FLOAT32_FILTERABLE;
        assert_eq!(
            held_attachment_format(web, Format::Rgba16Unorm).unwrap(),
            (wgpu::TextureFormat::Rgba32Float, Widen::Unorm16)
        );
        assert!(held_attachment_format(web, Format::Rgba16Snorm).is_err());
        assert!(held_attachment_format(wgpu::Features::empty(), Format::Rgba16Unorm).is_err());
        assert!(held_attachment_format(web, Format::Bc1RgbaUnorm).is_err());
    }

    /// An `f32` holds `v / 65535` exactly.
    #[test]
    fn a_widened_channel_is_the_number_the_rasterizer_decodes() {
        // `0xEE` is R16Unorm and `0xEF` R16Snorm.
        for (raw_format, how) in [(0xEE, Widen::Unorm16), (0xEF, Widen::Snorm16)] {
            let reference = ColorFormat::from_raw(raw_format).expect("a 16-bit red format");
            let stored = [
                0u16, 1, 0x0100, 0x1234, 0x7fff, 0x8000, 0x8001, 0xfffe, 0xffff,
            ];
            let row: Vec<u8> = stored.iter().flat_map(|s| s.to_le_bytes()).collect();
            let widened = widen(&row, how);
            assert_eq!(widened.len(), row.len() * 2, "{how:?}");
            for (value, chunk) in stored.iter().zip(widened.as_chunks::<4>().0) {
                let got = f32::from_le_bytes(*chunk);
                let want = reference.decode(u128::from(*value)).expect("a decode")[0];
                assert_eq!(got, want, "{how:?} of {value:#06x}");
            }
        }
    }
}
