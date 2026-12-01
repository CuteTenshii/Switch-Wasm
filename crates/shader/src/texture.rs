//! The shader-side view of textures: which constant-bank words name a sampled texture, and
//! where its swizzle takes each channel from.

/// nouveau's `TexCbIndex` (bank 15), a default for Mesa-captured test fixtures
/// only; deko3d uses 0.
pub const NOUVEAU_TEX_CB_INDEX: u8 = 15;

/// The byte offset of a `texs` handle. The immediate is a dword index
/// (nouveau emits `texBindBase / 4 + unit`).
pub fn handle_offset(immediate: u16) -> u16 {
    immediate.wrapping_mul(4)
}

/// The constant-bank word a sampling instruction reads its handle from; the
/// backend binds that word's texture at draw time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TextureSlot {
    /// A `tex`/`texs` immediate; see [`handle_offset`].
    Bound(u16),
    /// A bindless `tex.b` handle loaded from this word of any bank.
    Bindless { bank: u8, offset: u16 },
    /// A bindless handle ORed from two words, as NVN splits the image and sampler indices.
    BindlessPair {
        bank: u8,
        offset: u16,
        other_bank: u8,
        other_offset: u16,
    },
    /// Mip level `level` of the `Bound(immediate)` texture, for a `tlds` naming its level.
    Level { immediate: u16, level: u8 },
}

impl TextureSlot {
    /// The bank and byte offset of each word ORed into this slot's handle.
    pub fn handle_words(self, tex_cb_index: u8) -> ((u8, u16), Option<(u8, u16)>) {
        match self {
            TextureSlot::Bound(immediate) | TextureSlot::Level { immediate, .. } => {
                ((tex_cb_index, handle_offset(immediate)), None)
            }
            TextureSlot::Bindless { bank, offset } => ((bank, offset), None),
            TextureSlot::BindlessPair {
                bank,
                offset,
                other_bank,
                other_offset,
            } => ((bank, offset), Some((other_bank, other_offset))),
        }
    }

    /// A key for the WGSL sampling hooks: the top bit marks bindless slots, the next a pair,
    /// the third a level.
    /// A pair keys by its first word, so two pairs sharing it clash; the translator refuses those.
    pub fn key(self) -> u32 {
        match self {
            TextureSlot::Bound(immediate) => u32::from(immediate),
            // Bound immediates are 13 bits, so a level's key sits clear of them.
            TextureSlot::Level { immediate, level } => {
                1 << 29 | u32::from(level) << 16 | u32::from(immediate)
            }
            TextureSlot::Bindless { bank, offset } => {
                1 << 31 | u32::from(bank) << 16 | u32::from(offset)
            }
            TextureSlot::BindlessPair { bank, offset, .. } => {
                1 << 31 | 1 << 30 | u32::from(bank) << 16 | u32::from(offset)
            }
        }
    }
}

/// `TIC2`'s `X_SOURCE`..`W_SOURCE`: a stored channel or a constant per component.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SwizzleSource {
    Zero,
    R,
    G,
    B,
    A,
    One,
}

/// How a sampler blends mip levels (`TSC`'s `mipmap_filter`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum MipFilter {
    /// Level 0 only.
    #[default]
    None,
    Nearest,
    Linear,
}

/// What a sampler says about which mip level a sample reads, in 1/256 of a level as `TSC`
/// stores them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct LodRange {
    pub filter: MipFilter,
    pub bias: i32,
    pub min: u32,
    pub max: u32,
}

impl LodRange {
    /// `lambda` with the sampler's bias, before any clamp; 0 for a sampler with no mip filter.
    pub fn raw(&self, lambda: f32) -> f32 {
        match self.filter {
            MipFilter::None => 0.0,
            _ => lambda + self.bias as f32 / 256.0,
        }
    }

    /// The level a sample reads once `lambda` has its bias and clamps, in an image of `levels`
    /// levels: fractional where the filter blends two, 0 for a sampler with no mip filter.
    pub fn level(&self, lambda: f32, levels: u32) -> f32 {
        if self.filter == MipFilter::None {
            return 0.0;
        }
        let top = (self.max as f32 / 256.0).min(levels.saturating_sub(1) as f32);
        (lambda + self.bias as f32 / 256.0)
            .max(self.min as f32 / 256.0)
            .min(top)
    }
}

/// The level of detail a footprint of `dx` and `dy` texels asks for: the log of the longer side.
/// A footprint of no area has no level, so it is far below any.
pub fn lambda(dx: [f32; 3], dy: [f32; 3]) -> f32 {
    let square = |d: [f32; 3]| d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
    let rho2 = square(dx).max(square(dy));
    if rho2 > 0.0 {
        0.5 * rho2.log2()
    } else {
        -128.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_level_of_detail_is_the_log_of_the_longer_edge() {
        assert_eq!(lambda([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]), 0.0);
        assert_eq!(lambda([2.0, 0.0, 0.0], [0.0, 1.0, 0.0]), 1.0);
        assert_eq!(lambda([0.0, 3.0, 4.0], [0.0, 0.0, 0.0]), 5f32.log2());
        assert_eq!(lambda([0.25, 0.0, 0.0], [0.0, 0.0, 0.0]), -2.0);
        assert_eq!(lambda([0.0; 3], [0.0; 3]), -128.0);
    }

    #[test]
    fn a_sampler_biases_and_clamps_the_level_to_the_image() {
        let range = |filter, bias, min, max| LodRange {
            filter,
            bias,
            min,
            max,
        };
        let linear = range(MipFilter::Linear, 0, 0, 0xfff);
        assert_eq!(linear.level(1.5, 4), 1.5);
        assert_eq!(linear.level(9.0, 4), 3.0, "the last level of four");
        assert_eq!(linear.level(-2.0, 4), 0.0);
        assert_eq!(linear.level(-128.0, 1), 0.0);
        assert_eq!(range(MipFilter::Linear, 128, 0, 0xfff).level(1.0, 4), 1.5);
        assert_eq!(range(MipFilter::Linear, -256, 0, 0xfff).level(1.0, 4), 0.0);
        assert_eq!(range(MipFilter::Nearest, 0, 384, 0xfff).level(0.0, 4), 1.5);
        assert_eq!(range(MipFilter::Nearest, 0, 0, 512).level(5.0, 4), 2.0);
        assert_eq!(range(MipFilter::None, 512, 256, 0xfff).level(3.0, 4), 0.0);
    }
}
