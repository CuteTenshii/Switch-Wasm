//! The stencil test and its ops.

use super::fragment::depth_test_passes;
use crate::gpu::engine::threed::StencilFace;

impl StencilFace {
    /// Whether `stored` passes: the masked reference against the masked stored value.
    pub(super) fn passes(&self, stored: u8) -> bool {
        let reference = f32::from(self.reference & self.compare_mask);
        let stored = f32::from(stored & self.compare_mask);
        depth_test_passes(self.func, reference, stored)
    }

    /// `stored` after `op`, with only the write mask's bits changed.
    pub(super) fn apply(&self, op: u32, stored: u8) -> u8 {
        let result = match op {
            0 | 2 => 0,
            0x1E01 | 3 => self.reference,
            0x1E02 | 4 => stored.saturating_add(1),
            0x1E03 | 5 => stored.saturating_sub(1),
            0x150A | 6 => !stored,
            0x8507 | 7 => stored.wrapping_add(1),
            0x8508 | 8 => stored.wrapping_sub(1),
            _ => stored, // Keep (1, 0x1E00), and anything unrecognised.
        };
        (stored & !self.write_mask) | (result & self.write_mask)
    }
}
