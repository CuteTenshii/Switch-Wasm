//! The A32 block cache, and running its blocks on the core.
//!
//! `switch_jit::a32` translates the blocks; [`exec`] runs them through the
//! interpreter's helpers, entering the emitted form when there is one.

mod exec;

use crate::IdMap;
use std::rc::Rc;
use switch_jit::a32::{Block, Kind, Offset, Op, Operand, Term, TermKind, ALWAYS};

/// Blocks cached before the cache starts over.
pub(super) const MAX_BLOCKS: usize = 32 * 1024;

/// Direct-mapped lookup slots, indexed by entry address.
const LOOKUP_SLOTS: usize = 4096;

/// Translated blocks by entry address, and the pages they were read from.
#[derive(Debug)]
pub(super) struct Cache {
    /// Last block per slot; a hint checked against the block's entry address.
    lookup: Vec<Option<Rc<Block>>>,
    blocks: IdMap<u32, Rc<Block>>,
    by_page: IdMap<u32, Vec<u32>>,
}

impl Default for Cache {
    fn default() -> Cache {
        Cache {
            lookup: vec![None; LOOKUP_SLOTS],
            blocks: IdMap::default(),
            by_page: IdMap::default(),
        }
    }
}

impl Cache {
    fn slot(pc: u32) -> usize {
        (pc >> 2) as usize & (LOOKUP_SLOTS - 1)
    }

    pub(super) fn len(&self) -> usize {
        self.blocks.len()
    }

    pub(super) fn get(&mut self, pc: u32) -> Option<Rc<Block>> {
        let slot = Self::slot(pc);
        if let Some(block) = &self.lookup[slot] {
            if block.start == pc {
                return Some(block.clone());
            }
        }
        let block = self.blocks.get(&pc)?.clone();
        self.lookup[slot] = Some(block.clone());
        Some(block)
    }

    pub(super) fn insert(&mut self, block: Rc<Block>) {
        for &page in &block.pages {
            self.by_page.entry(page).or_default().push(block.start);
        }
        self.lookup[Self::slot(block.start)] = Some(block.clone());
        self.blocks.insert(block.start, block);
    }

    /// Drop every block read from one of `pages`, returning them so their
    /// compiled forms can be unchained before they are released.
    pub(super) fn invalidate(&mut self, pages: &[u32]) -> Vec<Rc<Block>> {
        let mut dropped = Vec::new();
        for page in pages {
            for start in self.by_page.remove(page).into_iter().flatten() {
                dropped.extend(self.blocks.remove(&start));
            }
        }
        if !dropped.is_empty() {
            self.lookup.fill(None);
        }
        dropped
    }

    pub(super) fn clear(&mut self) -> usize {
        let dropped = self.blocks.len();
        self.blocks.clear();
        self.by_page.clear();
        self.lookup.fill(None);
        dropped
    }
}
