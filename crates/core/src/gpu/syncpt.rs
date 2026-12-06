//! host1x syncpoints and the `/dev/nvhost-ctrl` event slots.
//!
//! The counters are atomic and shared ([`Syncpoints`]): the GPU raises them as its work
//! finishes, and the driver and guests read them.

use crate::{Error, Result};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;

pub const SYNCPT_COUNT: usize = 192;
pub const EVENT_COUNT: usize = 64;

/// Lower ids are reserved for VI/ISP/display engines.
const FIRST_ALLOCATABLE: u32 = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct NvFence {
    pub id: u32,
    pub value: u32,
}

impl NvFence {
    /// The id nvhost uses for "no fence".
    pub const INVALID_ID: u32 = 0xFFFF_FFFF;

    pub fn invalid() -> NvFence {
        NvFence {
            id: NvFence::INVALID_ID,
            value: 0,
        }
    }

    pub fn is_valid(&self) -> bool {
        self.id != NvFence::INVALID_ID
    }
}

/// A registered `/dev/nvhost-ctrl` event slot (`EVENT_REGISTER`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EventSlot {
    pub registered: bool,
    pub fence: NvFence,
    pub signalled: bool,
}

/// Whether `value` is at or past `threshold`, wrapping as the hardware compares.
fn reached(value: u32, threshold: u32) -> bool {
    value.wrapping_sub(threshold) as i32 >= 0
}

/// The syncpoint counters alone: what the GPU raises as work finishes and the driver reads.
/// Shared, so whatever runs the work can raise them while the driver reads them.
#[derive(Debug)]
pub struct Syncpoints {
    values: [AtomicU32; SYNCPT_COUNT],
}

impl Default for Syncpoints {
    fn default() -> Self {
        Syncpoints {
            values: [const { AtomicU32::new(0) }; SYNCPT_COUNT],
        }
    }
}

impl Syncpoints {
    fn value(&self, id: u32) -> Result<&AtomicU32> {
        self.values
            .get(id as usize)
            .ok_or_else(|| Error::Gpu(format!("host1x: syncpoint {} out of range", id)))
    }

    pub fn read(&self, id: u32) -> Result<u32> {
        Ok(self.value(id)?.load(Ordering::Acquire))
    }

    pub fn increment(&self, id: u32) -> Result<u32> {
        Ok(self
            .value(id)?
            .fetch_add(1, Ordering::AcqRel)
            .wrapping_add(1))
    }

    /// Raise the counter to `value`; it never moves backwards.
    pub fn set(&self, id: u32, value: u32) -> Result<()> {
        let _ = self
            .value(id)?
            .try_update(Ordering::AcqRel, Ordering::Acquire, |now| {
                (!reached(now, value)).then_some(value)
            });
        Ok(())
    }

    /// Wrapping comparison, as the hardware does it.
    pub fn is_expired(&self, id: u32, threshold: u32) -> Result<bool> {
        Ok(reached(self.read(id)?, threshold))
    }
}

/// host1x as the driver sees it: the shared counters, plus which syncpoints are taken, the
/// highest value work handed out will raise each to, and the event slots.
#[derive(Debug)]
pub struct Host1x {
    points: Arc<Syncpoints>,
    /// Highest value any outstanding job will raise each counter to.
    max: [u32; SYNCPT_COUNT],
    allocated: [bool; SYNCPT_COUNT],
    pub events: [EventSlot; EVENT_COUNT],
}

impl Default for Host1x {
    fn default() -> Self {
        Host1x::new()
    }
}

impl std::ops::Deref for Host1x {
    type Target = Syncpoints;

    fn deref(&self) -> &Syncpoints {
        &self.points
    }
}

impl Host1x {
    pub fn new() -> Host1x {
        Host1x {
            points: Arc::default(),
            max: [0; SYNCPT_COUNT],
            allocated: [false; SYNCPT_COUNT],
            events: [EventSlot::default(); EVENT_COUNT],
        }
    }

    /// The counters, for whatever runs the work to raise.
    pub fn points(&self) -> Arc<Syncpoints> {
        Arc::clone(&self.points)
    }

    pub fn allocate(&mut self) -> Result<u32> {
        let free = self.allocated.iter_mut().enumerate();
        for (id, allocated) in free.skip(FIRST_ALLOCATABLE as usize) {
            if !*allocated {
                *allocated = true;
                return Ok(id as u32);
            }
        }
        Err(Error::Gpu("host1x: no free syncpoints".into()))
    }

    pub fn release(&mut self, id: u32) {
        if let Some(allocated) = self.allocated.get_mut(id as usize) {
            *allocated = false;
        }
    }

    /// The highest value outstanding work will raise `id` to; the counter itself once it has
    /// gone past everything reserved.
    pub fn read_max(&self, id: u32) -> Result<u32> {
        let value = self.read(id)?;
        let max = self.max[id as usize];
        Ok(if reached(value, max) { value } else { max })
    }

    /// Whether `id` has not reached `threshold` yet but work handed out will raise it there.
    pub fn is_outstanding(&self, id: u32, threshold: u32) -> Result<bool> {
        Ok(!self.is_expired(id, threshold)? && reached(self.read_max(id)?, threshold))
    }

    /// Reserve `count` future increments and return the resulting threshold.
    pub fn incr_max(&mut self, id: u32, count: u32) -> Result<u32> {
        let max = self.read_max(id)?.wrapping_add(count);
        self.max[id as usize] = max;
        Ok(max)
    }

    pub fn register_event(&mut self, slot: u32) -> Result<()> {
        let e = self
            .events
            .get_mut(slot as usize)
            .ok_or_else(|| Error::Gpu(format!("host1x: event slot {} out of range", slot)))?;
        *e = EventSlot {
            registered: true,
            fence: NvFence::invalid(),
            signalled: false,
        };
        Ok(())
    }

    pub fn unregister_event(&mut self, slot: u32) -> Result<()> {
        let e = self
            .events
            .get_mut(slot as usize)
            .ok_or_else(|| Error::Gpu(format!("host1x: event slot {} out of range", slot)))?;
        *e = EventSlot::default();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allocation_hands_out_distinct_points() {
        let mut h = Host1x::new();
        let a = h.allocate().unwrap();
        let b = h.allocate().unwrap();
        assert_ne!(a, b);
        h.release(a);
        assert_eq!(h.allocate().unwrap(), a);
    }

    #[test]
    fn incr_max_then_increment_expires_the_fence() {
        let mut h = Host1x::new();
        let id = h.allocate().unwrap();
        let threshold = h.incr_max(id, 1).unwrap();
        assert!(!h.is_expired(id, threshold).unwrap());
        h.increment(id).unwrap();
        assert!(h.is_expired(id, threshold).unwrap());
    }

    #[test]
    fn expiry_uses_wrapping_comparison() {
        let mut h = Host1x::new();
        let id = h.allocate().unwrap();
        h.set(id, 5).unwrap();
        assert!(h.is_expired(id, 0xFFFF_FFF0).unwrap());
        assert!(!h.is_expired(id, 6).unwrap());
    }

    /// Whatever runs the work holds its own handle on the counters, and the driver sees what
    /// it raises.
    #[test]
    fn a_fence_raised_through_another_handle_is_expired_for_the_driver() {
        let mut h = Host1x::new();
        let id = h.allocate().unwrap();
        let threshold = h.incr_max(id, 2).unwrap();
        let points = h.points();
        points.increment(id).unwrap();
        assert!(!h.is_expired(id, threshold).unwrap());
        points.set(id, threshold).unwrap();
        assert!(h.is_expired(id, threshold).unwrap());
    }

    /// Increments nothing reserved, as a pushbuffer's own syncpoint methods make, leave the
    /// counter ahead of the reservations; the next reservation starts from the counter.
    #[test]
    fn a_reservation_after_unreserved_increments_starts_from_the_counter() {
        let mut h = Host1x::new();
        let id = h.allocate().unwrap();
        for _ in 0..3 {
            h.increment(id).unwrap();
        }
        assert_eq!(h.read_max(id).unwrap(), 3);
        let threshold = h.incr_max(id, 1).unwrap();
        assert_eq!(threshold, 4);
        assert!(!h.is_expired(id, threshold).unwrap());
    }

    #[test]
    fn a_counter_is_never_set_backwards() {
        let mut h = Host1x::new();
        let id = h.allocate().unwrap();
        h.set(id, 5).unwrap();
        h.set(id, 3).unwrap();
        assert_eq!(h.read(id).unwrap(), 5);
    }

    #[test]
    fn out_of_range_syncpoint_errors() {
        let h = Host1x::new();
        assert!(h.read(SYNCPT_COUNT as u32).is_err());
    }
}
