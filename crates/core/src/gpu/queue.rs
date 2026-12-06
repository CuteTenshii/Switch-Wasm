//! Work for the [`Executor`](super::Executor) in the order the driver handed it over, and
//! what the executor publishes back. The driver never waits on the executor: it queues
//! commands and reads the snapshots, so the executor can run behind it, or on another worker.

use super::activity::GpuActivity;
use super::exec::GpuStats;
use super::renderer::{DeviceTiming, PostFilter};
use super::syncpt::{NvFence, Syncpoints};
use super::vmm::AddressSpace;
use super::{DisplayBuffer, Framebuffer};
use crate::mem::AddressSpace as GuestMemory;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

/// One piece of work, or a change to what work runs against.
#[derive(Debug)]
pub enum Command {
    OpenChannel {
        id: u32,
        owner: u64,
        syncpt: u32,
    },
    CloseChannel(u32),
    BindChannel {
        id: u32,
        as_id: u32,
    },
    /// The driver's address space `as_id` as it now stands.
    SetSpace {
        as_id: u32,
        space: Box<AddressSpace>,
    },
    CloseSpace(u32),
    Submit {
        channel: u32,
        mem: GuestMemory,
        entries: Vec<u64>,
        fence: NvFence,
    },
    /// Present `buffer`, whose plane is at `base` in `mem`, on `layer`.
    Present {
        layer: u64,
        mem: GuestMemory,
        buffer: DisplayBuffer,
        base: u64,
    },
    ForgetBuffer(u32),
    RemoveLayer(u64),
    ForceSoftware(bool),
    DeviceTiming(DeviceTiming),
    PostFilter(PostFilter),
    ShowOnDevice,
    BlankDeviceScreen,
    /// Write the renderer's report into [`Published::report`].
    Report,
}

/// What the executor last made known, for the driver to read without waiting on it.
#[derive(Debug, Default)]
pub struct Published {
    /// Frames presented since the title started; the driver resets it for a new title.
    pub frames: AtomicU64,
    pub framebuffer: Mutex<Arc<Framebuffer>>,
    pub stats: Mutex<GpuStats>,
    /// Activity not yet taken by the driver.
    pub activity: Mutex<GpuActivity>,
    /// The renderer's report as a JSON object, as of the last [`Command::Report`].
    pub report: Mutex<String>,
    pub lost: Mutex<Option<String>>,
    pub has_screen: AtomicBool,
}

/// A lock that a panic while it was held does not poison for everyone else.
pub(crate) fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Commands on their way to the executor, and what it publishes.
#[derive(Debug, Default)]
pub struct Queue {
    commands: Mutex<VecDeque<Command>>,
    /// Bumped with every command queued and at close, for an executor waiting on another
    /// worker.
    pub doorbell: AtomicU32,
    /// Set when the driver is gone: nothing more will be queued.
    closed: AtomicBool,
    /// Set by an executor about to wait on the doorbell, taken by the next command.
    waiting: AtomicBool,
    /// How many of the commands are presents.
    presents: AtomicUsize,
    waker: OnceLock<fn(&AtomicU32)>,
    /// The counters the executor raises as work finishes.
    pub points: Arc<Syncpoints>,
    pub published: Arc<Published>,
}

impl Queue {
    pub fn new(points: Arc<Syncpoints>, published: Arc<Published>) -> Queue {
        Queue {
            commands: Mutex::default(),
            doorbell: AtomicU32::new(0),
            closed: AtomicBool::new(false),
            waiting: AtomicBool::new(false),
            presents: AtomicUsize::new(0),
            waker: OnceLock::new(),
            points,
            published,
        }
    }

    pub fn push(&self, command: Command) {
        let mut commands = lock(&self.commands);
        if matches!(command, Command::Present { .. }) {
            self.presents.fetch_add(1, Ordering::AcqRel);
        }
        commands.push_back(command);
        drop(commands);
        self.ring();
    }

    fn ring(&self) {
        self.doorbell.fetch_add(1, Ordering::SeqCst);
        if self.waiting.swap(false, Ordering::SeqCst) {
            if let Some(wake) = self.waker.get() {
                wake(&self.doorbell);
            }
        }
    }

    /// How to wake a worker waiting on the doorbell: an atomic add alone wakes no one.
    pub fn set_waker(&self, waker: fn(&AtomicU32)) {
        let _ = self.waker.set(waker);
    }

    /// The executor is about to wait on the doorbell: the next command wakes it. Call after
    /// reading the doorbell value waited on, so a command between the two is not missed.
    pub fn will_wait(&self) {
        self.waiting.store(true, Ordering::SeqCst);
    }

    /// Nothing more will be queued; an executor serving this queue can let it go.
    pub fn close(&self) {
        self.closed.store(true, Ordering::Release);
        self.ring();
    }

    pub fn is_closed(&self) -> bool {
        self.closed.load(Ordering::Acquire)
    }

    pub fn pop(&self) -> Option<Command> {
        let command = lock(&self.commands).pop_front();
        if matches!(command, Some(Command::Present { .. })) {
            self.presents.fetch_sub(1, Ordering::AcqRel);
        }
        command
    }

    /// Presents queued that the executor has not taken yet.
    pub fn presents(&self) -> usize {
        self.presents.load(Ordering::Acquire)
    }

    pub fn is_empty(&self) -> bool {
        lock(&self.commands).is_empty()
    }

    pub fn len(&self) -> usize {
        lock(&self.commands).len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_command_and_the_close_ring_the_doorbell() {
        let queue = Queue::default();
        let rung = || queue.doorbell.load(Ordering::Acquire);
        let before = rung();
        queue.push(Command::ShowOnDevice);
        let after_push = rung();
        assert_ne!(after_push, before);
        assert!(!queue.is_closed());
        queue.close();
        assert_ne!(rung(), after_push);
        assert!(queue.is_closed());
    }

    #[test]
    fn a_command_wakes_a_waiting_executor_once() {
        static WOKEN: AtomicU32 = AtomicU32::new(0);
        let queue = Queue::default();
        queue.set_waker(|_| {
            WOKEN.fetch_add(1, Ordering::SeqCst);
        });
        queue.push(Command::ShowOnDevice);
        assert_eq!(
            WOKEN.load(Ordering::SeqCst),
            0,
            "woke an executor that was not waiting"
        );
        queue.will_wait();
        queue.push(Command::ShowOnDevice);
        queue.push(Command::ShowOnDevice);
        assert_eq!(WOKEN.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn commands_come_out_in_the_order_they_went_in() {
        let queue = Queue::default();
        queue.push(Command::CloseChannel(1));
        queue.push(Command::CloseChannel(2));
        assert!(matches!(queue.pop(), Some(Command::CloseChannel(1))));
        assert!(matches!(queue.pop(), Some(Command::CloseChannel(2))));
        assert!(queue.pop().is_none());
        assert!(queue.is_empty());
    }
}
