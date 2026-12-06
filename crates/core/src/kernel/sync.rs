//! Mutexes, condition variables and the address arbiter.

use crate::cpu::*;

/// How an `svcWaitForAddress` resolved.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArbiterWait {
    /// The predicate held and the caller is now blocked.
    Blocked,
    /// The word did not hold the expected value; nothing to wait for.
    Mismatch,
    /// The predicate held but the timeout was zero.
    TimedOut,
}

/// Mutex word bit meaning unlock must go through `svcArbitrateUnlock`.
pub(crate) const MUTEX_HAS_LISTENERS: u32 = 0x4000_0000;

/// Written into a condvar's word while a thread waits; `nn::os` skips the signal syscall when it is zero.
const CONDVAR_HAS_WAITERS: u32 = 1;

impl Cpu {
    // ---- mutexes and condition variables ----
    //
    // The lock word holds the owner's handle plus MUTEX_HAS_LISTENERS when contended;
    // libnx re-reads it, so ownership must really move.

    /// `svcArbitrateLock`: block until the owner releases, unless the word already changed.
    pub(crate) fn arbitrate_lock(&mut self, owner: u32, addr: u64, _self_handle: u32) {
        self.ensure_main_thread();
        let word = self.mem.read_u32(addr).unwrap_or(0);
        // Without the listeners bit the owner's unlock would never come here,
        // so the request is stale: the guest re-reads the word and retries.
        if word != owner | MUTEX_HAS_LISTENERS || owner == 0 {
            return;
        }
        self.machine.process_mut(self.pid).threads[self.current_thread].state =
            ThreadState::WaitMutex(addr);
        self.reschedule();
    }

    /// `svcArbitrateUnlock`: hand the mutex to a waiter, or clear it.
    pub(crate) fn arbitrate_unlock(&mut self, addr: u64) {
        self.ensure_main_thread();
        let waiters: Vec<usize> = (0..self.process().threads.len())
            .filter(|&i| self.process().threads[i].state == ThreadState::WaitMutex(addr))
            .collect();
        match waiters.first() {
            Some(&next) => {
                let mut handle = self.process().threads[next].handle as u32;
                if waiters.len() > 1 {
                    handle |= MUTEX_HAS_LISTENERS;
                }
                let _ = self.mem.write_u32(addr, handle);
                self.process_mut().threads[next].state = ThreadState::Runnable;
            }
            None => {
                let _ = self.mem.write_u32(addr, 0);
            }
        }
    }

    /// `svcWaitProcessWideKeyAtomic`: release the mutex and block on the condvar,
    /// marking the condvar word so `nn::os` signals it.
    pub(crate) fn wait_process_wide_key(
        &mut self,
        mutex: u64,
        key: u64,
        _self_handle: u32,
        timeout: i64,
    ) {
        self.ensure_main_thread();
        let _ = self.mem.write_u32(key, CONDVAR_HAS_WAITERS);
        self.arbitrate_unlock(mutex);
        let deadline = self.wait_deadline(timeout);
        self.machine.process_mut(self.pid).threads[self.current_thread].state =
            ThreadState::WaitKey {
                key,
                mutex,
                deadline,
            };
        self.reschedule();
    }

    /// Let the other cores read the clock as it now stands.
    pub(crate) fn publish_clock(&self) {
        self.clock
            .store(self.cycles, std::sync::atomic::Ordering::Relaxed);
    }

    /// Wake expired timed waits, at most once per [`TIME_SLICE`] cycles of the clock.
    #[inline(always)]
    pub(crate) fn sweep_timed_waits(&mut self) {
        if self.cycles < self.next_expiry {
            return;
        }
        self.next_expiry = self.cycles.wrapping_add(TIME_SLICE);
        // On the clock rather than the slice, which every switch restarts.
        if !self.machine.cores.is_empty() {
            self.publish_clock();
            self.service_cores();
        }
        self.signal_gpu_events();
        self.expire_timed_waits();
    }

    /// Signal the kernel events of `/dev/nvhost-ctrl` slots whose fences the GPU has passed.
    pub(crate) fn signal_gpu_events(&mut self) {
        for handle in self.machine.nv.take_reached_events() {
            self.signal_event(handle);
        }
    }

    /// Wake every timed wait whose deadline has passed; `nn::os` rechecks its predicate.
    pub(crate) fn expire_timed_waits(&mut self) {
        for pid in self.pids() {
            self.in_process(pid, Cpu::expire_own_timed_waits);
        }
    }

    fn expire_own_timed_waits(&mut self) {
        let now = self.cycles;
        for index in 0..self.process().threads.len() {
            let state = self.process().threads[index].state;
            let deadline = match state {
                ThreadState::WaitKey { deadline, .. }
                | ThreadState::WaitAddress { deadline, .. } => deadline,
                ThreadState::Sleeping { deadline } | ThreadState::WaitEvent { deadline } => {
                    Some(deadline)
                }
                _ => None,
            };
            if !deadline.is_some_and(|at| now >= at) {
                continue;
            }
            match state {
                ThreadState::WaitKey { mutex, .. } => self.wake_condvar_waiter(index, mutex),
                _ => self.process_mut().threads[index].state = ThreadState::Runnable,
            }
        }
    }

    /// Dequeue a condvar waiter holding (or queued for) its mutex, as the kernel does on every wake.
    pub(crate) fn wake_condvar_waiter(&mut self, index: usize, mutex: u64) {
        let handle = self.process().threads[index].handle as u32;
        // Contended: queue up and mark the word so the owner arbitrates its unlock.
        let owner = self.update_word(mutex, |owner| {
            Some(match owner {
                0 => handle,
                _ => owner | MUTEX_HAS_LISTENERS,
            })
        });
        self.process_mut().threads[index].state = match owner {
            Some(0) | None => ThreadState::Runnable,
            Some(_) => ThreadState::WaitMutex(mutex),
        };
    }

    /// Replace the word at `addr` with what `f` makes of it, atomically
    /// against guest code on the other cores; `None` from `f` leaves it.
    /// Returns the word it acted on, or `None` if `f` declined or the word
    /// cannot be read.
    fn update_word(&self, addr: u64, f: impl Fn(u32) -> Option<u32>) -> Option<u32> {
        loop {
            let current = self.mem.read_u32(addr).ok()?;
            let updated = f(current)?;
            match self
                .mem
                .compare_exchange(addr, 4, u64::from(current), u64::from(updated))
            {
                Ok(true) => return Some(current),
                Ok(false) => continue,
                Err(_) => return None,
            }
        }
    }

    /// `svcSignalProcessWideKey`: wake up to `count` waiters (all if negative).
    pub(crate) fn signal_process_wide_key(&mut self, key: u64, count: i32) {
        self.ensure_main_thread();
        let mut woken = 0;
        for i in 0..self.process().threads.len() {
            if count >= 0 && woken >= count {
                break;
            }
            if let ThreadState::WaitKey {
                key: waiting,
                mutex,
                ..
            } = self.process().threads[i].state
            {
                if waiting != key {
                    continue;
                }
                self.wake_condvar_waiter(i, mutex);
                woken += 1;
            }
        }
        // Clear the word once the queue is empty.
        let queued = self.process().threads.iter().any(
            |t| matches!(t.state, ThreadState::WaitKey { key: waiting, .. } if waiting == key),
        );
        if !queued {
            let _ = self.mem.write_u32(key, 0);
        }
    }

    /// Deadline for a `timeout` in nanoseconds; negative waits forever.
    pub(crate) fn wait_deadline(&self, timeout: i64) -> Option<u64> {
        (timeout > 0).then(|| {
            let cycles = (timeout as u128) * u128::from(crate::services::power::CLOCK_RATES_HZ[0])
                / 1_000_000_000;
            self.cycles.wrapping_add(cycles as u64)
        })
    }

    // ---- the address arbiter ----
    //
    // The arbiter word carries no ownership; the kernel only compares it with the caller's value.

    /// `svcWaitForAddress`'s decision, separate from [`Cpu::block_on_address`] so X0 is
    /// written before switching threads.
    pub(crate) fn arbitrate_address(
        &mut self,
        addr: u64,
        arb_type: u32,
        value: i32,
        timeout: i64,
    ) -> ArbiterWait {
        self.ensure_main_thread();
        let holds = |current: u32| match arb_type {
            // WaitIfLessThan, and its atomic-decrement variant.
            0 | 1 => (current as i32) < value,
            // WaitIfEqual.
            2 => current as i32 == value,
            _ => false,
        };
        let held = if arb_type == 1 {
            self.update_word(addr, |current| {
                holds(current).then(|| current.wrapping_sub(1))
            })
            .is_some()
        } else {
            self.mem.read_u32(addr).is_ok_and(holds)
        };
        if !held {
            return ArbiterWait::Mismatch;
        }
        // A zero timeout is a poll.
        if timeout == 0 {
            return ArbiterWait::TimedOut;
        }
        ArbiterWait::Blocked
    }

    /// Park on the arbiter word at `addr`, after [`Cpu::arbitrate_address`] decided to wait.
    pub(crate) fn block_on_address(&mut self, addr: u64, timeout: i64) {
        let deadline = self.wait_deadline(timeout);
        self.machine.process_mut(self.pid).threads[self.current_thread].state =
            ThreadState::WaitAddress { addr, deadline };
        self.reschedule();
    }

    /// `svcSignalToAddress`: wake up to `count` waiters (all if not positive), highest
    /// priority first, after the signal type's compare-and-modify. Reports whether the
    /// word held `value`.
    pub(crate) fn signal_to_address(
        &mut self,
        addr: u64,
        signal_type: u32,
        value: i32,
        count: i32,
    ) -> bool {
        self.ensure_main_thread();
        let mut waiters: Vec<usize> = (0..self.process().threads.len())
            .filter(|&i| {
                matches!(self.process().threads[i].state,
                    ThreadState::WaitAddress { addr: a, .. } if a == addr)
            })
            .collect();
        waiters.sort_by_key(|&i| self.process().threads[i].priority);
        if signal_type != 0 {
            let updated = match signal_type {
                // SignalAndIncrementIfEqual.
                1 => value.wrapping_add(1),
                // SignalAndModifyByWaitingCountIfEqual.
                _ => modify_by_waiting_count(value, count, waiters.len()),
            };
            let swapped = self.update_word(addr, |current| {
                (current as i32 == value).then_some(updated as u32)
            });
            if swapped.is_none() {
                return false;
            }
        }
        let wake = if count <= 0 {
            waiters.len()
        } else {
            waiters.len().min(count as usize)
        };
        for &i in &waiters[..wake] {
            self.process_mut().threads[i].state = ThreadState::Runnable;
        }
        true
    }

    /// The soonest timed-wait deadline: the furthest the clock may idle forward.
    pub(crate) fn earliest_deadline(&self) -> Option<u64> {
        self.processes
            .values()
            .flat_map(|process| &process.threads)
            .filter(|t| !t.paused)
            .filter_map(|t| match t.state {
                ThreadState::WaitKey { deadline, .. }
                | ThreadState::WaitAddress { deadline, .. } => deadline,
                ThreadState::Sleeping { deadline } | ThreadState::WaitEvent { deadline } => {
                    Some(deadline)
                }
                _ => None,
            })
            .min()
    }
}

/// The word `SignalAndModifyByWaitingCountIfEqual` leaves, from the waiters on the address
/// before the wake: one more than `value` with none, one less when the wake takes them all,
/// `value` when some are left. `nn::os` auto-clear light events (word 1 meaning "waiters")
/// rely on it: a word of 0 with a waiter left made the next signal store 2 without waking it.
fn modify_by_waiting_count(value: i32, count: i32, waiters: usize) -> i32 {
    if waiters == 0 {
        value.wrapping_add(1)
    } else if count <= 0 || waiters <= count as usize {
        value.wrapping_sub(1)
    } else {
        value
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A lock word without the listeners bit means the owner let go (and
    /// perhaps took it again) after the waiter marked it: blocking then would
    /// wait for an unlock that never comes to the kernel.
    #[test]
    fn arbitrating_a_word_without_the_listeners_bit_does_not_block() {
        const MUTEX: u64 = 0x6100;
        let mut cpu = Cpu::new();
        cpu.bootstrap();
        cpu.mem.map_zero(0x6000, 0x1000).unwrap();
        cpu.ensure_main_thread();
        // Somewhere to switch to once the main thread blocks.
        let other = cpu.create_thread(0x0800_0000, 0, 0x1000_0000, DEFAULT_THREAD_PRIORITY, 0);
        assert!(cpu.start_thread(other));
        let owner = 0x1234;
        cpu.mem.write_u32(MUTEX, owner).unwrap();
        cpu.arbitrate_lock(owner, MUTEX, 1);
        assert_eq!(cpu.process().threads[0].state, ThreadState::Runnable);

        cpu.mem
            .write_u32(MUTEX, owner | MUTEX_HAS_LISTENERS)
            .unwrap();
        cpu.arbitrate_lock(owner, MUTEX, 1);
        assert_eq!(
            cpu.process().threads[0].state,
            ThreadState::WaitMutex(MUTEX)
        );
    }

    /// A thread queued for a mutex returns from the condvar wait holding it, so
    /// the no-deadline wake-up must not release it while another thread owns it.
    #[test]
    fn waking_all_waiters_leaves_a_queued_thread_off_a_held_mutex() {
        const MUTEX: u64 = 0x6100;
        let mut cpu = Cpu::new();
        cpu.bootstrap();
        cpu.mem.map_zero(0x6000, 0x1000).unwrap();
        cpu.ensure_main_thread();
        let queued = cpu.create_thread(0x0800_0000, 0, 0x1000_0000, DEFAULT_THREAD_PRIORITY, 0);
        assert!(cpu.start_thread(queued));
        let owner = 0x1234;
        cpu.mem.write_u32(MUTEX, owner).unwrap();
        cpu.process_mut().threads[1].state = ThreadState::WaitMutex(MUTEX);
        cpu.wake_all_waiters();
        assert_eq!(
            cpu.process().threads[1].state,
            ThreadState::WaitMutex(MUTEX)
        );

        cpu.mem.write_u32(MUTEX, 0).unwrap();
        cpu.wake_all_waiters();
        assert_eq!(cpu.process().threads[1].state, ThreadState::Runnable);
        let handle = cpu.process().threads[1].handle as u32;
        assert_eq!(cpu.mem.read_u32(MUTEX).unwrap(), handle);
    }

    #[test]
    fn modify_by_waiting_count_says_whether_waiters_are_left() {
        // Nobody waiting, the wake takes all, some left after it.
        assert_eq!(modify_by_waiting_count(1, 1, 0), 2);
        assert_eq!(modify_by_waiting_count(1, 1, 1), 0);
        assert_eq!(modify_by_waiting_count(1, 2, 2), 0);
        assert_eq!(modify_by_waiting_count(1, 1, 2), 1);
        assert_eq!(modify_by_waiting_count(1, -1, 3), 0, "a wake of all");
    }

    /// An `nn::os` auto-clear light event with two waiters: each signal wakes one, the
    /// higher priority first, and the word says "waiters" until the last is woken.
    #[test]
    fn a_light_event_wakes_its_waiters_one_signal_at_a_time() {
        const EVENT: u64 = 0x20_0000_6100;
        let mut cpu = Cpu::new();
        cpu.bootstrap();
        cpu.mem.map_zero(EVENT & !0xFFF, 0x1000).unwrap();
        cpu.ensure_main_thread();
        let low = cpu.create_thread(0x0800_0000, 0, 0x1000_0000, 44, 0);
        let high = cpu.create_thread(0x0800_0000, 0, 0x1000_0000, 43, 0);
        assert!(cpu.start_thread(low) && cpu.start_thread(high));
        let index = |cpu: &Cpu, handle: u64| {
            cpu.process()
                .threads
                .iter()
                .position(|t| t.handle == handle)
                .unwrap()
        };
        for handle in [low, high] {
            let i = index(&cpu, handle);
            cpu.process_mut().threads[i].state = ThreadState::WaitAddress {
                addr: EVENT,
                deadline: None,
            };
        }
        cpu.mem.write_u32(EVENT, 1).unwrap();

        assert!(cpu.signal_to_address(EVENT, 2, 1, 1));
        assert_eq!(cpu.mem.read_u32(EVENT).unwrap(), 1, "a waiter is left");
        assert_eq!(
            cpu.process().threads[index(&cpu, high)].state,
            ThreadState::Runnable
        );
        assert!(matches!(
            cpu.process().threads[index(&cpu, low)].state,
            ThreadState::WaitAddress { .. }
        ));

        assert!(cpu.signal_to_address(EVENT, 2, 1, 1));
        assert_eq!(
            cpu.mem.read_u32(EVENT).unwrap(),
            0,
            "the last waiter took it"
        );
        assert_eq!(
            cpu.process().threads[index(&cpu, low)].state,
            ThreadState::Runnable
        );

        assert!(cpu.signal_to_address(EVENT, 2, 0, 1));
        assert_eq!(cpu.mem.read_u32(EVENT).unwrap(), 1);
        assert!(
            !cpu.signal_to_address(EVENT, 2, 0, 1),
            "the word no longer holds 0"
        );
    }
}
