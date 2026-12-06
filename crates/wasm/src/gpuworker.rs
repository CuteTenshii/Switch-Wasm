//! The GPU worker: the session's executor, its device and the canvas on a worker of their
//! own, running the work the system worker queues, so the guest never waits on GPU work.
//! Without one, the executor stays in the session on the system worker.

use std::cell::{Cell, RefCell};
use std::sync::atomic::AtomicU32;
use std::sync::Arc;

use switch_core::gpu::executor::Executor;
use switch_core::gpu::queue::Queue;
use wasm_bindgen::prelude::wasm_bindgen;

struct Served {
    queue: Arc<Queue>,
    exec: Executor,
}

thread_local! {
    /// Set on the GPU worker, which must never reach into the system worker's session.
    static ON_GPU_WORKER: Cell<bool> = const { Cell::new(false) };
    static SERVED: RefCell<Option<Served>> = const { RefCell::new(None) };
}

/// Run `f` on the executor that lives on this thread: the one this GPU worker serves, or on
/// the system worker the session's own unless it was handed off. `None` when there is none.
pub(crate) fn with_executor<T>(f: impl FnOnce(&mut Executor) -> T) -> Option<T> {
    if ON_GPU_WORKER.get() {
        return SERVED.with_borrow_mut(|served| served.as_mut().map(|served| f(&mut served.exec)));
    }
    crate::session_if_live()?.cpu.nv.gpu.executor_here().map(f)
}

/// Hand the session's GPU work to the GPU worker; the queue's slot goes to
/// [`switch_gpu_serve`] there. Call before the session has run anything.
#[wasm_bindgen]
pub fn switch_gpu_hand_off() -> u32 {
    let queue = crate::session().cpu.nv.gpu.hand_off();
    #[cfg(target_arch = "wasm32")]
    queue.set_waker(wake);
    Arc::into_raw(queue) as u32
}

/// Wake the GPU worker from its `Atomics.waitAsync` on `doorbell`.
#[cfg(target_arch = "wasm32")]
fn wake(doorbell: &AtomicU32) {
    use wasm_bindgen::JsCast;
    let memory = wasm_bindgen::memory().unchecked_into::<js_sys::WebAssembly::Memory>();
    let words = js_sys::Int32Array::new(&memory.buffer());
    let _ = js_sys::Atomics::notify(&words, doorbell.as_ptr() as u32 / 4);
}

/// Serve the queue `slot` names on this worker, the GPU worker, in place of any earlier one.
/// Returns its doorbell's address, a 32-bit counter bumped with every command queued.
#[wasm_bindgen]
pub fn switch_gpu_serve(slot: u32) -> u32 {
    crate::install_panic_hook();
    ON_GPU_WORKER.set(true);
    // SAFETY: `slot` came from `switch_gpu_hand_off`, which gave up one count for this call.
    let queue = unsafe { Arc::from_raw(slot as *const Queue) };
    let doorbell = std::ptr::from_ref::<AtomicU32>(&queue.doorbell) as u32;
    let exec = Executor::serving(&queue);
    SERVED.with_borrow_mut(|served| *served = Some(Served { queue, exec }));
    doorbell
}

/// Run the work queued for this GPU worker: 1 while some waits on the device, to drain again
/// once it has had time to answer; 0 when it has all run; -1 once the session is gone, and
/// with it the executor and its device. The next command queued after it returns wakes a
/// wait on the doorbell.
#[wasm_bindgen]
pub fn switch_gpu_drain() -> i32 {
    SERVED.with_borrow_mut(|slot| {
        let Some(served) = slot else {
            return -1;
        };
        // Read first: everything queued before the close still runs.
        let closed = served.queue.is_closed();
        let waiting = served.exec.drain(&served.queue);
        if closed {
            *slot = None;
            return -1;
        }
        served.queue.will_wait();
        i32::from(waiting)
    })
}
