// The GPU worker, started by the page: the core's module on the system worker's shared memory,
// running the GPU work the session queues, with the WebGPU device and the canvas, so the guest
// never waits on a draw.

import type { GpuPageMessage } from '../shared/protocol';
import { resetGpu, tryGpu } from './gpu';
import { workerLog } from './log';
import { explainFailure, setCore, type WasmExports } from './wasm';
import {
  initSync, switch_attach_screen, switch_clear_screen, switch_gpu_drain, switch_gpu_serve, switch_present,
} from '@core/switch_wasm.js';

// From the system worker, over the port: the compiled core and its memory, then each session's
// queue as it comes, and the page's requests to blank the screen.
export type ExecutorMessage =
  | { module: WebAssembly.Module; memory: WebAssembly.Memory }
  | { queue: number }
  | { clear: true };

// To the system worker, over the port: whether the module started, and how long each frame
// took to paint. Log lines go to the page directly.
export type ExecutorReply =
  | { started: true }
  | { started: false; error: string }
  | { painted: number };

// While work waits on the device, the longest to wait for more before draining again. The
// device answers through this worker's event loop, so the worker must never block.
const DEVICE_POLL_MS = 1;
// With nothing queued, how often to look anyway, so a lost device is replaced.
const IDLE_POLL_MS = 100;

// ES2023's lib has no `Atomics.waitAsync`, and not every browser has it.
type WaitAsync = (
  view: Int32Array, index: number, value: number, timeout: number,
) => { async: false; value: string } | { async: true; value: Promise<string> };
const waitAsync = (Atomics as unknown as { waitAsync?: WaitAsync }).waitAsync;

const ctx = self as unknown as DedicatedWorkerGlobalScope;

let port: MessagePort | null = null;
let memory: WebAssembly.Memory | null = null;
// Bumped for each session served, so the loop serving an earlier one ends.
let serving = 0;

function reply(message: ExecutorReply): void {
  port?.postMessage(message);
}

ctx.onmessage = (e: MessageEvent<GpuPageMessage>) => {
  const message = e.data;
  if ('port' in message) {
    port = message.port;
    port.onmessage = (from: MessageEvent<ExecutorMessage>) => fromSystem(from.data);
    return;
  }
  try {
    switch_attach_screen(message.canvas);
  } catch (err) {
    workerLog('[display] the screen could not be attached: ' + String(err), 'error');
  }
};

function fromSystem(message: ExecutorMessage): void {
  if ('module' in message) {
    try {
      setCore(initSync({ module: message.module, memory: message.memory }) as unknown as WasmExports);
      memory = message.memory;
      reply({ started: true });
    } catch (err) {
      reply({ started: false, error: String(err) });
    }
  } else if ('queue' in message) {
    const doorbell = switch_gpu_serve(message.queue);
    resetGpu();
    void serve(doorbell, ++serving);
  } else {
    switch_clear_screen();
  }
}

async function serve(doorbell: number, generation: number): Promise<void> {
  for (;;) {
    if (generation !== serving || !memory) return;
    // Taken before draining, so a command queued during the drain rings a bell already rung.
    const bell = new Int32Array(memory.buffer, doorbell, 1);
    const seen = Atomics.load(bell, 0);
    let status: number;
    try {
      status = switch_gpu_drain();
      paint();
      tryGpu();
    } catch (err) {
      workerLog('[gpu] the GPU worker stopped: ' + explainFailure(err), 'error');
      return;
    }
    if (status < 0) return;
    await rung(bell, seen, status > 0 ? DEVICE_POLL_MS : IDLE_POLL_MS);
  }
}

// Resolves once the doorbell moves past `seen`, or after `ms`.
function rung(bell: Int32Array, seen: number, ms: number): Promise<unknown> {
  if (!waitAsync) return new Promise((resolve) => setTimeout(resolve, DEVICE_POLL_MS));
  const wait = waitAsync(bell, 0, seen, ms);
  return wait.async ? wait.value : nextTask();
}

// A zero-delay task, not a microtask: the browser shows a painted frame and the device answers
// only between tasks, and a `setTimeout` chain is clamped to 4 ms.
const tick = new MessageChannel();
function nextTask(): Promise<void> {
  return new Promise((resolve) => {
    tick.port1.onmessage = () => resolve();
    tick.port2.postMessage(null);
  });
}

function paint(): void {
  const at = performance.now();
  if (switch_present()) reply({ painted: performance.now() - at });
}
