// The link to the GPU worker (`executor.ts`), which the page starts and which runs the session's
// GPU work beside the guest. Until it has started, and for good if it cannot, the GPU runs on
// this worker between slices.

import type { ExecutorMessage, ExecutorReply } from './executor';
import { tryGpu } from './gpu';
import { workerLog } from './log';
import { switch_attach_screen, switch_clear_screen, switch_gpu_hand_off, switch_present } from '@core/switch_wasm.js';

let port: MessagePort | null = null;
// Whether it is known which worker runs the GPU.
let decided = false;
// How long the GPU worker took to paint the newest frame since the last slice took it.
let paintedMs: number | null = null;

// The page's port to the GPU worker, or why it has none.
let link!: (port: MessagePort | string) => void;
const linked = new Promise<MessagePort | string>((resolve) => {
  link = resolve;
});
let isLinked = false;
// Ends the wait for the GPU worker to start, which a worker that failed to load never ends.
let abandonStart: ((why: string) => void) | null = null;

// The page's port to the GPU worker, or why the GPU worker failed, which can follow the port.
export function linkGpuWorker(to: MessagePort | string): void {
  if (typeof to === 'string' && abandonStart) {
    abandonStart(to);
  } else if (!isLinked) {
    isLinked = true;
    link(to);
  } else if (typeof to === 'string') {
    workerLog(`[gpu] ${to}`, 'error');
  }
}

function send(message: ExecutorMessage): void {
  port?.postMessage(message);
}

// Start the core on the GPU worker, on this worker's module and shared memory, and hand it the
// session's GPU work. Resolves once it is known which worker runs the GPU; call before the
// session runs.
export async function startGpuWorker(module: WebAssembly.Module, memory: WebAssembly.Memory): Promise<void> {
  const to = await linked;
  if (typeof to === 'string') {
    workerLog(`[gpu] no GPU worker, so the GPU runs between slices: ${to}`, 'warn');
    decided = true;
    return;
  }
  await new Promise<void>((resolve) => {
    const settle = (started: boolean): void => {
      abandonStart = null;
      decided = true;
      if (started) port = to;
      else to.close();
      resolve();
    };
    abandonStart = (why) => {
      workerLog(`[gpu] no GPU worker, so the GPU runs between slices: ${why}`, 'warn');
      settle(false);
    };
    to.onmessage = (e: MessageEvent<ExecutorReply>) => {
      const reply = e.data;
      if ('painted' in reply) {
        paintedMs = reply.painted;
        return;
      }
      // A start answered after the page said the worker failed comes too late to use.
      if (decided) return;
      if (reply.started) {
        settle(true);
        send({ queue: switch_gpu_hand_off() });
      } else {
        abandonStart?.(reply.error);
      }
    };
    to.postMessage({ module, memory } satisfies ExecutorMessage);
  });
}

// Whether the GPU worker runs the GPU; known once `startGpuWorker` has resolved.
export function onGpuWorker(): boolean {
  return port !== null;
}

// The page's canvas, when the GPU runs on this worker; the GPU worker takes it from the page.
export function attachScreen(to: OffscreenCanvas): void {
  try {
    switch_attach_screen(to);
  } catch (err) {
    workerLog('[display] the screen could not be attached: ' + String(err), 'error');
  }
}

export function clearScreen(): void {
  if (port) send({ clear: true });
  else switch_clear_screen();
}

// Open a device on this worker when it runs the GPU itself.
export function tryGpuHere(): void {
  if (decided && !port) tryGpu();
}

// How long the newest frame took to paint, or null if none was painted since the last call.
export function paint(): number | null {
  if (port) {
    const ms = paintedMs;
    paintedMs = null;
    return ms;
  }
  const at = performance.now();
  return switch_present() ? performance.now() - at : null;
}
