// Promise-based RPC to the emulator worker over postMessage.

import type { CallRequest, Commands, GpuPageMessage, PageMessage, WorkerMessage } from '../shared/protocol';
import { spawnWorker } from '../shared/spawn';
import executorUrl from '../worker/executor.ts?worker&url';
import workerUrl from '../worker/index.ts?worker&url';
import { log } from './log';

let worker: Worker | null = null;
// The GPU worker, until the emulator worker reports that the GPU runs on it instead.
let gpuWorker: Worker | null = null;
// Whether the emulator worker has reported which worker runs the GPU.
let gpuDecided = false;
let startResolve!: () => void;
let startReject!: (err: Error) => void;
const started = new Promise<void>((resolve, reject) => {
  startResolve = resolve;
  startReject = reject;
});
// Never settles when the start fails, so work queued behind it is dropped.
const readyPromise = started.catch(() => new Promise<void>(() => undefined));

// Why the worker could not start, once it has failed.
let startFailure: string | null = null;

// Whether the worker has loaded the core, which builds its session.
let loaded = false;

/** A message the worker sends unprompted; `rpc.ts` handles replies, readiness and log lines itself. */
export type WorkerEvent = Exclude<WorkerMessage['type'], 'reply' | 'ready' | 'log'>;

type EventOf<T extends WorkerEvent> = Extract<WorkerMessage, { type: T }>;

const listeners: { [T in WorkerEvent]?: ((message: EventOf<T>) => void)[] } = {};

/**
 * Call `handler` with every `type` message from the worker. Messages sent once at startup are
 * seen only by modules imported before `initWorker` runs.
 */
export function onWorker<T extends WorkerEvent>(type: T, handler: (message: EventOf<T>) => void): void {
  const list: ((message: EventOf<T>) => void)[] = listeners[type] ??= [];
  list.push(handler);
}

let msgId = 0;
const pending = new Map<number, {
  resolve: (value: unknown) => void;
  reject: (err: Error) => void;
}>();

export function whenReady(): Promise<void> {
  return readyPromise;
}

// Settles once the worker has loaded the core, rejecting with the reason when it could not.
export function whenStarted(): Promise<void> {
  return started;
}

export function hasSession(): boolean {
  return loaded;
}

export function call<K extends keyof Commands>(
  cmd: K,
  ...args: Parameters<Commands[K]>
): Promise<ReturnType<Commands[K]>> {
  return new Promise<ReturnType<Commands[K]>>((resolve, reject) => {
    if (!worker) {
      reject(new Error(startFailure ?? 'the emulator worker has not been started'));
      return;
    }
    const id = ++msgId;
    pending.set(id, { resolve: resolve as (value: unknown) => void, reject });
    const request: CallRequest = { id, cmd, args };
    worker.postMessage(request);
  });
}

export function initWorker(): void {
  worker = spawnWorker(workerUrl, 'Emulator', (why) => {
    if (loaded) log(why, 'error');
    else failStart(why);
  });
  worker.onmessage = (e: MessageEvent<WorkerMessage>) => {
    const d = e.data;
    switch (d.type) {
      case 'reply': {
        const p = pending.get(d.id);
        if (!p) break;
        pending.delete(d.id);
        if (d.ok) p.resolve(d.result);
        else p.reject(new Error(d.error || 'unknown error'));
        break;
      }
      case 'log':
        log(d.text, d.level);
        break;
      case 'ready':
        gpuDecided = true;
        if (!d.gpuWorker) dropGpuWorker();
        // A core that failed to load still reports ready, with the error.
        if (d.error) {
          failStart(`The WebAssembly core did not load (${d.error})`);
          break;
        }
        loaded = true;
        startResolve();
        break;
      default:
        for (const handler of (listeners[d.type] ?? []) as ((message: WorkerMessage) => void)[]) handler(d);
    }
  };
  startGpuWorker(worker);
}

// Start the GPU worker beside the emulator worker, joined to it by a channel. A child of the
// page, not of the emulator worker: Firefox never shows the frames of a WebGPU canvas a nested
// worker configures after its parent has started a title.
function startGpuWorker(emulator: Worker): void {
  const channel = new MessageChannel();
  gpuWorker = spawnWorker(executorUrl, 'GPU', (why) => {
    if (gpuDecided) {
      log(`[gpu] ${why}`, 'error');
      return;
    }
    emulator.postMessage({ type: 'gpu', error: why } satisfies PageMessage);
  });
  // It talks to the emulator worker over the channel; only its log lines come here.
  gpuWorker.onmessage = (e: MessageEvent<WorkerMessage>) => {
    if (e.data.type === 'log') log(e.data.text, e.data.level);
  };
  gpuWorker.postMessage({ port: channel.port2 } satisfies GpuPageMessage, [channel.port2]);
  emulator.postMessage({ type: 'gpu', port: channel.port1 } satisfies PageMessage, [channel.port1]);
}

function dropGpuWorker(): void {
  gpuWorker?.terminate();
  gpuWorker = null;
}

// A worker that never started answers nothing, so its calls fail now rather than hang.
function failStart(why: string): void {
  startFailure = why;
  worker?.terminate();
  worker = null;
  dropGpuWorker();
  for (const p of pending.values()) p.reject(new Error(why));
  pending.clear();
  startReject(new Error(why));
}

// Give the canvas to the worker that runs the GPU, once the emulator worker has said which; it
// paints every frame from then on.
export function attachScreen(canvas: OffscreenCanvas): void {
  if (gpuWorker) gpuWorker.postMessage({ canvas } satisfies GpuPageMessage, [canvas]);
  else worker?.postMessage({ type: 'screen', canvas } satisfies PageMessage, [canvas]);
}
