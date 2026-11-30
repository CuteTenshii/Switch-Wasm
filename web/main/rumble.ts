// Map guest rumble to the Gamepad API "dual-rumble" effect (Chromium only).

import { readRumble } from './mailbox';
import { running } from './shell';

// The actuator shape browsers expose; `reset` is Chromium's.
interface DualRumbleActuator {
  playEffect?(type: string, params: {
    duration: number;
    strongMagnitude: number;
    weakMagnitude: number;
  }): Promise<unknown>;
  reset?(): Promise<unknown>;
}

// A held value is replayed before its effect runs out, so it neither stops nor stutters, and
// a page that stops polling falls silent within one effect.
const EFFECT_MS = 250;
const REPLAY_MS = 200;

let lastRumble = 0;
let playedAt = 0;

export async function pullVibration(pad: Gamepad | undefined): Promise<void> {
  const actuator = pad?.vibrationActuator as DualRumbleActuator | undefined;
  if (!actuator?.playEffect) return;
  // A paused title keeps its last request, which must not buzz on.
  const packed = running() ? readRumble() : 0;
  const now = performance.now();
  if (packed === lastRumble && (packed === 0 || now - playedAt < REPLAY_MS)) return;
  lastRumble = packed;
  playedAt = now;
  const strong = (packed & 0xffff) / 1000;
  const weak = (packed >>> 16) / 1000;
  try {
    if (packed === 0) {
      await actuator.reset?.();
    } else {
      await actuator.playEffect('dual-rumble', {
        duration: EFFECT_MS,
        strongMagnitude: strong,
        weakMagnitude: weak,
      });
    }
  } catch {
    // The actuator exists but refuses the effect.
  }
}
