// The Settings tab: options the emulator keeps across sessions.

import type { ConsoleSettings, PostFilterMode } from '../shared/protocol';
import { $ } from './dom';
import { log } from './log';
import { call, whenReady } from './rpc';

const POST_FILTER_KEY = 'post-filter';
const POST_FILTERS: readonly PostFilterMode[] = ['off', 'fxaa'];

function postFilter(value: string | null): PostFilterMode {
  return POST_FILTERS.find((mode) => mode === value) ?? 'off';
}

const antiAliasing = $<HTMLSelectElement>('setting-anti-aliasing');
antiAliasing.value = postFilter(localStorage.getItem(POST_FILTER_KEY));

antiAliasing.addEventListener('change', () => {
  const mode = postFilter(antiAliasing.value);
  localStorage.setItem(POST_FILTER_KEY, mode);
  void whenReady().then(() => call('setPostFilter', mode));
});

// The core hands the filter to every device it installs, so the worker needs it only once.
void whenReady().then(() => call('setPostFilter', postFilter(antiAliasing.value)));

const consoleName = $<HTMLInputElement>('setting-console-name');
const language = $<HTMLSelectElement>('setting-language');
const region = $<HTMLSelectElement>('setting-region');

function showConsoleSettings(settings: ConsoleSettings): void {
  consoleName.value = settings.nickname;
  language.value = settings.language;
  region.value = String(settings.region);
}

// After storage is restored: the core keeps the first settings it reads.
export async function loadConsoleSettings(): Promise<void> {
  showConsoleSettings(await call('consoleSettings'));
  for (const field of [consoleName, language, region]) field.disabled = false;
}

async function storeConsoleSettings(): Promise<void> {
  const nickname = consoleName.value.trim();
  if (nickname) {
    try {
      await call('setConsoleSettings', { nickname, language: language.value, region: Number(region.value) });
    } catch (err) {
      log('Console settings: not stored (' + (err as Error).message + ')', 'error');
    }
  }
  // Shows the name as the core cut it, or puts back the one an empty field would have cleared.
  showConsoleSettings(await call('consoleSettings'));
}

for (const field of [consoleName, language, region]) {
  field.addEventListener('change', () => void storeConsoleSettings());
}
