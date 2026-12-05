// The Settings tab: options the emulator keeps across sessions.

import type { ConsoleSettings, PostFilterMode } from '../shared/protocol';
import { $ } from './dom';
import { log } from './log';
import { remembered } from './remembered';
import { call, whenReady } from './rpc';
import { automaticZone, browserTimeZone, zoneChoices } from './timezone';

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

const vsyncSetting = remembered('vsync', () => true);
const vsync = $<HTMLInputElement>('setting-vsync');
vsync.checked = vsyncSetting.read();

vsync.addEventListener('change', () => {
  vsyncSetting.write(vsync.checked);
  void whenReady().then(() => call('setVsync', vsync.checked));
});

void whenReady().then(() => call('setVsync', vsync.checked));

const consoleName = $<HTMLInputElement>('setting-console-name');
const language = $<HTMLSelectElement>('setting-language');
const region = $<HTMLSelectElement>('setting-region');
const timeZone = $<HTMLSelectElement>('setting-time-zone');

// The select's value for Automatic; every other value is a zone name.
const AUTOMATIC = '';
const automaticSetting = remembered('time-zone-automatic', () => true);
// What Automatic last stored this session, to tell a zone System Settings picked since.
let appliedZone: string | null = null;

function zoneOption(value: string, label: string): HTMLOptionElement {
  const option = document.createElement('option');
  option.value = value;
  option.textContent = label;
  return option;
}

function showConsoleSettings(settings: ConsoleSettings): void {
  consoleName.value = settings.nickname;
  language.value = settings.language;
  region.value = String(settings.region);
  timeZone.replaceChildren(
    zoneOption(AUTOMATIC, `Automatic (${browserTimeZone().replaceAll('_', ' ')})`),
    ...zoneChoices(settings.timeZone).map(({ zone, label }) => zoneOption(zone, label)),
  );
  timeZone.value = automaticSetting.read() ? AUTOMATIC : settings.timeZone;
}

async function changeConsoleSettings(changes: Partial<ConsoleSettings>): Promise<void> {
  try {
    await call('setConsoleSettings', changes);
  } catch (err) {
    log('Console settings: not stored (' + (err as Error).message + ')', 'error');
  }
}

// After storage is restored: the core keeps the first settings it reads.
export async function loadConsoleSettings(): Promise<void> {
  const stored = (await call('consoleSettings')).timeZone;
  const browser = browserTimeZone();
  const step = automaticZone({ automatic: automaticSetting.read(), stored, browser, applied: appliedZone });
  automaticSetting.write(step.automatic);
  if (step.store !== null) await changeConsoleSettings({ timeZone: step.store });
  appliedZone = step.automatic ? (step.store ?? stored) : null;
  showConsoleSettings(await call('consoleSettings'));
  for (const field of [consoleName, language, region, timeZone]) field.disabled = false;
}

async function storeConsoleSettings(changes: Partial<ConsoleSettings>): Promise<void> {
  await changeConsoleSettings(changes);
  // Shows the settings as the core stored them, the name as it cut it.
  showConsoleSettings(await call('consoleSettings'));
}

consoleName.addEventListener('change', () => {
  const nickname = consoleName.value.trim();
  // An empty name is not stored; showing the settings again puts the old one back.
  void storeConsoleSettings(nickname ? { nickname } : {});
});
language.addEventListener('change', () => void storeConsoleSettings({ language: language.value }));
region.addEventListener('change', () => void storeConsoleSettings({ region: Number(region.value) }));
timeZone.addEventListener('change', () => {
  const automatic = timeZone.value === AUTOMATIC;
  const zone = automatic ? browserTimeZone() : timeZone.value;
  automaticSetting.write(automatic);
  appliedZone = automatic ? zone : null;
  void storeConsoleSettings({ timeZone: zone });
});
