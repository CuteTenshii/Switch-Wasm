// The Settings tab: options the emulator keeps across sessions.

import type { PostFilterMode } from '../shared/protocol';
import { $ } from './dom';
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
