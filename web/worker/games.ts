// The game folder's games, installed in the core so the Home Menu lists and starts them.

import type { InstallFailure, InstalledGame, TitleDetails } from '../shared/protocol';
import {
  switch_game_details, switch_game_icon, switch_install_game, switch_set_installed, switch_started_game,
  switch_uninstall_game,
} from '@core/switch_wasm.js';
import { postToPage } from './post';

// What each installed game was installed from, by title id; a folder scan sends the whole
// list again as each file is read, and only what changed is installed again.
const installed = new Map<string, InstalledGame>();

function sameFiles(a: InstalledGame, b: InstalledGame): boolean {
  return a.file === b.file && a.update === b.update
    && a.dlc.length === b.dlc.length && a.dlc.every((file, i) => file === b.dlc[i]);
}

export function setInstalled(games: InstalledGame[]): InstallFailure[] {
  const wanted = new Set(games.map((game) => game.titleId));
  for (const titleId of installed.keys()) {
    if (!wanted.has(titleId)) {
      switch_uninstall_game(titleId);
      installed.delete(titleId);
    }
  }
  const failures: InstallFailure[] = [];
  for (const game of games) {
    const before = installed.get(game.titleId);
    if (before && sameFiles(before, game)) continue;
    try {
      switch_install_game(game.file, game.update ?? undefined, game.dlc);
      installed.set(game.titleId, game);
    } catch (err) {
      switch_uninstall_game(game.titleId);
      installed.delete(game.titleId);
      failures.push({ titleId: game.titleId, reason: String(err) });
    }
  }
  switch_set_installed(games.map((game) => game.titleId).filter((titleId) => installed.has(titleId)));
  return failures;
}

// The started game the page was last told about, in hex; empty for none.
let reported = '';

/** Tell the page when the game the Home Menu started changes. */
export function reportStartedGame(): void {
  const titleId = switch_started_game();
  if (titleId === reported) return;
  reported = titleId;
  postToPage({
    type: 'started_game',
    game: titleId
      ? { details: JSON.parse(switch_game_details(titleId)) as TitleDetails, icon: switch_game_icon(titleId) }
      : null,
  });
}
