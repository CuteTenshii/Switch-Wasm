import data from '../../data/compat.json';

type Status = 'Fails' | 'Boots' | 'Menus' | 'In-game' | 'Playable';

interface CompatEntry {
  title: string;
  titleId: string;
  status: Status | null;
}

const byTitleId = new Map<string, CompatEntry>();

for (const entry of data.entries) {
  const e = entry as CompatEntry;
  byTitleId.set(e.titleId.toLowerCase(), e);
}

const tooltips: Record<Status, string> = {
  'Playable': 'Runs well enough to play',
  'In-game': 'Reaches gameplay but has issues',
  'Menus': 'Shows menus but can’t play yet',
  'Boots': 'Starts but doesn’t reach menus',
  'Fails': 'Doesn’t start',
};

export function compatStatus(titleId: string): { status: Status; tooltip: string } | null {
  if (!titleId) return null;
  const status = byTitleId.get(titleId.toLowerCase())?.status;
  if (!status) return null;
  return { status, tooltip: tooltips[status] };
}
