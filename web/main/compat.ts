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

export function compatStatus(titleId: string): Status | null {
  if (!titleId) return null;
  return byTitleId.get(titleId.toLowerCase())?.status ?? null;
}
