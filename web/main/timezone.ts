// The time zones the Settings tab offers, and what its Automatic choice does to the console's.

/** The zone the browser runs in, or UTC where it names none. */
export function browserTimeZone(): string {
  return Intl.DateTimeFormat().resolvedOptions().timeZone || 'UTC';
}

// One zone per offset of standard time, in minutes east of UTC, with the cities its label names.
const ZONES: readonly (readonly [minutes: number, zone: string, cities: string])[] = [
  [-12 * 60, 'Etc/GMT+12', 'Baker Island'],
  [-11 * 60, 'Pacific/Pago_Pago', 'Pago Pago, Niue'],
  [-10 * 60, 'Pacific/Honolulu', 'Honolulu, Tahiti'],
  [-9 * 60 - 30, 'Pacific/Marquesas', 'Marquesas Islands'],
  [-9 * 60, 'America/Anchorage', 'Anchorage'],
  [-8 * 60, 'America/Los_Angeles', 'Los Angeles, Vancouver'],
  [-7 * 60, 'America/Denver', 'Denver, Phoenix'],
  [-6 * 60, 'America/Chicago', 'Chicago, Mexico City'],
  [-5 * 60, 'America/New_York', 'New York, Toronto'],
  [-4 * 60, 'America/Halifax', 'Halifax, Caracas'],
  [-3 * 60 - 30, 'America/St_Johns', 'St. John\'s'],
  [-3 * 60, 'America/Sao_Paulo', 'São Paulo, Buenos Aires'],
  [-2 * 60, 'America/Noronha', 'Fernando de Noronha'],
  [-1 * 60, 'Atlantic/Azores', 'Azores, Cape Verde'],
  [0, 'Europe/London', 'London, Lisbon'],
  [1 * 60, 'Europe/Paris', 'Paris, Madrid'],
  [2 * 60, 'Europe/Athens', 'Athens, Cairo'],
  [3 * 60, 'Europe/Moscow', 'Moscow, Istanbul'],
  [3 * 60 + 30, 'Asia/Tehran', 'Tehran'],
  [4 * 60, 'Asia/Dubai', 'Dubai, Baku'],
  [4 * 60 + 30, 'Asia/Kabul', 'Kabul'],
  [5 * 60, 'Asia/Karachi', 'Karachi, Tashkent'],
  [5 * 60 + 30, 'Asia/Kolkata', 'Kolkata, Colombo'],
  [5 * 60 + 45, 'Asia/Kathmandu', 'Kathmandu'],
  [6 * 60, 'Asia/Dhaka', 'Dhaka, Bishkek'],
  [6 * 60 + 30, 'Asia/Yangon', 'Yangon'],
  [7 * 60, 'Asia/Bangkok', 'Bangkok, Jakarta'],
  [8 * 60, 'Asia/Shanghai', 'Beijing, Singapore'],
  [8 * 60 + 45, 'Australia/Eucla', 'Eucla'],
  [9 * 60, 'Asia/Tokyo', 'Tokyo, Seoul'],
  [9 * 60 + 30, 'Australia/Adelaide', 'Adelaide, Darwin'],
  [10 * 60, 'Australia/Sydney', 'Sydney, Brisbane'],
  [10 * 60 + 30, 'Australia/Lord_Howe', 'Lord Howe Island'],
  [11 * 60, 'Pacific/Noumea', 'Nouméa, Solomon Islands'],
  [12 * 60, 'Pacific/Auckland', 'Auckland, Fiji'],
  [12 * 60 + 45, 'Pacific/Chatham', 'Chatham Islands'],
  [13 * 60, 'Pacific/Tongatapu', 'Nukuʻalofa, Apia'],
  [14 * 60, 'Pacific/Kiritimati', 'Kiritimati'],
];

export interface ZoneChoice {
  zone: string;
  label: string;
}

// `UTC`, `UTC+9`, `UTC-3`, `UTC+5:30`.
function offsetLabel(seconds: number): string {
  if (seconds === 0) return 'UTC';
  const minutes = Math.round(Math.abs(seconds) / 60);
  const sign = seconds > 0 ? '+' : '-';
  const hours = Math.floor(minutes / 60);
  return minutes % 60 ? `UTC${sign}${hours}:${String(minutes % 60).padStart(2, '0')}` : `UTC${sign}${hours}`;
}

// Seconds east of UTC in `zone` at `when`, or null for a zone the browser does not know.
function offsetAt(zone: string, when: Date): number | null {
  let name: string | undefined;
  try {
    name = new Intl.DateTimeFormat('en-US', { timeZone: zone, timeZoneName: 'longOffset' })
      .formatToParts(when).find((part) => part.type === 'timeZoneName')?.value;
  } catch {
    return null;
  }
  const match = /^GMT(?:([+-])(\d{2}):(\d{2}))?$/.exec(name ?? '');
  if (!match) return null;
  if (!match[1]) return 0;
  return (match[1] === '-' ? -1 : 1) * (Number(match[2]) * 3600 + Number(match[3]) * 60);
}

// Daylight saving only adds, so standard time is the lower of January's and July's offset.
function standardOffset(zone: string): number | null {
  const year = new Date().getUTCFullYear();
  const winter = offsetAt(zone, new Date(Date.UTC(year, 0, 15)));
  const summer = offsetAt(zone, new Date(Date.UTC(year, 6, 15)));
  return winter === null || summer === null ? null : Math.min(winter, summer);
}

// The console's own zone, labelled like the listed ones: `UTC+1 (Berlin)`, or only the offset
// for a zone that names no city, such as `UTC` or `Etc/GMT-3`.
function ownChoice(zone: string): { choice: ZoneChoice; offset: number | null } {
  const offset = standardOffset(zone);
  if (offset === null) return { choice: { zone, label: zone.replaceAll('_', ' ') }, offset };
  const city = zone.includes('/') && !zone.startsWith('Etc/') ? zone.slice(zone.lastIndexOf('/') + 1) : '';
  const label = city ? `${offsetLabel(offset)} (${city.replaceAll('_', ' ')})` : offsetLabel(offset);
  return { choice: { zone, label }, offset };
}

/**
 * The zones to choose from, one per offset. When `current` is none of them, as a zone System
 * Settings or Automatic stored can be, it is kept as stored, since the console's choice wins: it
 * takes its offset's place, or a place of its own in offset order.
 */
export function zoneChoices(current: string): ZoneChoice[] {
  const choices = ZONES.map(([minutes, zone, cities]) => ({ zone, label: `${offsetLabel(minutes * 60)} (${cities})` }));
  if (!current || choices.some((choice) => choice.zone === current)) return choices;
  const { choice, offset } = ownChoice(current);
  const same = ZONES.findIndex(([minutes]) => minutes * 60 === offset);
  if (same !== -1) {
    choices[same] = choice;
    return choices;
  }
  // A zone the browser does not know goes last.
  const next = offset === null ? -1 : ZONES.findIndex(([minutes]) => minutes * 60 > offset);
  choices.splice(next === -1 ? choices.length : next, 0, choice);
  return choices;
}

export interface AutomaticZone {
  automatic: boolean;
  // The zone stored in the console's settings.
  stored: string;
  browser: string;
  // What Automatic last left stored, or null before it has run this session.
  applied: string | null;
}

/**
 * Whether Automatic stays on and the zone it stores, if the stored one must change. A stored
 * zone that moved off the one Automatic left was picked in System Settings, which wins.
 */
export function automaticZone(state: AutomaticZone): { automatic: boolean; store: string | null } {
  if (!state.automatic) return { automatic: false, store: null };
  if (state.applied !== null && state.stored !== state.applied) return { automatic: false, store: null };
  return { automatic: true, store: state.stored === state.browser ? null : state.browser };
}
