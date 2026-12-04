import { describe, expect, test } from 'bun:test';
import { automaticZone, zoneChoices } from '../../web/main/timezone';

// Seconds east of UTC in `zone` at `when`, as the browser works it out.
function offsetAt(zone: string, when: Date): number {
  const name = new Intl.DateTimeFormat('en-US', { timeZone: zone, timeZoneName: 'longOffset' })
    .formatToParts(when).find((part) => part.type === 'timeZoneName')?.value ?? '';
  const match = /^GMT(?:([+-])(\d{2}):(\d{2}))?$/.exec(name);
  if (!match) throw new Error(`no offset in ${name}`);
  if (!match[1]) return 0;
  return (match[1] === '-' ? -1 : 1) * (Number(match[2]) * 3600 + Number(match[3]) * 60);
}

// The offset a label such as `UTC+1 (Paris, Madrid)` names.
function labelledOffset(label: string): number {
  const match = /^UTC(?:([+-])(\d+)(?::(\d{2}))?)?(?: \(|$)/.exec(label);
  if (!match) throw new Error(`no offset in ${label}`);
  if (!match[1]) return 0;
  return (match[1] === '-' ? -1 : 1) * (Number(match[2]) * 3600 + Number(match[3] ?? 0) * 60);
}

describe('zoneChoices', () => {
  test('lists one zone per offset, each in standard time at the offset its label names', () => {
    const choices = zoneChoices('Europe/Paris');
    const offsets = choices.map(({ label }) => labelledOffset(label));
    expect(new Set(offsets).size).toBe(choices.length);
    expect(offsets).toEqual([...offsets].sort((a, b) => a - b));
    for (const { zone, label } of choices) {
      // Daylight saving only adds, so standard time is the lower of January's and July's.
      const standard = Math.min(offsetAt(zone, new Date(Date.UTC(2026, 0, 15))), offsetAt(zone, new Date(Date.UTC(2026, 6, 15))));
      expect({ zone, offset: standard }).toEqual({ zone, offset: labelledOffset(label) });
    }
  });

  test('lists the zones off the hour too', () => {
    const offsets = zoneChoices('Europe/Paris').map(({ label }) => labelledOffset(label));
    expect(offsets).toContain(5 * 3600 + 30 * 60);
    expect(offsets).toContain(5 * 3600 + 45 * 60);
    expect(offsets).toContain(-(3 * 3600 + 30 * 60));
  });

  test('puts a stored zone in its offset\'s place, labelled with its city, one entry per offset still', () => {
    const listed = zoneChoices('Europe/Paris');
    for (const [stored, label] of [['Europe/Berlin', 'UTC+1 (Berlin)'], ['Asia/Colombo', 'UTC+5:30 (Colombo)']]) {
      const choices = zoneChoices(stored);
      const at = choices.findIndex(({ zone }) => zone === stored);
      expect(choices[at]).toEqual({ zone: stored, label });
      expect(labelledOffset(listed[at].label)).toBe(labelledOffset(label));
      expect(choices.filter((_, i) => i !== at)).toEqual(listed.filter((_, i) => i !== at));
    }
  });

  test('labels a zone with no city by its offset alone', () => {
    expect(zoneChoices('UTC').find(({ zone }) => zone === 'UTC')?.label).toBe('UTC');
    expect(zoneChoices('Etc/GMT-3').find(({ zone }) => zone === 'Etc/GMT-3')?.label).toBe('UTC+3');
  });

  test('puts a zone the browser does not know last, under its name', () => {
    expect(zoneChoices('Mars/Olympus_Mons').at(-1)).toEqual({ zone: 'Mars/Olympus_Mons', label: 'Mars/Olympus Mons' });
  });
});

describe('automaticZone', () => {
  const browser = 'Europe/Paris';

  test('stores the browser zone over a fresh console\'s UTC', () => {
    expect(automaticZone({ automatic: true, stored: 'UTC', browser, applied: null }))
      .toEqual({ automatic: true, store: browser });
  });

  test('stores nothing when the console is already in the browser zone', () => {
    expect(automaticZone({ automatic: true, stored: browser, browser, applied: browser }))
      .toEqual({ automatic: true, store: null });
  });

  test('follows the browser when it moves to another zone', () => {
    expect(automaticZone({ automatic: true, stored: browser, browser: 'Asia/Tokyo', applied: browser }))
      .toEqual({ automatic: true, store: 'Asia/Tokyo' });
  });

  test('turns off when System Settings stored another zone since', () => {
    expect(automaticZone({ automatic: true, stored: 'Asia/Tokyo', browser, applied: browser }))
      .toEqual({ automatic: false, store: null });
  });

  test('leaves a chosen zone alone', () => {
    expect(automaticZone({ automatic: false, stored: 'Asia/Tokyo', browser, applied: null }))
      .toEqual({ automatic: false, store: null });
  });
});
