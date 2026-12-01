import type { Page } from '@playwright/test';
import { aarch64Elf, ASM, bootElf, type EmuState, expect, expectState, openPage, reloadPage, test } from './page';

test.beforeEach(async ({ page }) => {
  await openPage(page);
});

test('the run controls show only while a program is loaded', async ({ page }) => {
  const controls = page.locator('#btn-run, #btn-step, #btn-stop');
  for (const control of await controls.all()) await expect(control).toBeHidden();

  await bootElf(page, aarch64Elf([ASM.spin]), 'running');
  for (const control of await controls.all()) await expect(control).toBeVisible();
  await expect(page.locator('#run-label')).toHaveText('Pause');
});

test('Stop ends a running program without a loading screen, and the next boot runs', async ({ page }) => {
  const stop = page.locator('#btn-stop');
  await bootElf(page, aarch64Elf([ASM.spin]), 'running');
  await stop.click();
  await expectState(page, 'idle');
  await expect(page.locator('#loading')).toBeHidden();
  await expect(stop).toBeHidden();

  await bootElf(page, aarch64Elf([ASM.halt]), 'halted');
});

test('a file opened while a program runs ends that program and runs in its place', async ({ page }) => {
  await bootElf(page, aarch64Elf([ASM.spin]), 'running');
  await bootElf(page, aarch64Elf([ASM.halt]), 'halted');
  await expect(page.locator('#loading')).toHaveClass(/hidden/);
});

// Booting through a click: browsers ask before unload only after a user gesture.
async function openElf(page: Page, until: EmuState): Promise<void> {
  const chooser = page.waitForEvent('filechooser');
  await page.locator('.overlay-actions label').click();
  await (await chooser).setFiles({
    name: 'test.elf', mimeType: 'application/octet-stream', buffer: aarch64Elf([ASM.spin]),
  });
  await expectState(page, until);
}

async function reloadAsks(page: Page): Promise<boolean> {
  let asked = false;
  page.on('dialog', (dialog) => {
    asked = true;
    void dialog.accept();
  });
  await reloadPage(page);
  return asked;
}

// Locally the tests run against the dev server, which never asks; CI runs them against `dist`.
const dev = !process.env.CI;

test('leaving the page asks first while a program is loaded', async ({ page }) => {
  test.skip(dev, 'the dev server never asks');
  await openElf(page, 'running');
  const dialog = page.waitForEvent('dialog');
  await page.close({ runBeforeUnload: true });
  const asked = await dialog;
  expect(asked.type()).toBe('beforeunload');
  await asked.dismiss();
  expect(page.isClosed()).toBe(false);
});

test('leaving the page after Stop does not ask', async ({ page }) => {
  test.skip(dev, 'the dev server never asks');
  await openElf(page, 'running');
  await page.locator('#btn-stop').click();
  await expectState(page, 'idle');
  expect(await reloadAsks(page)).toBe(false);
});

test('a guest crash says why and offers the log, the console and Stop', async ({ page }) => {
  const crash = page.locator('#crash');
  await expect(crash).toBeHidden();
  await bootElf(page, aarch64Elf([...ASM.unmappedRead]), 'fault');

  await expect(crash.getByRole('heading')).toHaveText('Guest crashed');
  await expect(crash.locator('#crash-message')).toHaveText('CPU: read from unmapped address 0x00001000');
  await expect(page.locator('#console .error', {
    hasText: 'Fault: CPU: read from unmapped address 0x00001000',
  })).toHaveCount(1);

  const download = page.waitForEvent('download');
  await crash.getByRole('button', { name: 'Save log' }).click();
  expect((await download).suggestedFilename()).toMatch(/\.txt$/);

  await crash.getByRole('button', { name: 'Open console' }).click();
  await expect(page.getByRole('tab', { name: 'Console' })).toHaveAttribute('aria-selected', 'true');
  // The fixture fails on logged errors, and this one was expected.
  await page.locator('#btn-clear-console').click();

  await crash.getByRole('button', { name: 'Stop' }).click();
  await expectState(page, 'idle');
  await expect(crash).toBeHidden();
});

test.describe('on iOS', () => {
  test.use({ userAgent: 'Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Mobile/15E148 Safari/604.1' });

  test('file pickers take any file, since iOS greys out unknown extensions', async ({ page }) => {
    for (const id of ['nro-file', 'nsp-file', 'prod-keys', 'title-keys', 'firmware-zip']) {
      await expect(page.locator(`#${id}`)).not.toHaveAttribute('accept');
    }
  });
});
