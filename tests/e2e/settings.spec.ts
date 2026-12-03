import { expect, openPage, openPanel, reloadPage, test } from './page';

test('the console name, language and region survive a reload', async ({ page }) => {
  await openPage(page);
  await openPanel(page, 'Settings');
  const name = page.locator('#setting-console-name');
  await expect(name).toHaveValue('switch-wasm');

  await page.locator('#setting-language').selectOption('fr');
  await page.locator('#setting-region').selectOption('2');
  await name.fill('  Tab console  ');
  await name.press('Enter');
  // Trimmed only once the core has stored and flushed the settings.
  await expect(name).toHaveValue('Tab console');

  await reloadPage(page);
  await openPanel(page, 'Settings');
  await expect(name).toHaveValue('Tab console');
  await expect(page.locator('#setting-language')).toHaveValue('fr');
  await expect(page.locator('#setting-region')).toHaveValue('2');
});
