import { expect, test, type ConsoleMessage, type Locator, type Page } from '@playwright/test';
import { PRESETS } from '../src/physics/presets';

const consoleErrors = new WeakMap<Page, string[]>();
const pageErrors = new WeakMap<Page, string[]>();

test.beforeEach(async ({ page }) => {
  const errors: string[] = [];
  const crashes: string[] = [];
  consoleErrors.set(page, errors);
  pageErrors.set(page, crashes);
  page.on('console', (msg: ConsoleMessage) => {
    if (msg.type() === 'error') errors.push(msg.text());
  });
  page.on('pageerror', (err) => crashes.push(String(err)));
});

async function boot(page: Page) {
  await page.goto('/');
  // The backend badge exists from the first render of TopBar
  await expect(page.getByRole('button', { name: /WebGPU|WebGL2 Fallback|CPU Ref/ })).toBeVisible();
  // Guard against a silent engine-init failure (Viewport shows this overlay instead of logging)
  await expect(page.getByText('Renderer Initialization Failed')).toHaveCount(0);
  await expect(page.getByText('GPU Device Lost')).toHaveCount(0);
}

/**
 * Software-rendered WebGL2 in headless Chromium keeps the main thread busy enough that
 * Playwright's real-input acknowledgment can starve for tens of seconds. Dispatching the
 * click event still runs the exact same React handler, without the input round-trip.
 */
async function domClick(locator: Locator) {
  await locator.dispatchEvent('click');
}

async function expectDownload(page: Page, button: Locator, namePattern: RegExp) {
  await expect(async () => {
    const pending = page.waitForEvent('download', { timeout: 3000 }).catch(() => null);
    await button.dispatchEvent('click');
    const download = await pending;
    expect(download, `no download event for ${namePattern}`).not.toBeNull();
    expect(download!.suggestedFilename()).toMatch(namePattern);
  }).toPass({ timeout: 45_000, intervals: [2000] });
}

test('boots without console or page errors', async ({ page }) => {
  await boot(page);
  await expect(page).toHaveTitle(/Spectral Bench/);
  expect(consoleErrors.get(page)).toEqual([]);
  expect(pageErrors.get(page)).toEqual([]);
});

test('switches through every preset', async ({ page }) => {
  await boot(page);
  const select = page.getByLabel('Optical bench preset');
  for (const preset of PRESETS) {
    // Under software rendering the controlled select can briefly snap back to the
    // old value before React processes the change, so retry until it sticks.
    await expect(async () => {
      await select.selectOption(preset.id);
      await expect(select).toHaveValue(preset.id, { timeout: 2000 });
    }).toPass({ timeout: 45_000 });
  }
});

test('toggles split view and pause/resume', async ({ page }) => {
  await boot(page);

  // Split view: the draggable divider only exists while the compare mode is on
  const divider = page.locator('[title="Drag to compare continuous spectral vs 3-channel RGB"]');
  const splitBtn = page.locator('button[title^="Compare continuous"]');
  await domClick(splitBtn);
  await expect(divider).toHaveCount(1);
  await domClick(splitBtn);
  await expect(divider).toHaveCount(0);

  // Pause: button title flips to Resume
  await domClick(page.locator('button[title^="Pause accumulation"]'));
  await expect(page.locator('button[title^="Resume accumulation"]')).toBeVisible();
});

test('undo/redo restores a numeric part edit', async ({ page }) => {
  await boot(page);
  const num = page.locator('input[type="number"]').first();
  await expect(num).toBeVisible();
  const before = await num.inputValue();
  const changed = String(Number(before) + 10);
  await num.fill(changed);
  await expect(num).toHaveValue(changed);

  await domClick(page.locator('button[title^="Undo"]'));
  await expect(num).toHaveValue(before);

  await domClick(page.locator('button[title^="Redo"]'));
  await expect(num).toHaveValue(changed);
});

test('share writes the scene hash and reloading it restores the preset', async ({ page }) => {
  await boot(page);
  const select = page.getByLabel('Optical bench preset');
  await select.selectOption('prism-rainbow');
  await domClick(page.locator('button[title="Copy shareable URL with full scene state"]'));
  await expect.poll(() => page.url()).toContain('#s=');
  const shared = page.url();

  await page.goto(shared);
  await boot(page);
  await expect(page.getByLabel('Optical bench preset')).toHaveValue('prism-rainbow');
});

test('screen inspector exports PNG and CSV', async ({ page }) => {
  await boot(page);
  await page.getByRole('button', { name: 'Screen' }).click();

  await expectDownload(page, page.getByRole('button', { name: 'Export PNG' }), /\.png$/);
  await expectDownload(page, page.getByRole('button', { name: 'Export CSV' }), /\.csv$/);
});
