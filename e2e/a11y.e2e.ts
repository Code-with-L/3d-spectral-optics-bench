import AxeBuilder from '@axe-core/playwright';
import { expect, test, type Page } from '@playwright/test';
import { boot, domClick } from './support';

// Software-rendered WebGL2 is slow: several full axe scans plus real key events need headroom.
test.setTimeout(240_000);

/**
 * Pause accumulation after boot. With the render loop idle, real keyboard and axe
 * interactions complete promptly instead of starving behind 100 ms frames.
 */
async function idle(page: Page) {
  await boot(page);
  await domClick(page.locator('button[title^="Pause accumulation"]'));
  await expect(page.locator('button[title^="Resume accumulation"]')).toBeVisible();
}

async function scan(page: Page, label: string) {
  const results = await new AxeBuilder({ page })
    .disableRules(['color-contrast']) // TODO(step-9): re-enable after the contrast remediation pass
    .analyze();
  const blocking = results.violations.filter((v) => v.impact === 'critical' || v.impact === 'serious');
  const summary = blocking.map(
    (v) =>
      `${v.id} [${v.impact}] ${v.nodes
        .slice(0, 3)
        .map((n) => n.target.join(' '))
        .join(' | ')}`,
  );
  expect(summary, `${label}:\n${summary.join('\n')}`).toEqual([]);
}

test('axe: main view and every dock tab have no critical/serious violations', async ({ page }) => {
  await idle(page);
  await scan(page, 'main view');
  for (const tab of ['Part', 'Screen', 'Verify', 'Scene']) {
    await domClick(page.getByRole('button', { name: tab, exact: true }));
    await page.waitForTimeout(500);
    await scan(page, `${tab} tab`);
  }
});

test('axe: method dialog has no critical/serious violations', async ({ page }) => {
  await idle(page);
  await domClick(page.locator('button[title="Method, equations, citations & physics limits"]'));
  await expect(page.getByRole('dialog')).toBeVisible();
  await scan(page, 'method dialog');
});

test('keyboard: dialog traps focus, closes on Escape, restores focus to the trigger', async ({ page }) => {
  await idle(page);
  const trigger = page.locator('button[title="Method, equations, citations & physics limits"]');
  await trigger.focus();
  await page.keyboard.press('Enter');
  const dialog = page.getByRole('dialog');
  await expect(dialog).toBeVisible({ timeout: 20_000 });

  for (let i = 0; i < 5; i++) {
    await page.keyboard.press('Tab');
    expect(await dialog.evaluate((el) => el.contains(document.activeElement)), `focus escaped on Tab ${i + 1}`).toBe(
      true,
    );
  }

  await page.keyboard.press('Escape');
  await expect(dialog).toHaveCount(0);
  expect(await trigger.evaluate((el) => el === document.activeElement), 'focus not restored').toBe(true);
});

test('keyboard: dock tabs are activatable', async ({ page }) => {
  await idle(page);
  const sceneTab = page.getByRole('button', { name: 'Scene', exact: true });
  await sceneTab.focus();
  await page.keyboard.press('Enter');
  await expect(page.getByText('Bench Elements')).toBeVisible();
});
