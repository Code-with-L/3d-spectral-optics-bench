import { expect, type Locator, type Page } from '@playwright/test';

export async function boot(page: Page) {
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
export async function domClick(locator: Locator) {
  await locator.dispatchEvent('click');
}
