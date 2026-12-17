import { expect, test } from '@playwright/test';
import { boot, domClick } from './support';

test('GPU (WebGL2) prism centroid matches the CPU reference', async ({ page }) => {
  await boot(page);

  // Preflight: the WebGL2 engine requires a float color-buffer extension
  const hasFloatColorBuffer = await page.evaluate(() => {
    const c = document.createElement('canvas');
    const gl = c.getContext('webgl2');
    if (!gl) return false;
    const ok = !!(gl.getExtension('EXT_color_buffer_float') || gl.getExtension('EXT_color_buffer_half_float'));
    gl.getExtension('WEBGL_lose_context')?.loseContext();
    return ok;
  });
  test.skip(!hasFloatColorBuffer, 'WebGL2 float color-buffer extension unavailable in this environment');

  // Force the WebGL2 backend through the Scene tab (there is no URL parameter for it)
  await domClick(page.getByRole('button', { name: 'Scene', exact: true }));
  await page.locator('select:has(option[value="webgl2"])').selectOption('webgl2');

  // Guard against silently testing the CPU backend
  const webglBadge = page.getByRole('button', { name: 'WebGL2 Fallback', exact: true });
  await expect(webglBadge).toBeVisible({ timeout: 30_000 });

  // Run the parity check from the Verify tab
  await domClick(page.getByRole('button', { name: 'Verify', exact: true }));
  await domClick(page.getByRole('button', { name: 'Run GPU Check' }));

  // The tested row only renders when runParityCheck actually ran on a GPU backend
  const label = page.getByText(/GPU \(WebGL2.*\) vs CPU prism spot/);
  await expect(label).toBeVisible({ timeout: 45_000 });
  const row = label.locator('..').locator('..');
  const rowText = await row.innerText();
  test.info().annotations.push({ type: 'parity', description: rowText.replace(/\s+/g, ' ') });

  await expect(row.getByText('PASS', { exact: true })).toBeVisible();
  const delta = rowText.match(/([+-]?\d+\.\d+) mm/);
  expect(delta, `no delta in parity row: ${rowText}`).not.toBeNull();
  expect(Math.abs(parseFloat(delta![1])), `parity delta out of tolerance: ${rowText}`).toBeLessThanOrEqual(1.5);
});
