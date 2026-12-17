import fs from 'node:fs';
import { expect, test } from '@playwright/test';
import { boot, domClick } from './support';

// The synchronous PNG readback can take a while on software-rendered WebGL2
test.setTimeout(240_000);

test('viewport screenshot downloads a valid PNG of the canvas', async ({ page }) => {
  await boot(page);
  const logs: string[] = [];
  page.on('console', (m) => logs.push(m.text()));
  const button = page.locator('button[title="Save viewport screenshot (PNG)"]');
  await expect(button).toBeVisible();

  // One click, one patient listener: the download can arrive long after the click
  // (the capture is a synchronous canvas readback on a busy main thread).
  const pending = page.waitForEvent('download', { timeout: 60_000 }).catch(() => null);
  await domClick(button);
  const download = await pending;

  if (!download) {
    const deviceLost = await page.getByText('GPU Device Lost').count();
    const initFailed = await page.getByText('Renderer Initialization Failed').count();
    const uiError = await page.getByText(/Screenshot is not supported/).count();
    test.skip(deviceLost + initFailed > 0, 'GPU context lost in this environment');
    expect(
      download,
      `no download (uiError=${uiError}, logs=${logs.filter((l) => l.includes('[capture]')).join('; ')})`,
    ).not.toBeNull();
  }
  expect(download!.suggestedFilename()).toMatch(/\.png$/);

  const file = await download!.path();
  const buf = fs.readFileSync(file!);
  // PNG signature
  expect(buf.subarray(0, 8)).toEqual(Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]));
  // IHDR dimensions must match the rendered canvas, not a 0x0 stub
  expect(buf.readUInt32BE(16)).toBeGreaterThan(100);
  expect(buf.readUInt32BE(20)).toBeGreaterThan(100);
  // A real render compresses to more than a blank frame (actual capture ~830 kB)
  expect(buf.length).toBeGreaterThan(10_000);
});
