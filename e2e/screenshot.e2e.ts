import fs from 'node:fs';
import { expect, test } from '@playwright/test';
import { boot, domClick } from './support';

// The synchronous PNG readback can take a while on software-rendered WebGL2
test.setTimeout(240_000);

test('viewport screenshot downloads a valid PNG of the canvas', async ({ page }) => {
  await boot(page);
  const button = page.locator('button[title="Save viewport screenshot (PNG)"]');
  await expect(button).toBeVisible();

  // One click, one patient listener: the download can arrive long after the click
  // (the capture is a synchronous canvas readback on a busy main thread).
  const pending = page.waitForEvent('download', { timeout: 120_000 });
  await domClick(button);
  const download = await pending;
  expect(download.suggestedFilename()).toMatch(/\.png$/);

  const file = await download.path();
  const buf = fs.readFileSync(file!);
  // PNG signature
  expect(buf.subarray(0, 8)).toEqual(Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]));
  // IHDR dimensions must match the rendered canvas, not a 0x0 stub
  expect(buf.readUInt32BE(16)).toBeGreaterThan(100);
  expect(buf.readUInt32BE(20)).toBeGreaterThan(100);
  // A real render compresses to more than a blank frame (actual capture ~830 kB)
  expect(buf.length).toBeGreaterThan(10_000);
});
