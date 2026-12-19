import fs from 'node:fs';
import { expect, test } from '@playwright/test';
import { boot, domClick } from './support';

test('viewport screenshot downloads a valid PNG of the canvas', async ({ page }) => {
  await boot(page);
  const button = page.locator('button[title="Save viewport screenshot (PNG)"]');
  // Wait until the engine is attached: a click before that is a silent no-op
  await expect(button).toBeEnabled({ timeout: 60_000 });

  await expect(async () => {
    const pending = page.waitForEvent('download', { timeout: 3000 }).catch(() => null);
    await domClick(button);
    const download = await pending;
    expect(download, 'no download event').not.toBeNull();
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
  }).toPass({ timeout: 30_000 });
});
