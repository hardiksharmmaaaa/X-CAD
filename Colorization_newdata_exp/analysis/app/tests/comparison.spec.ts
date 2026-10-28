import { test, expect } from '@playwright/test';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

test('frozen comparison loads real images and switches inputs, seeds and display', async ({page}) => {
  const errors: string[] = [];
  page.on('pageerror', error => errors.push(error.message));
  await page.goto(pathToFileURL(path.resolve('../../../DL_Proj/results.html')).href);
  await expect(page.locator('#stats')).toContainText('1428 actual predictions');
  await expect(page.locator('#grid .card')).toHaveCount(7);
  const verifyImages = async () => {
    await expect.poll(() => page.locator('#grid img').evaluateAll(imgs => imgs.every(i => (i as HTMLImageElement).complete && (i as HTMLImageElement).naturalWidth === 256))).toBe(true);
  };
  await verifyImages();
  await page.locator('#liveImages').scrollIntoViewIfNeeded();
  await expect.poll(() => page.locator('#liveImages img').evaluateAll(imgs => imgs.length === 3 && imgs.every(i => (i as HTMLImageElement).complete && (i as HTMLImageElement).naturalWidth === 256))).toBe(true);
  await page.locator('header').scrollIntoViewIfNeeded();
  await page.screenshot({path:'../../../DL_Proj/work_comparison_v1/desktop.png',fullPage:true});
  await page.locator('#seed').selectOption('123');
  await expect(page.locator('#grid')).toContainText('transfer 123');
  await page.locator('#display').selectOption('white');
  await verifyImages();
  await page.locator('#split').selectOption('test');
  await page.locator('#object').selectOption('all');
  await page.locator('#next').click();
  await verifyImages();
  await page.locator('#grid a').first().click();
  await expect(page.locator('#zoom')).toBeVisible();
  await page.locator('#closeZoom').click();
  await page.setViewportSize({width:390,height:844});
  await page.screenshot({path:'../../../DL_Proj/work_comparison_v1/mobile.png',fullPage:true});
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
  expect(errors).toEqual([]);
});
