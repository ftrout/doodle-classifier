// Takes the two pictures of the demo that the repository ships:
//
//   docs/screenshot.jpg   the README's picture (960x640 CSS pixels, at 2x: the list beside the pad)
//   docs/social.jpg       the link preview (og:image), 1200x630 as previews expect
//
//     npx playwright install chromium   # once
//     node tools/screenshots.mjs
//
// It opens the real page in headless Chromium, draws a cat with the pointer
// and waits for the model's settled answer, so the pictures show what the
// shipped model really says. Run it again after changing the page or the model.

import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { chromium } from 'playwright';

import { serveDocs } from '../tests/browser/server.mjs';

const docs = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', 'docs');

// The cat, in a 0..1 square: a round head, two ears, eyes, a nose and whiskers.
const circle = (cx, cy, r, steps = 36) =>
  Array.from({ length: steps + 1 }, (_, i) => {
    const a = (i / steps) * 2 * Math.PI - Math.PI / 2;
    return [cx + r * Math.cos(a), cy + r * Math.sin(a)];
  });
const CAT = [
  circle(0.5, 0.6, 0.26),
  [
    [0.3, 0.44],
    [0.27, 0.16],
    [0.42, 0.36],
  ],
  [
    [0.7, 0.44],
    [0.73, 0.16],
    [0.58, 0.36],
  ],
  circle(0.41, 0.53, 0.025, 12),
  circle(0.59, 0.53, 0.025, 12),
  [
    [0.47, 0.62],
    [0.53, 0.62],
    [0.5, 0.67],
    [0.47, 0.62],
  ],
  [
    [0.42, 0.64],
    [0.22, 0.6],
  ],
  [
    [0.42, 0.68],
    [0.22, 0.72],
  ],
  [
    [0.58, 0.64],
    [0.78, 0.6],
  ],
  [
    [0.58, 0.68],
    [0.78, 0.72],
  ],
];

async function capture(browser, base, { file, width, height, deviceScaleFactor }) {
  const context = await browser.newContext({ viewport: { width, height }, deviceScaleFactor });
  const page = await context.newPage();
  await page.goto(base);
  await page.waitForFunction(() => document.getElementById('status').textContent.includes('offline too'));
  const box = await page.locator('#pad').boundingBox();
  for (const stroke of CAT) {
    const points = stroke.map(([x, y]) => [box.x + x * box.width, box.y + y * box.height]);
    await page.mouse.move(...points[0]);
    await page.mouse.down();
    for (const point of points.slice(1)) await page.mouse.move(...point, { steps: 4 });
    await page.mouse.up();
  }
  await page.waitForFunction(() => /[!?.]$/.test(document.getElementById('guess').textContent));
  await page.waitForTimeout(400); // the bars ease to their final width
  const headline = await page.textContent('#guess');
  await page.mouse.move(0, 0);
  await page.screenshot({ path: path.join(docs, file), type: 'jpeg', quality: 88 });
  await context.close();
  console.log(`${file}: ${width * deviceScaleFactor}x${height * deviceScaleFactor}, the page says "${headline}"`);
}

const server = await serveDocs();
const browser = await chromium.launch({ executablePath: process.env.PLAYWRIGHT_CHROMIUM || undefined });
try {
  await capture(browser, server.url, { file: 'screenshot.jpg', width: 960, height: 640, deviceScaleFactor: 2 });
  await capture(browser, server.url, { file: 'social.jpg', width: 1200, height: 630, deviceScaleFactor: 1 });
} finally {
  await browser.close();
  await server.close();
}
