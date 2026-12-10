// Draws the app's icons from docs/favicon.svg, for the home screen of a phone
// or the dock of a computer the demo is installed on (docs/manifest.webmanifest):
//
//   docs/icon-192.png, docs/icon-512.png   the favicon as it is, corners rounded
//   docs/icon-maskable-512.png             the same on a full square, for systems
//                                          that cut icons to their own shape
//
//     npx playwright install chromium   # once
//     node tools/icons.mjs
//
// Run it again after changing favicon.svg.

import { readFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { chromium } from 'playwright';

const docs = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', 'docs');
const favicon = await readFile(path.join(docs, 'favicon.svg'), 'utf8');
// Without the rounded corners the background reaches every edge. The star is
// well inside the middle four fifths, which is all a mask is sure to keep.
const square = favicon.replace(/\srx="[^"]*"/, '');
if (square === favicon) throw new Error('favicon.svg has no rounded rectangle to square off');

const browser = await chromium.launch({ executablePath: process.env.PLAYWRIGHT_CHROMIUM || undefined });
try {
  for (const [file, size, svg] of [
    ['icon-192.png', 192, favicon],
    ['icon-512.png', 512, favicon],
    ['icon-maskable-512.png', 512, square],
  ]) {
    const page = await browser.newPage({ viewport: { width: size, height: size } });
    await page.setContent(
      `<style>html, body { margin: 0; background: transparent } svg { display: block; width: ${size}px; height: ${size}px }</style>${svg}`,
    );
    await page.screenshot({ path: path.join(docs, file), omitBackground: true });
    await page.close();
    console.log(`${file}: ${size}x${size}`);
  }
} finally {
  await browser.close();
}
