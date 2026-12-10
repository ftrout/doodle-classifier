import { chromium } from 'playwright';
import { serveDocs } from './server.mjs';

const server = await serveDocs();
const browser = await chromium.launch();
const context = await browser.newContext();
const page = await context.newPage();
const seen = [];
page.on('console', (m) => {
  if (m.type() !== 'log') seen.push(m.text().slice(0, 200));
});
await page.goto(server.url);
await page.waitForFunction(() => document.getElementById('status').textContent.includes('offline too'), null, {
  timeout: 30000,
});
await context.setOffline(process.argv[2] === 'offline');
let hits = 0;
for (let i = 0; i < 15; i++) {
  await page.reload();
  await page.waitForFunction(
    () => document.getElementById('status').textContent.includes('Runs on your device'),
    null,
    { timeout: 60000 },
  );
  await page.waitForTimeout(200);
  if (seen.length) hits++;
  if (seen.length && hits === 1) console.log(seen[0]);
  seen.length = 0;
}
console.log(process.argv[2], 'visits with a warning:', hits, 'of 15');
await browser.close();
await server.close();
