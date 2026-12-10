// The demo in a real browser (headless Chromium, driven by Playwright).
//
//   npx playwright install chromium   # once
//   npm run test:browser
//
// The Node tests cover the arithmetic. These cover what only a browser can
// show: that the pages load with a clean console under their
// Content-Security-Policy, that a drawing made with the pointer is recognized,
// that the page works without a network on a second visit, and what it does
// when the model cannot be loaded.

import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import path from 'node:path';
import test, { after, before } from 'node:test';
import { fileURLToPath } from 'node:url';

import ort from 'onnxruntime-node';
import { chromium } from 'playwright';

import { softmax, strokesToInput } from '../../docs/preprocess.js';
import { serveDocs } from './server.mjs';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..');
const manifest = JSON.parse(await readFile(path.join(root, 'docs', 'model', 'model.json'), 'utf8'));
const fixture = JSON.parse(await readFile(path.join(root, 'docs', 'model', 'parity_fixture.json'), 'utf8'));

// A fixture drawing to draw on the page: one the model is sure of, and whose
// answer changes most when its last stroke is taken away again (it is undone
// below, and the page has to notice).
const session = await ort.InferenceSession.create(path.join(root, 'docs', 'model', manifest.file));
async function probabilities(strokes) {
  const input = new ort.Tensor('float32', strokesToInput(strokes), [1, 1, 28, 28]);
  const output = await session.run({ [session.inputNames[0]]: input });
  return softmax(output[session.outputNames[0]].data, manifest.temperature);
}
let drawing = null;
for (const sample of fixture.samples) {
  if (sample.strokes.length < 2) continue;
  const whole = (await probabilities(sample.strokes))[sample.label];
  const withoutLast = (await probabilities(sample.strokes.slice(0, -1)))[sample.label];
  if (whole >= 0.9 && (drawing === null || whole - withoutLast > drawing.drop))
    drawing = { ...sample, drop: whole - withoutLast };
}
assert.ok(drawing && drawing.drop > 0.2, 'the fixture has a drawing whose last stroke matters');

let server;
let browser;

before(async () => {
  server = await serveDocs();
  // PLAYWRIGHT_CHROMIUM lets a machine with its own Chromium use it instead of Playwright's download.
  browser = await chromium.launch({ executablePath: process.env.PLAYWRIGHT_CHROMIUM || undefined });
});

after(async () => {
  await browser?.close();
  await server?.close();
});

/** A page whose console errors and failed requests are collected in `problems`. */
async function open(address, contextOptions = {}) {
  const context = await browser.newContext({ viewport: { width: 1100, height: 800 }, ...contextOptions });
  const page = await context.newPage();
  const problems = [];
  page.on('console', (message) => {
    if (message.type() === 'error' || message.type() === 'warning')
      problems.push(`${message.type()}: ${message.text()}`);
  });
  page.on('pageerror', (error) => problems.push(`uncaught: ${error.message}`));
  page.on('response', (response) => {
    if (response.status() >= 400) problems.push(`HTTP ${response.status()}: ${response.url()}`);
  });
  await page.goto(new URL(address, server.url).href);
  return { context, page, problems };
}

const ready = (page) =>
  page.waitForFunction(() => document.getElementById('status').textContent.includes('Runs on your device'), null, {
    timeout: 30_000,
  });
const headline = (page) => page.textContent('#guess');

/** Draws dataset strokes (coordinates 0..255) on the pad with the mouse. */
async function draw(page, strokes) {
  const box = await page.locator('#pad').boundingBox();
  const margin = box.width * 0.15;
  const scale = (box.width - 2 * margin) / 255;
  for (const [xs, ys] of strokes) {
    await page.mouse.move(box.x + margin + xs[0] * scale, box.y + margin + ys[0] * scale);
    await page.mouse.down();
    for (let i = 1; i < xs.length; i++) {
      await page.mouse.move(box.x + margin + xs[i] * scale, box.y + margin + ys[i] * scale, { steps: 3 });
    }
    await page.mouse.up();
  }
}

const settledOn = (page, name) =>
  page.waitForFunction(
    (wanted) => {
      const text = document.getElementById('guess').textContent;
      return text.includes(wanted) && !text.endsWith('…');
    },
    name,
    { timeout: 10_000 },
  );

test('selftest.html passes in the browser, with a clean console', async () => {
  const { context, page, problems } = await open('selftest.html');
  await page.waitForFunction(() => window.__selftest, null, { timeout: 60_000 });
  const result = await page.evaluate(() => window.__selftest);
  assert.ok(result.passed, JSON.stringify(result.results, null, 2));
  assert.deepEqual(problems, []);
  await context.close();
});

test('a drawing made with the pointer is recognized, announced, and can be undone and cleared', async () => {
  const { context, page, problems } = await open('');
  await ready(page);
  assert.equal(await headline(page), 'Draw something…');
  assert.equal(await page.getAttribute('#undo', 'aria-disabled'), 'true');
  assert.equal((await page.locator('#labels li').count()) + (manifest.other_label ? 1 : 0), manifest.labels.length);

  await draw(page, drawing.strokes);
  assert.match(await headline(page), /…$/, 'tentative wording right after the last stroke');
  await settledOn(page, drawing.category);
  const settled = await headline(page);
  assert.equal(await page.textContent('#announce'), settled, 'the settled guess is announced to screen readers');
  assert.equal(await page.textContent('.bar-row:first-child .bar-label'), drawing.category);
  assert.equal(await page.textContent('#labels li.top'), drawing.category);

  // Undo one stroke. The page must stop stating its answer to the old drawing
  // at once, and take the usual pause before it states one about the new.
  const trace = await page.evaluate(
    () =>
      new Promise((resolve) => {
        const guess = document.getElementById('guess');
        const seen = [];
        const started = performance.now();
        document.getElementById('undo').click();
        const frame = () => {
          seen.push([performance.now() - started, guess.textContent]);
          if (performance.now() - started < 1500) requestAnimationFrame(frame);
          else resolve(seen);
        };
        requestAnimationFrame(frame);
      }),
  );
  const firstTentative = trace.findIndex(([, text]) => text.endsWith('…'));
  assert.ok(
    firstTentative >= 0 && trace[firstTentative][0] < 400,
    `no tentative headline after undo: ${JSON.stringify(trace.slice(0, 12))}`,
  );
  for (const [, text] of trace.slice(0, firstTentative))
    assert.equal(text, settled, 'only the old headline until the new prediction arrives');
  const pauseEnds = trace[firstTentative][0] + 600; // the pause is 800 ms
  for (const [time, text] of trace.slice(firstTentative)) {
    if (time < pauseEnds) assert.match(text, /…$/, `stated "${text}" ${Math.round(time)} ms after an undo`);
  }

  // The runtime was downloaded once, by the preload that preload.js starts on a first visit.
  const runtime = await page.evaluate(() =>
    performance
      .getEntriesByType('resource')
      .filter((entry) => entry.name.endsWith('.wasm'))
      .map((entry) => entry.initiatorType),
  );
  assert.deepEqual(runtime, ['link']);

  await page.click('#clear');
  await page.waitForFunction(() => document.getElementById('guess').textContent === 'Draw something…');
  assert.equal(await page.textContent('#announce'), 'Drawing cleared.');
  assert.deepEqual(problems, []);
  await context.close();
});

test('a second visit works without a network', async () => {
  const { context, page, problems } = await open('');
  await page.waitForFunction(() => document.getElementById('status').textContent.includes('offline too'), null, {
    timeout: 30_000,
  });
  await context.setOffline(true);
  await page.reload();
  await ready(page);
  await draw(page, drawing.strokes);
  await settledOn(page, drawing.category);
  assert.deepEqual(problems, []);
  await context.close();
});

test('a new release of the runtime replaces the kept one whole or not at all, and is used from the next visit', async () => {
  const { context, page } = await open('');
  await page.waitForFunction(() => document.getElementById('status').textContent.includes('offline too'), null, {
    timeout: 30_000,
  });
  const script = '/vendor/onnxruntime-web/ort.wasm.min.js';
  const wasm = '/vendor/onnxruntime-web/ort-wasm-simd-threaded.wasm';
  const released = Buffer.concat([await readFile(path.join(root, 'docs', script)), Buffer.from('\n// later\n')]);
  // Looks in the service worker's own cache, not in the one a new release is downloaded into.
  const keptIsNew = () =>
    page.evaluate(
      async (address) => {
        const kept = await (await caches.open('doodle-classifier-v1')).match(address);
        return (await kept.text()).endsWith('// later\n');
      },
      new URL(script.slice(1), server.url).href,
    );
  try {
    // The server has a new script, but the WebAssembly file that goes with it cannot be had.
    server.overrides.set(script, released);
    server.overrides.set(wasm, 503);
    await page.reload();
    await ready(page);
    await page.waitForTimeout(1500);
    assert.equal(await keptIsNew(), false, 'half a release was kept');

    // Now all of it can: this visit still runs the kept release, and fetches the new one behind it.
    server.overrides.delete(wasm);
    await page.reload();
    await ready(page);
    const deadline = Date.now() + 20_000;
    while (!(await keptIsNew())) {
      assert.ok(Date.now() < deadline, 'the new release was never kept');
      await page.waitForTimeout(200);
    }
    await context.setOffline(true);
    await page.reload();
    await ready(page);
    assert.equal(await keptIsNew(), true);
  } finally {
    server.overrides.clear();
  }
  await context.close();
});

/** Opens the demo with model.json replaced by `change(manifest)`, service worker off so the route is seen. */
async function openWithManifest(change) {
  const context = await browser.newContext({ serviceWorkers: 'block' });
  const page = await context.newPage();
  let served = 0;
  await page.route('**/model/model.json', (route) => {
    served += 1;
    return route.fulfill({ json: change(structuredClone(manifest)) });
  });
  await page.goto(server.url);
  await page.waitForFunction(() => !document.getElementById('retry').hidden, null, { timeout: 30_000 });
  return { context, page, served: () => served };
}

test('a model file that is not the one model.json describes is refused, and loading can be tried again', async () => {
  const { context, page, served } = await openWithManifest((changed) => ({ ...changed, sha256: 'f'.repeat(64) }));
  assert.equal(await headline(page), 'The model could not be loaded.');
  assert.match(await page.textContent('#status'), /does not match its description/);
  assert.equal(served(), 2, 'both files were fetched a second time, past the caches, before giving up');

  await page.unroute('**/model/model.json');
  await page.click('#retry');
  await ready(page);
  assert.equal(await page.isHidden('#retry'), true);
  await draw(page, drawing.strokes);
  await settledOn(page, drawing.category);
  await context.close();
});

test('a model with a different number of outputs than labels is refused', async () => {
  const { context, page } = await openWithManifest((changed) => ({ ...changed, labels: changed.labels.slice(1) }));
  assert.match(await page.textContent('#status'), /outputs but model\.json names/);
  await context.close();
});

test('a long scribble does not stop the page from keeping up with the pen', async () => {
  const { context, page } = await open('');
  await ready(page);
  const box = await page.locator('#pad').boundingBox();
  // 6,000 points in one stroke, fed straight to the page's handlers, then the time each of the next frames took.
  const frames = await page.evaluate(
    async ({ x, y, size }) => {
      const pad = document.getElementById('pad');
      const send = (type, px, py) =>
        pad.dispatchEvent(
          new PointerEvent(type, {
            pointerId: 7,
            pointerType: 'pen',
            button: 0,
            clientX: px,
            clientY: py,
            bubbles: true,
          }),
        );
      const point = (i) => [x + size * (0.5 + 0.45 * Math.sin(i * 0.37)), y + size * (0.5 + 0.45 * Math.cos(i * 0.23))];
      send('pointerdown', ...point(0));
      for (let i = 1; i < 6000; i++) send('pointermove', ...point(i));
      const times = [];
      let last = performance.now();
      for (let i = 6000; i < 6060; i++) {
        send('pointermove', ...point(i));
        await new Promise((resolve) => requestAnimationFrame(resolve));
        times.push(performance.now() - last);
        last = performance.now();
      }
      send('pointerup', ...point(6060));
      return times;
    },
    { x: box.x, y: box.y, size: box.width },
  );
  const slow = frames.filter((ms) => ms > 34).length; // frames that took more than two at 60 Hz
  assert.ok(
    slow <= frames.length / 3,
    `${slow} of ${frames.length} frames were slow: ${frames.map(Math.round).join(' ')}`,
  );
  await page.waitForFunction(() => /[!?.]$/.test(document.getElementById('guess').textContent), null, {
    timeout: 10_000,
  });
  await context.close();
});
