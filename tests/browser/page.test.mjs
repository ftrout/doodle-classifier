// The demo in a real browser (headless Chromium, driven by Playwright).
//
//   npx playwright install chromium   # once
//   npm run test:browser
//
// The Node tests cover the arithmetic. These cover what only a browser can
// show: that the pages load with a clean console under their
// Content-Security-Policy, that the model runs in a worker (and on the page
// where it cannot), that a drawing made with the pointer is recognized, that
// the page works without a network on a second visit, what it does when the
// model cannot be loaded, and that the layout holds: nothing moves while the
// page loads, and a long headline is set smaller instead of being cut off.

import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import path from 'node:path';
import test, { after, before } from 'node:test';
import { fileURLToPath } from 'node:url';

import { chromium } from 'playwright';

import { createNet } from '../../docs/net.js';
import { softmax, strokesToInput } from '../../docs/preprocess.js';
import { serveDocs } from './server.mjs';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..');
const manifest = JSON.parse(await readFile(path.join(root, 'docs', 'model', 'model.json'), 'utf8'));
const fixture = JSON.parse(await readFile(path.join(root, 'docs', 'model', 'parity_fixture.json'), 'utf8'));

// A fixture drawing to draw on the page: one the model is sure of, and whose
// answer changes most when its last stroke is taken away again (it is undone
// below, and the page has to notice).
const weights = await readFile(path.join(root, 'docs', 'model', manifest.file));
const net = createNet(manifest, weights.buffer.slice(weights.byteOffset, weights.byteOffset + weights.byteLength));
const probabilities = (strokes) => softmax(net.run(strokesToInput(strokes)), manifest.temperature);
let drawing = null;
for (const sample of fixture.samples) {
  if (sample.strokes.length < 2) continue;
  const whole = probabilities(sample.strokes)[sample.label];
  const withoutLast = probabilities(sample.strokes.slice(0, -1))[sample.label];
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

/**
 * A page whose console errors and failed requests are collected in `problems`.
 * `prepare(context)` runs before the page is opened.
 */
async function open(address, prepare = () => {}) {
  const context = await browser.newContext({ viewport: { width: 1100, height: 800 } });
  await prepare(context);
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

/** Opens selftest.html, waits for it to finish and returns what it reported. */
async function selftest(prepare) {
  const opened = await open('selftest.html', prepare);
  await opened.page.waitForFunction(() => window.__selftest, null, { timeout: 60_000 });
  const { passed, results } = await opened.page.evaluate(() => window.__selftest);
  assert.ok(passed, JSON.stringify(results, null, 2));
  return { ...opened, checks: results.map(({ name }) => name).join('\n') };
}

test('selftest.html passes in the browser, with a clean console', async () => {
  const { context, problems, checks } = await selftest();
  assert.match(checks, /in a worker/, 'the model ran in a worker');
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

  // Everything a first visit downloads: the page's own files and the model, and no runtime to run it with.
  const downloads = await page.evaluate(() =>
    [...performance.getEntriesByType('navigation'), ...performance.getEntriesByType('resource')].map((entry) => [
      new URL(entry.name).pathname,
      entry.decodedBodySize,
    ]),
  );
  const names = new Set(downloads.map(([name]) => name));
  assert.ok(names.has('/worker.js') && names.has(`/model/${manifest.file}`), [...names].join(' '));
  const sizes = new Map(downloads); // a script the page and its worker both load is counted once
  const total = [...sizes.values()].reduce((sum, size) => sum + size, 0);
  assert.ok(total < 300_000, `a first visit downloaded ${total} bytes: ${JSON.stringify([...sizes])}`);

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

test('what an earlier version of the page kept for ONNX Runtime is let go', async () => {
  // selftest.html has no service worker, so the cache can be filled as the old page left it.
  const { context, page } = await open('selftest.html');
  const retired = ['vendor/onnxruntime-web/ort-wasm-simd-threaded.wasm', 'preload.js', 'model/doodle.onnx?v=0123'];
  await page.evaluate(async (names) => {
    const cache = await caches.open('doodle-classifier-v1');
    for (const name of [...names, 'style.css']) await cache.put(name, new Response('kept by an earlier version'));
  }, retired);
  await page.goto(server.url);
  await page.waitForFunction(() => document.getElementById('status').textContent.includes('offline too'), null, {
    timeout: 30_000,
  });
  const kept = await page.evaluate(async () => {
    const cache = await caches.open('doodle-classifier-v1');
    return (await cache.keys()).map((request) => request.url.replace(location.href, ''));
  });
  for (const name of retired) assert.ok(!kept.includes(name), `${name} is still kept: ${kept.join(' ')}`);
  for (const name of ['style.css', 'worker.js', 'net.js', `model/${manifest.file}?v=${manifest.sha256.slice(0, 16)}`])
    assert.ok(kept.includes(name), `${name} is not kept: ${kept.join(' ')}`);
  await context.close();
});

test('without workers the model runs on the page, and gives the same answers', async () => {
  // What a browser that cannot start a worker from a module does: here the constructor fails outright.
  const { context, page, problems, checks } = await selftest((context) =>
    context.addInitScript(() => {
      window.Worker = class {
        constructor() {
          throw new Error('no workers here');
        }
      };
    }),
  );
  assert.match(checks, /no worker/, 'the model ran on the page');

  await page.goto(server.url);
  await ready(page);
  await draw(page, drawing.strokes);
  await settledOn(page, drawing.category);
  assert.deepEqual(problems, []);
  await context.close();
});

/** Opens the demo with model.json replaced by `change(manifest)`, service worker off so the route is seen. */
async function openWithManifest(change, viewport = { width: 1100, height: 800 }) {
  const context = await browser.newContext({ serviceWorkers: 'block', viewport });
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
  // On a small phone, where the reason and the button have the least room.
  const { context, page, served } = await openWithManifest((changed) => ({ ...changed, sha256: 'f'.repeat(64) }), {
    width: 320,
    height: 568,
  });
  assert.equal(await headline(page), 'The model didn’t load.');
  assert.match(await page.textContent('#status'), /does not match its description/);
  assert.equal(served(), 2, 'both files were fetched a second time, past the caches, before giving up');
  assert.equal(await page.isHidden('#bars'), true, 'no empty bars where the reason is');
  const button = await page.locator('#retry').boundingBox();
  assert.ok(button.y + button.height <= 568, `"Try again" ends at ${button.y + button.height}, below the first screen`);

  await page.unroute('**/model/model.json');
  await page.click('#retry');
  await ready(page);
  assert.equal(await page.isHidden('#retry'), true);
  assert.equal(await page.isVisible('#bars'), true);
  await draw(page, drawing.strokes);
  await settledOn(page, drawing.category);
  await context.close();
});

test('a model with a different number of outputs than labels is refused', async () => {
  const { context, page } = await openWithManifest((changed) => ({ ...changed, labels: changed.labels.slice(1) }));
  assert.match(await page.textContent('#status'), /outputs but model\.json names/);
  await context.close();
});

test('a pen that leaves the pad draws along its edge, and the model is shown only what is on the pad', async () => {
  const { context, page, problems } = await open('');
  await ready(page);
  const box = await page.locator('#pad').boundingBox();
  // Down the middle of the pad, then out through its right edge to twice its width away.
  await page.mouse.move(box.x + box.width * 0.5, box.y + box.height * 0.2);
  await page.mouse.down();
  await page.mouse.move(box.x + box.width * 0.5, box.y + box.height * 0.8, { steps: 5 });
  await page.mouse.move(box.x + box.width * 3, box.y + box.height * 0.8, { steps: 10 });
  await page.mouse.up();
  await page.waitForFunction(() => /[!?.]$/.test(document.getElementById('guess').textContent), null, {
    timeout: 10_000,
  });
  // The rows of the 28x28 model input with ink in them. The line down the pad
  // is the taller side of what can be seen, so it fills the picture's height.
  // Were the part outside the pad counted, it would be shrunk to a third of it.
  const rows = await page.evaluate(() => {
    const preview = document.getElementById('preview');
    const { data } = preview.getContext('2d').getImageData(0, 0, 28, 28);
    let inked = 0;
    for (let row = 0; row < 28; row++) {
      let ink = false;
      for (let col = 0; col < 28; col++) ink ||= data[(row * 28 + col) * 4] > 127;
      if (ink) inked += 1;
    }
    return inked;
  });
  assert.ok(rows >= 20, `the line down the pad fills ${rows} of the model's 28 rows`);
  assert.deepEqual(problems, []);
  await context.close();
});

test('a headline too long for its line is set smaller, not cut off, and the pad stays where it is', async () => {
  // A model retrained on a category with a long name, on a small phone and in the narrowest side-by-side layout.
  const longName = 'The Great Wall of China';
  for (const viewport of [
    { width: 320, height: 568 },
    { width: 800, height: 600 },
  ]) {
    const context = await browser.newContext({ serviceWorkers: 'block', viewport });
    const page = await context.newPage();
    await page.route('**/model/model.json', (route) => {
      const changed = structuredClone(manifest);
      changed.labels[drawing.label] = longName;
      return route.fulfill({ json: changed });
    });
    await page.goto(server.url);
    await ready(page);
    const measure = () =>
      page.evaluate(() => {
        const guess = document.getElementById('guess');
        return {
          text: guess.textContent,
          needed: guess.scrollWidth,
          room: guess.clientWidth,
          size: parseFloat(getComputedStyle(guess).fontSize),
          height: guess.getBoundingClientRect().height,
          pad: document.getElementById('pad').getBoundingClientRect().top,
        };
      });
    const before = await measure();
    assert.equal(await page.textContent('#vocab-title'), 'It knows 30 things');
    assert.equal(await page.locator('#labels li', { hasText: longName }).count(), 1, 'the list is the model’s own');

    await draw(page, drawing.strokes);
    await settledOn(page, longName);
    const after = await measure();
    const at = `at ${viewport.width}x${viewport.height}: ${JSON.stringify(after)}`;
    assert.equal(after.text, `That’s ${longName}!`);
    assert.ok(after.needed <= after.room, `the headline is cut off ${at}`);
    assert.ok(after.size < before.size, `the headline was not set smaller ${at}`);
    assert.equal(after.height, before.height, `the headline changed height ${at}`);
    assert.equal(after.pad, before.pad, `the pad moved ${at}`);

    await page.click('#clear');
    await page.waitForFunction(() => document.getElementById('guess').textContent === 'Draw something…');
    assert.equal((await measure()).size, before.size, 'a short headline is back at full size');
    await context.close();
  }
});

test('nothing on the page moves while it loads', async () => {
  for (const viewport of [
    { width: 1280, height: 800 },
    { width: 390, height: 844 },
  ]) {
    const context = await browser.newContext({ viewport });
    const page = await context.newPage();
    // On a slow connection the page is painted before its script has arrived.
    await page.route('**/app.js', async (route) => {
      await new Promise((resolve) => setTimeout(resolve, 400));
      await route.continue();
    });
    await page.goto(server.url);
    await ready(page);
    const shift = await page.evaluate(
      () =>
        new Promise((resolve) => {
          let total = 0;
          new PerformanceObserver((list) => {
            for (const entry of list.getEntries()) total += entry.value;
          }).observe({ type: 'layout-shift', buffered: true });
          setTimeout(() => resolve(total), 300);
        }),
    );
    assert.equal(shift, 0, `layout shift of ${shift} at ${viewport.width}x${viewport.height}`);
    // The list of things is beside the pad where there is room, on the first screen.
    if (viewport.width >= 780) {
      const list = await page.locator('.vocab').boundingBox();
      assert.ok(list.y + list.height <= viewport.height, `the list ends at ${list.y + list.height}`);
    }
    await context.close();
  }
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
