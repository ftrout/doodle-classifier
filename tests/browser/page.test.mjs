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
  page.waitForFunction(() => document.getElementById('status').textContent.startsWith('Ready in'), null, {
    timeout: 30_000,
  });
const headline = (page) => page.textContent('#guess');
/** Waits for what is under the pad ('empty' or 'bars'): the page shows it with its next frame. */
const shown = (page, id) => page.waitForFunction((name) => !document.getElementById(name).hidden, id);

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
  assert.equal((await page.locator('#labels button').count()) + (manifest.other_label ? 1 : 0), manifest.labels.length);
  // Nothing to guess at yet: a line on what will be there, in place of five empty bars.
  assert.equal(await page.isVisible('#empty'), true);
  assert.equal(await page.isHidden('#bars'), true);

  await draw(page, drawing.strokes);
  assert.match(await headline(page), /…$/, 'tentative wording right after the last stroke');
  await settledOn(page, drawing.category);
  const settled = await headline(page);
  assert.equal(await page.textContent('#announce'), settled, 'the settled guess is announced to screen readers');
  assert.equal(await page.isVisible('#bars'), true);
  assert.equal(await page.isHidden('#empty'), true);
  assert.equal(await page.textContent('.bar-row:first-child .bar-label'), drawing.category);
  assert.equal(await page.textContent('#labels button.top'), drawing.category);
  // "something else" is not one of the things, and is the only row marked as apart from them.
  if (manifest.other_label) {
    const marked = await page
      .locator('.bar-row')
      .evaluateAll((rows) =>
        rows.map((row) => [row.querySelector('.bar-label').textContent, row.classList.contains('other')]),
      );
    for (const [name, other] of marked) assert.equal(other, name === manifest.other_label, JSON.stringify(marked));
  }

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
  assert.equal(await page.isVisible('#empty'), true);
  assert.deepEqual(problems, []);
  await context.close();
});

test('a stroke taken back with Undo can be put back with Redo, until something new is drawn', async () => {
  const { context, page, problems } = await open('');
  await ready(page);
  const disabled = async () => [
    await page.getAttribute('#undo', 'aria-disabled'),
    await page.getAttribute('#redo', 'aria-disabled'),
  ];
  assert.deepEqual(await disabled(), ['true', 'true']);
  await draw(page, drawing.strokes);
  await settledOn(page, drawing.category);
  const whole = await headline(page);
  assert.deepEqual(await disabled(), ['false', 'true']);

  // The last stroke is the one that makes this drawing what it is (see `drawing` above).
  await page.click('#undo');
  await page.waitForFunction((text) => document.getElementById('guess').textContent !== text, whole);
  assert.deepEqual(await disabled(), ['false', 'false']);
  await page.click('#redo');
  await settledOn(page, drawing.category);
  assert.equal(await headline(page), whole);
  assert.deepEqual(await disabled(), ['false', 'true']);

  // With the keyboard: two back, two forward (the second by Ctrl+Y).
  await page.keyboard.press('Control+z');
  await page.keyboard.press('Control+z');
  await page.keyboard.press('Control+Shift+Z');
  await page.keyboard.press('Control+y');
  assert.deepEqual(await disabled(), ['false', 'true']);
  await settledOn(page, drawing.category);
  // ⌘Y is Safari's "Show History", and is left to it.
  await page.keyboard.press('Control+z');
  await page.keyboard.press('Meta+y');
  assert.deepEqual(await disabled(), ['false', 'false']);
  await page.keyboard.press('Control+y');

  // A new stroke after an undo is a new history: the stroke taken back is gone.
  await page.click('#undo');
  const box = await page.locator('#pad').boundingBox();
  await page.mouse.move(box.x + 20, box.y + 20);
  await page.mouse.down();
  await page.mouse.move(box.x + 60, box.y + 30, { steps: 3 });
  await page.mouse.up();
  assert.deepEqual(await disabled(), ['false', 'true']);
  assert.deepEqual(problems, []);
  await context.close();
});

test('"Watch an example" draws a thing on the pad, and the model says what it is', async () => {
  const { context, page, problems } = await open('');
  await ready(page);
  const things = manifest.labels.filter((name) => name !== manifest.other_label);
  const named = () => page.textContent('#guess strong');

  await page.click('#example');
  // While it is being drawn the button is out of the way, and nothing is stated as fact.
  await page.waitForFunction(() => document.getElementById('example').hidden);
  assert.doesNotMatch(await headline(page), /!$/);
  await page.waitForFunction(() => /^Th(at’s|ose are) .*!$/.test(document.getElementById('guess').textContent), null, {
    timeout: 15_000,
  });
  const first = await named();
  assert.ok(things.includes(first), `the page says "${await headline(page)}"`);
  assert.equal(await page.getAttribute('#undo', 'aria-disabled'), 'false', 'its strokes can be undone like any others');

  // The button is back once the pad is empty, and the next example is another thing.
  await page.click('#clear');
  await page.click('#example');
  await page.waitForFunction(
    (before) => {
      const text = document.getElementById('guess').textContent;
      return /^Th(at’s|ose are) .*!$/.test(text) && !text.includes(before);
    },
    first,
    { timeout: 15_000 },
  );
  assert.ok(things.includes(await named()));

  // Drawing over an example that is still being drawn stops it where it is.
  await page.click('#clear');
  await page.click('#example');
  await page.waitForFunction(() => document.getElementById('example').hidden);
  const box = await page.locator('#pad').boundingBox();
  await page.mouse.move(box.x + 20, box.y + 20);
  await page.mouse.down();
  await page.mouse.move(box.x + 40, box.y + 40, { steps: 2 });
  await page.mouse.up();
  // Two pictures of the pad, some frames apart, are the same picture.
  await page.waitForTimeout(300); // "Draw here" has faded
  const picture = () => page.locator('.canvas-wrap').screenshot();
  const stopped = await picture();
  await page.waitForTimeout(400);
  assert.ok(stopped.equals(await picture()), 'the example went on drawing');
  assert.deepEqual(problems, []);
  await context.close();
});

test('with less motion asked for, an example is there at once', async () => {
  const context = await browser.newContext({ reducedMotion: 'reduce' });
  const page = await context.newPage();
  await page.goto(server.url);
  await ready(page);
  await page.click('#example');
  await page.waitForFunction(() => document.getElementById('undo').getAttribute('aria-disabled') === 'false');
  // No frame in which the drawing is still growing: what is on the pad now is all of it.
  await page.waitForTimeout(300); // "Draw here" has faded
  const atOnce = await page.locator('.canvas-wrap').screenshot();
  await page.waitForTimeout(300);
  assert.ok(atOnce.equals(await page.locator('.canvas-wrap').screenshot()));
  await context.close();
});

test('a challenge: a thing to draw, a clock that starts with the first stroke, and a result', async () => {
  const { context, page, problems } = await open('');
  await ready(page);
  assert.equal(await page.isHidden('#task'), true);

  // Picked from the list.
  const chip = page.locator('#labels button', { hasText: new RegExp(`^${drawing.category}$`) });
  await chip.click();
  const asked = await page.textContent('#task-text');
  assert.match(asked, new RegExp(`^Draw (an? )?${drawing.category}$`));
  assert.equal(await page.textContent('#task-clock'), '0:20');
  assert.match(await page.textContent('#empty-note'), new RegExp(`^${asked}\\. You have 20 seconds`));
  assert.match(await page.textContent('#announce'), new RegExp(`^${asked}\\.`));
  assert.equal(await chip.evaluate((node) => node.classList.contains('target')), true);
  assert.equal(await page.isHidden('#example'), true, 'no example to copy from');
  assert.equal(await page.isHidden('#challenge'), true);
  // The clock has not started: it waits for the pen.
  await page.waitForTimeout(1200);
  assert.equal(await page.textContent('#task-clock'), '0:20');

  await draw(page, drawing.strokes);
  await page.waitForFunction(() => !document.getElementById('task-next').hidden, null, { timeout: 15_000 });
  assert.match(await page.textContent('#task-text'), /^Got it in \d+\.\d s$/);
  assert.equal(await page.isHidden('#task-clock'), true);
  assert.equal(await chip.evaluate((node) => node.classList.contains('done')), true);

  // Next: another thing, on an empty pad.
  await page.click('#task-next');
  const next = await page.textContent('#task-text');
  assert.match(next, /^Draw /);
  assert.notEqual(next, asked);
  await shown(page, 'empty');
  assert.equal(await page.getAttribute('#clear', 'aria-disabled'), 'true');
  assert.equal(await page.locator('#labels button.target').count(), 1);
  assert.equal(await chip.evaluate((node) => node.classList.contains('target')), false);

  // And out.
  await page.click('#task-stop');
  assert.equal(await page.isHidden('#task'), true);
  assert.equal(await page.locator('#labels button.target').count(), 0);
  assert.equal(await page.isVisible('#challenge'), true);
  assert.equal(await chip.evaluate((node) => node.classList.contains('done')), true, 'what was drawn stays ticked');
  assert.deepEqual(problems, []);
  await context.close();
});

test('Undo brings back what Clear, or a new challenge, took off the pad', async () => {
  const { context, page, problems } = await open('');
  await ready(page);
  const other = manifest.labels.find((name) => name !== drawing.category && name !== manifest.other_label);
  const chip = page.locator('#labels button', { hasText: new RegExp(`^${other}$`) });
  const line = async () => {
    const box = await page.locator('#pad').boundingBox();
    await page.mouse.move(box.x + box.width * 0.4, box.y + box.height * 0.5);
    await page.mouse.down();
    await page.mouse.move(box.x + box.width * 0.6, box.y + box.height * 0.5, { steps: 3 });
    await page.mouse.up();
  };
  await draw(page, drawing.strokes);
  await settledOn(page, drawing.category);
  const whole = await headline(page);

  // Clear is next to Redo, and easily pressed by mistake.
  await page.click('#clear');
  await page.waitForFunction(() => document.getElementById('guess').textContent === 'Draw something…');
  assert.equal(await page.getAttribute('#undo', 'aria-disabled'), 'false');
  await page.click('#undo');
  assert.equal(await page.textContent('#announce'), 'Drawing restored.');
  await shown(page, 'bars');
  await settledOn(page, drawing.category);
  assert.equal(await headline(page), whole);

  // A thing in the list is one press from a new challenge, which starts on an
  // empty pad. Undo takes that press back: the drawing, and no challenge.
  await chip.click();
  assert.equal(await page.isVisible('#task'), true);
  await shown(page, 'empty');
  await page.keyboard.press('Control+z');
  assert.equal(await page.isHidden('#task'), true);
  await settledOn(page, drawing.category);
  assert.equal(await headline(page), whole);

  // Once something new is drawn, what was cleared is gone: Undo takes the new stroke and no more.
  await page.click('#clear');
  await line();
  await page.click('#undo');
  assert.equal(await page.getAttribute('#undo', 'aria-disabled'), 'true');
  // Said again when it happens again (the space is what makes a screen reader say it).
  assert.equal(await page.textContent('#announce'), 'Drawing cleared.\u00a0');

  // In a challenge that has begun, a cleared pad says the clock is running,
  // and Undo brings the stroke back and leaves the challenge on.
  await chip.click();
  await line();
  await page.click('#clear');
  assert.match(await page.textContent('#empty-note'), /The clock is running\.$/);
  await page.click('#undo');
  assert.equal(await page.isVisible('#task'), true);
  await shown(page, 'bars');
  assert.deepEqual(problems, []);
  await context.close();
});

test('the keyboard keeps its place when a challenge button is pressed and goes away', async () => {
  const { context, page, problems } = await open('');
  await ready(page);
  // Two frames on: a browser takes the focus from a hidden button when it next draws the page.
  const focused = () =>
    page.evaluate(
      () =>
        new Promise((resolve) => {
          requestAnimationFrame(() =>
            requestAnimationFrame(() => {
              const node = document.activeElement;
              resolve(node === document.body ? 'nothing' : node.id || node.textContent);
            }),
          );
        }),
    );
  await page.focus('#challenge');
  await page.keyboard.press('Enter');
  assert.equal(await focused(), 'task-stop');
  await page.keyboard.press('Enter');
  assert.equal(await focused(), 'challenge', '"Challenge me" is back on an empty pad');

  const chip = page.locator('#labels button', { hasText: new RegExp(`^${drawing.category}$`) });
  await chip.focus();
  await page.keyboard.press('Enter');
  assert.equal(await focused(), drawing.category, 'a thing in the list stays where it is');
  await draw(page, drawing.strokes);
  await page.waitForFunction(() => !document.getElementById('task-next').hidden, null, { timeout: 15_000 });
  await page.focus('#task-next');
  await page.keyboard.press('Enter');
  assert.equal(await focused(), 'task-stop');

  // Ended with a drawing on the pad, where there is no "Challenge me": the thing that was asked for.
  const asked = (await page.textContent('#task-text')).replace(/^Draw (an? )?/, '');
  const box = await page.locator('#pad').boundingBox();
  await page.mouse.move(box.x + box.width * 0.4, box.y + box.height * 0.5);
  await page.mouse.down();
  await page.mouse.move(box.x + box.width * 0.6, box.y + box.height * 0.5, { steps: 3 });
  await page.mouse.up();
  await page.focus('#task-stop');
  await page.keyboard.press('Enter');
  assert.equal(await focused(), asked);
  assert.deepEqual(problems, []);
  await context.close();
});

test('an example that cannot be loaded says so', async () => {
  // No service worker, which would answer from its own copy.
  const context = await browser.newContext({ serviceWorkers: 'block' });
  const page = await context.newPage();
  await page.goto(server.url);
  await ready(page);
  const readyMessage = await page.textContent('#status');
  await page.route('**/examples.json', (route) => route.abort());
  await page.click('#example');
  await page.waitForFunction(() => document.getElementById('status').classList.contains('error'));
  assert.match(await page.textContent('#status'), /^The example didn’t load\./);
  assert.equal(await page.isVisible('#example'), true, 'it can be tried again');

  await page.unroute('**/examples.json');
  await page.click('#example');
  await page.waitForFunction(() => !document.getElementById('status').classList.contains('error'), null, {
    timeout: 15_000,
  });
  assert.equal(await page.textContent('#status'), readyMessage);
  assert.equal(await page.isVisible('#bars'), true);
  await context.close();
});

test('with large text set in the browser, no letter is cut and nothing moves when the bars come', async () => {
  const { context, page, problems } = await open('');
  await page.setViewportSize({ width: 390, height: 844 });
  await ready(page);
  // What a browser's "very large" text setting does. (The page's policy allows no style from here but this.)
  await page.evaluate(() => document.documentElement.style.setProperty('font-size', '24px'));
  const below = () => page.evaluate(() => Math.round(document.getElementById('status').getBoundingClientRect().top));
  const before = await below();
  await draw(page, drawing.strokes);
  await settledOn(page, drawing.category);
  assert.equal(await below(), before, 'the bars take the room the line before them had');
  const cut = await page
    .locator('.bar-label, #task-text')
    .evaluateAll((nodes) =>
      nodes.filter((node) => node.scrollHeight > node.clientHeight).map((node) => node.textContent),
    );
  assert.deepEqual(cut, [], 'letters cut off at the bottom');
  assert.deepEqual(problems, []);
  await context.close();
});

test('on a touch screen a tapped button does not keep its hover colour', async () => {
  const colours = async (options) => {
    const context = await browser.newContext(options);
    const page = await context.newPage();
    await page.goto(server.url);
    await ready(page);
    const chip = page.locator('#labels button').first();
    const colour = () => chip.evaluate((node) => getComputedStyle(node).borderTopColor);
    const idle = await colour();
    await chip.hover();
    await page.waitForTimeout(400); // the colour is eased in
    const hovered = await colour();
    await context.close();
    return { idle, hovered };
  };
  const mouse = await colours({});
  assert.notEqual(mouse.hovered, mouse.idle, 'a mouse over a button shows');
  const touch = await colours({ hasTouch: true, isMobile: true, viewport: { width: 390, height: 844 } });
  assert.equal(touch.hovered, touch.idle);
});

test('a challenge is lost when its twenty seconds are up', async () => {
  const context = await browser.newContext({ viewport: { width: 1100, height: 800 } });
  const page = await context.newPage();
  await page.clock.install(); // the page's clock is the test's to move
  await page.goto(server.url);
  await ready(page);
  await page.click('#challenge');
  assert.match(await page.textContent('#task-text'), /^Draw /);

  // One short line, which is none of the things, and then the clock is moved on.
  const box = await page.locator('#pad').boundingBox();
  await page.mouse.move(box.x + box.width * 0.4, box.y + box.height * 0.5);
  await page.mouse.down();
  await page.mouse.move(box.x + box.width * 0.6, box.y + box.height * 0.5, { steps: 3 });
  await page.mouse.up();
  await page.clock.runFor(8_000);
  assert.equal(await page.textContent('#task-clock'), '0:12');
  assert.equal(await page.isHidden('#task-next'), true);
  await page.clock.runFor(12_500);
  assert.equal(await page.textContent('#task-text'), 'Time’s up');
  assert.equal(await page.isVisible('#task-next'), true);
  assert.match(await page.textContent('#announce'), /^Time’s up\./);
  assert.equal(await page.locator('#labels button.done').count(), 0);
  await context.close();
});

test('the picture the model sees can be shown large', async () => {
  const { context, page, problems } = await open('');
  await ready(page);
  await draw(page, drawing.strokes);
  await settledOn(page, drawing.category);
  assert.equal(await page.isHidden('#model-big'), true);
  await page.click('#see');
  assert.equal(await page.isVisible('#model-big'), true);
  const { same, inked, side } = await page.evaluate(() => {
    const pixels = (id) => [...document.getElementById(id).getContext('2d').getImageData(0, 0, 28, 28).data];
    const small = pixels('preview');
    const big = pixels('preview-big');
    return {
      same: small.every((value, i) => value === big[i]),
      inked: small.filter((value, i) => i % 4 === 0 && value > 127).length,
      side: document.getElementById('preview-big').getBoundingClientRect().width,
    };
  });
  assert.ok(same, 'the large picture is the small one');
  assert.ok(inked > 20, `${inked} pixels of the drawing in it`);
  assert.ok(side >= 200, `it is ${side} pixels wide`);
  await page.keyboard.press('Escape');
  assert.equal(await page.isHidden('#model-big'), true);
  assert.deepEqual(problems, []);
  await context.close();
});

test('the large picture fits the screen, also a phone held sideways', async () => {
  for (const viewport of [
    { width: 568, height: 320 },
    { width: 844, height: 390 },
    { width: 320, height: 568 },
    { width: 1280, height: 400 },
  ]) {
    const { context, page, problems } = await open('');
    await page.setViewportSize(viewport);
    await ready(page);
    await page.click('#see');
    const at = `at ${viewport.width}x${viewport.height}`;
    const { box, picture, words } = await page.evaluate(() => {
      const rect = (node) => {
        const { top, bottom, left, right, width } = node.getBoundingClientRect();
        return { top, bottom, left, right, width };
      };
      const popover = document.getElementById('model-big');
      return {
        box: rect(popover),
        picture: rect(document.getElementById('preview-big')),
        words: rect(popover.querySelector('p')),
      };
    });
    assert.ok(box.top >= 0 && box.bottom <= viewport.height, `it runs from ${box.top} to ${box.bottom} ${at}`);
    assert.ok(box.left >= 0 && box.right <= viewport.width, `it runs from ${box.left} to ${box.right} ${at}`);
    // All of the picture and of the sentence about it are inside, with nothing to scroll to.
    for (const part of [picture, words]) {
      assert.ok(part.top >= box.top && part.bottom <= box.bottom, `${JSON.stringify(part)} in ${JSON.stringify(box)}`);
      assert.ok(part.width >= 120, `a part of it is ${part.width} wide ${at}`);
    }
    // It leaves little of a small screen to press outside of: a press on it closes it too.
    await page.click('#preview-big');
    assert.equal(await page.isHidden('#model-big'), true);
    assert.deepEqual(problems, []);
    await context.close();
  }
});

test('a browser without popovers has no button that does nothing', async () => {
  const { context, page, problems } = await open('', (context) =>
    context.addInitScript(() => {
      delete HTMLElement.prototype.popover;
    }),
  );
  await ready(page);
  assert.equal(await page.isDisabled('#see'), true);
  assert.equal(await page.getAttribute('#see', 'aria-label'), 'What the model sees');
  assert.deepEqual(problems, []);
  await context.close();
});

test('the pad stays sharp when the screen it is on changes', async () => {
  // A page zoomed on a wide screen: the pad keeps its size on the page, and
  // covers more of the screen's pixels. (The browser tells a zoomed page that
  // its window was resized. This one, told to draw at twice the density, is not
  // told, so the test says it.)
  const { context, page, problems } = await open('');
  await ready(page);
  await draw(page, drawing.strokes);
  const pixels = () =>
    page.evaluate(() => {
      const pad = document.getElementById('pad');
      const data = pad.getContext('2d').getImageData(0, 0, pad.width, pad.height).data;
      let inked = 0;
      for (let i = 3; i < data.length; i += 4) if (data[i] > 127) inked += 1;
      return { width: pad.width, inked, shown: pad.getBoundingClientRect().width, ratio: devicePixelRatio };
    });
  const before = await pixels();
  const session = await context.newCDPSession(page);
  await session.send('Emulation.setDeviceMetricsOverride', {
    width: 1100,
    height: 800,
    deviceScaleFactor: 2,
    mobile: false,
  });
  await page.evaluate(() => window.dispatchEvent(new Event('resize')));
  await page.waitForFunction((width) => document.getElementById('pad').width !== width, before.width);
  const after = await pixels();
  assert.equal(after.ratio, 2);
  assert.equal(after.width, Math.round(after.shown * 2), 'one pixel of the pad for each of the screen');
  // The drawing was drawn again at the new size: about four times the ink, not none of it.
  assert.ok(after.inked > 3 * before.inked, `${before.inked} pixels of ink before, ${after.inked} after`);
  await context.close();
  assert.deepEqual(
    problems.filter((problem) => !problem.includes('willReadFrequently')), // this test's own reading of the pad
    [],
  );
});

test('the buttons under the pad fit it at every size, as names or as icons', async () => {
  for (const viewport of [
    { width: 1280, height: 800 },
    { width: 390, height: 844 },
    { width: 320, height: 568 },
    { width: 568, height: 320 },
  ]) {
    const context = await browser.newContext({ viewport });
    const page = await context.newPage();
    await page.goto(server.url);
    await ready(page);
    const at = `at ${viewport.width}x${viewport.height}`;
    const { room, needed, buttons } = await page.evaluate(() => {
      const controls = document.querySelector('.controls');
      return {
        room: controls.clientWidth,
        needed: controls.scrollWidth,
        buttons: [...controls.querySelectorAll('button')].map((button) => {
          const box = button.getBoundingClientRect();
          return [button.id, Math.round(box.width), Math.round(box.height)];
        }),
      };
    });
    assert.ok(needed <= room, `the controls need ${needed} of ${room} pixels ${at}`);
    for (const [id, width, height] of buttons) {
      assert.ok(width >= 44 && height >= 44, `#${id} is ${width}x${height} ${at}`);
    }
    // Whichever is shown, each button still has its name for a screen reader.
    for (const [id, name] of [
      ['undo', 'Undo'],
      ['redo', 'Redo'],
      ['clear', 'Clear'],
    ]) {
      assert.equal((await page.textContent(`#${id}`)).trim(), name);
      const shown = await page.evaluate((button) => {
        const visible = (node) => node.getBoundingClientRect().width > 2;
        const element = document.getElementById(button);
        return [visible(element.querySelector('.icon')), visible(element.querySelector('.label'))];
      }, id);
      assert.ok(shown[0] !== shown[1], `#${id} shows its icon and its name: ${shown} ${at}`);
    }
    // The challenge's bar fits the pad too, with its longest sentence in it.
    await page.locator('#labels button', { hasText: 'ice cream' }).click();
    const bar = await page.evaluate(() => {
      const task = document.getElementById('task');
      const text = document.getElementById('task-text');
      return { room: task.clientWidth, needed: task.scrollWidth, cut: text.scrollWidth > text.clientWidth };
    });
    assert.ok(bar.needed <= bar.room && !bar.cut, `the challenge's bar ${JSON.stringify(bar)} ${at}`);
    await context.close();
  }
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
  // The examples were never asked for on the first visit, and are there all the same.
  await page.click('#clear');
  await page.click('#example');
  await page.waitForFunction(() => document.getElementById('undo').getAttribute('aria-disabled') === 'false');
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
  assert.equal(await page.isHidden('#bars'), true);
  assert.equal(await page.isHidden('#empty'), true, 'nothing between the pad and the reason');
  const button = await page.locator('#retry').boundingBox();
  assert.ok(button.y + button.height <= 568, `"Try again" ends at ${button.y + button.height}, below the first screen`);

  await page.unroute('**/model/model.json');
  await page.click('#retry');
  await ready(page);
  assert.equal(await page.isHidden('#retry'), true);
  assert.equal(await page.isVisible('#empty'), true);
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
    assert.equal(await page.locator('#labels button', { hasText: longName }).count(), 1, 'the list is the model’s own');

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
    { width: 800, height: 600 },
    { width: 390, height: 844 },
    { width: 320, height: 568 },
  ]) {
    const context = await browser.newContext({ viewport });
    const page = await context.newPage();
    // On a slow connection the page is painted before its script has arrived,
    // and the model takes long enough for the page to say that it is loading.
    await page.route('**/app.js', async (route) => {
      await new Promise((resolve) => setTimeout(resolve, 400));
      await route.continue();
    });
    await page.route(`**/model/${manifest.file}*`, async (route) => {
      await new Promise((resolve) => setTimeout(resolve, 1100));
      await route.continue();
    });
    await page.goto(server.url);
    // To the last thing the page says about itself: that it has been kept for offline use.
    await page.waitForFunction(() => document.getElementById('status').textContent.includes('offline too'), null, {
      timeout: 30_000,
    });
    assert.match(await page.textContent('#status'), /^Ready in \d{4,} ms\./, 'a slow load, with a long number to say');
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
    if (viewport.width >= 780 && viewport.height >= 800) {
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
