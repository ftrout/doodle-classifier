// Doodle Classifier demo: a drawing pad and live guesses from a small neural
// network. The network is computed by this page's own code (net.js, run by
// engine.js); there is no machine-learning runtime to download.

import { createEngine } from './engine.js';
import { MANIFEST_FORMAT } from './net.js';
import { headline } from './phrasing.js';
import { SIDE, softmax, topK } from './preprocess.js';
import { createSteadyGuess } from './steady.js';

const MANIFEST_URL = 'model/model.json';
const TOP_K = 5;

async function fetchOk(url, cache = 'default') {
  const response = await fetch(url, { cache });
  if (!response.ok) throw new Error(`could not load ${url} (HTTP ${response.status})`);
  return response;
}

async function sha256Hex(buffer) {
  const digest = await crypto.subtle.digest('SHA-256', buffer);
  return Array.from(new Uint8Array(digest), (byte) => byte.toString(16).padStart(2, '0')).join('');
}

// model.json is the one description of the model: its labels, its temperature,
// and the name and SHA-256 of the model file. The file is checked against that
// hash, so a copy of one that a cache has kept can never be combined with a
// newer copy of the other. If they do not match, both are fetched again past
// every cache, once.
async function downloadModel() {
  for (const attempt of ['no-cache', 'reload']) {
    const manifest = await (await fetchOk(MANIFEST_URL, attempt)).json();
    if (
      manifest.format !== MANIFEST_FORMAT ||
      !Array.isArray(manifest.labels) ||
      !/^[\w.-]+$/.test(manifest.file) ||
      !/^[0-9a-f]{64}$/.test(manifest.sha256)
    ) {
      throw new Error(`${MANIFEST_URL} is not a model description this page understands`);
    }
    // The hash in the address makes every cache treat a new model as a new file.
    const url = `model/${manifest.file}?v=${manifest.sha256.slice(0, 16)}`;
    const bytes = await (await fetchOk(url, attempt === 'reload' ? 'reload' : 'default')).arrayBuffer();
    // crypto.subtle only exists on https and localhost; elsewhere the check cannot be made.
    if (!globalThis.crypto?.subtle || (await sha256Hex(bytes)) === manifest.sha256) return { manifest, bytes };
  }
  throw new Error('the model file does not match its description (model.json)');
}

// Start the downloads straight away.
let loadStarted = performance.now();
let modelDownload = downloadModel();
// A rejection is reported from start(); this stops an "unhandled" warning first.
modelDownload.catch(() => {});

const pad = document.getElementById('pad');
const hint = document.getElementById('hint');
const preview = document.getElementById('preview');
const guess = document.getElementById('guess');
const announcer = document.getElementById('announce');
const loading = document.getElementById('loading');
const status = document.getElementById('status');
const barsList = document.getElementById('bars');
const labelsList = document.getElementById('labels');
const vocabTitle = document.getElementById('vocab-title');
const clearButton = document.getElementById('clear');
const undoButton = document.getElementById('undo');
const retryButton = document.getElementById('retry');

const ctx = pad.getContext('2d');
const previewCtx = preview.getContext('2d');

// Strokes are stored as fractions of the pad size ([[xs], [ys]] per stroke) so a
// resize or rotation can redraw them. The model input does not depend on the
// coordinate system: preprocess.js normalizes position and scale.
let strokes = [];
let activePointer = null;
let engine = null; // runs the model, once it has loaded (engine.js)
let labels = [];
let otherIndex = -1; // the model's "something else" output, if it has one
let temperature = 1; // divides the logits so the percentages shown are calibrated
let dirty = false; // the drawing changed since the last prediction
let busy = false; // a prediction is in flight
let predictAfter = 0; // no new prediction before this time (see tick)
let raw = null; // the model's probabilities for the current drawing, null when it is empty
let readyMessage = ''; // the status line once the model has loaded
const steady = createSteadyGuess();

// ---------------------------------------------------------------- drawing ---

// Read once and again when the colour scheme changes, not on every pen move:
// getComputedStyle can force the browser to recalculate styles.
let ink = '';

function readInkColor() {
  // Empty until the stylesheet has applied; applyPen() then tries again.
  ink = getComputedStyle(document.documentElement).getPropertyValue('--ink').trim();
}

function resizePad() {
  const rect = pad.getBoundingClientRect();
  const ratio = window.devicePixelRatio || 1;
  const width = Math.max(1, Math.round(rect.width * ratio));
  const height = Math.max(1, Math.round(rect.height * ratio));
  if (pad.width !== width || pad.height !== height) {
    pad.width = width;
    pad.height = height;
  }
  redraw();
}

function applyPen() {
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  ctx.lineWidth = Math.max(2, pad.width * 0.022);
  if (!ink) readInkColor();
  ctx.strokeStyle = ink || '#1f2430';
  ctx.fillStyle = ctx.strokeStyle;
}

function drawStroke([xs, ys], from = 0) {
  if (xs.length === 1) {
    ctx.beginPath();
    ctx.arc(xs[0] * pad.width, ys[0] * pad.height, ctx.lineWidth / 2, 0, Math.PI * 2);
    ctx.fill();
    return;
  }
  ctx.beginPath();
  ctx.moveTo(xs[from] * pad.width, ys[from] * pad.height);
  for (let i = from + 1; i < xs.length; i++) ctx.lineTo(xs[i] * pad.width, ys[i] * pad.height);
  ctx.stroke();
}

function redraw() {
  ctx.clearRect(0, 0, pad.width, pad.height);
  applyPen();
  for (const stroke of strokes) drawStroke(stroke);
}

// `rect` is the pad's on-screen box, read once per pointer event rather than per point.
// A pen that leaves the pad draws along its edge. A point out there would not
// be seen, yet the model would be shown it, with the rest of the drawing shrunk
// to make room for it.
function addPoint(event, rect) {
  const x = Math.min(1, Math.max(0, (event.clientX - rect.left) / rect.width));
  const y = Math.min(1, Math.max(0, (event.clientY - rect.top) / rect.height));
  const [xs, ys] = strokes[strokes.length - 1];
  const last = xs.length - 1;
  if (last >= 0 && xs[last] === x && ys[last] === y) return;
  xs.push(x);
  ys.push(y);
}

// Called whenever the set of strokes changes.
function drawingChanged() {
  const empty = strokes.length === 0;
  hint.classList.toggle('hidden', !empty);
  // aria-disabled rather than disabled: a disabled button would drop keyboard focus.
  setAttribute(undoButton, 'aria-disabled', String(empty));
  setAttribute(clearButton, 'aria-disabled', String(empty));
  dirty = true;
  requestTick();
}

pad.addEventListener('pointerdown', (event) => {
  if (activePointer !== null || (event.pointerType === 'mouse' && event.button !== 0)) return;
  event.preventDefault();
  activePointer = event.pointerId;
  try {
    pad.setPointerCapture(event.pointerId); // keep receiving moves if the finger leaves the pad
  } catch {
    // Capture is a nicety; drawing still works without it.
  }
  strokes.push([[], []]);
  addPoint(event, pad.getBoundingClientRect());
  applyPen();
  drawStroke(strokes[strokes.length - 1]);
  drawingChanged();
});

pad.addEventListener('pointermove', (event) => {
  if (event.pointerId !== activePointer) return;
  event.preventDefault();
  const stroke = strokes[strokes.length - 1];
  const from = Math.max(0, stroke[0].length - 1);
  // Coalesced events give the full-resolution pen path between frames.
  const events = event.getCoalescedEvents?.() ?? [];
  const rect = pad.getBoundingClientRect();
  for (const e of events.length ? events : [event]) addPoint(e, rect);
  if (stroke[0].length - 1 > from) {
    applyPen();
    drawStroke(stroke, from);
    drawingChanged();
  }
});

function endStroke(event) {
  if (event.pointerId !== activePointer) return;
  if (event.type === 'pointerup') {
    const stroke = strokes[strokes.length - 1];
    const from = Math.max(0, stroke[0].length - 1);
    addPoint(event, pad.getBoundingClientRect());
    if (stroke[0].length - 1 > from) {
      applyPen();
      drawStroke(stroke, from);
    }
  }
  activePointer = null;
  if (pad.hasPointerCapture(event.pointerId)) pad.releasePointerCapture(event.pointerId);
  predictAfter = 0; // the finished stroke is classified at once, however busy the page was
  drawingChanged();
}

pad.addEventListener('pointerup', endStroke);
pad.addEventListener('pointercancel', endStroke);
pad.addEventListener('contextmenu', (event) => event.preventDefault());

function clearDrawing() {
  if (strokes.length === 0) return;
  strokes = [];
  activePointer = null;
  redraw();
  drawingChanged();
  announce('Drawing cleared.');
}

function undoStroke() {
  if (activePointer !== null || strokes.length === 0) return;
  strokes.pop();
  redraw();
  drawingChanged();
  if (strokes.length === 0) announce('Drawing cleared.');
}

clearButton.addEventListener('click', clearDrawing);
undoButton.addEventListener('click', undoStroke);
document.addEventListener('keydown', (event) => {
  const modifier = event.metaKey || event.ctrlKey;
  if (modifier && !event.shiftKey && !event.altKey && event.key.toLowerCase() === 'z') {
    event.preventDefault();
    undoStroke();
  }
});

new ResizeObserver(resizePad).observe(pad);
window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => {
  readInkColor();
  redraw();
});

// ------------------------------------------------------------ predictions ---

// The DOM is only written when a value actually changes: predictions arrive on
// every frame while drawing, and most frames change nothing visible.
function setText(node, text) {
  if (node.textContent !== text) node.textContent = text;
}

function setAttribute(node, name, value) {
  if (node.getAttribute(name) !== value) node.setAttribute(name, value);
}

const barRows = [];

function buildBars() {
  for (let i = 0; i < TOP_K; i++) {
    const row = document.createElement('li');
    row.className = 'bar-row';
    const label = document.createElement('span');
    label.className = 'bar-label';
    const track = document.createElement('span');
    track.className = 'bar-track';
    const fill = document.createElement('span');
    fill.className = 'bar-fill';
    track.append(fill);
    const value = document.createElement('span');
    value.className = 'bar-value';
    row.append(label, track, value);
    barsList.append(row);
    barRows.push({ label, fill, value, width: '' });
  }
  showBars(null);
}

const chips = new Map(); // label index -> chip

// index.html lists the things the shipped model knows, so that the list is
// there from the first paint. Its chips are used as they are; a model that
// knows other things gets a list of its own.
function buildChips() {
  const drawable = labels.map((name, index) => ({ name, index })).filter(({ index }) => index !== otherIndex);
  const listed = [...labelsList.children];
  const same = listed.length === drawable.length && listed.every((chip, i) => chip.textContent === drawable[i].name);
  if (!same) {
    labelsList.replaceChildren(
      ...drawable.map(({ name }) => {
        const chip = document.createElement('li');
        chip.textContent = name;
        return chip;
      }),
    );
  }
  chips.clear();
  drawable.forEach(({ index }, i) => {
    chips.set(index, labelsList.children[i]);
  });
  setText(vocabTitle, `It knows ${chips.size} things`);
}

function showBars(top) {
  barRows.forEach((row, i) => {
    const entry = top?.[i];
    // Whole percents: the CSS transition supplies the in-between motion.
    const width = entry ? `${Math.round(entry.value * 100)}%` : '0%';
    setText(row.label, entry ? labels[entry.index] : '—');
    setText(row.value, entry ? width : '');
    if (row.width !== width) {
      row.width = width;
      row.fill.style.width = width;
    }
  });
}

let highlighted = null;

function highlightChip(index) {
  const chip = chips.get(index) ?? null;
  if (chip === highlighted) return;
  highlighted?.classList.remove('top');
  chip?.classList.add('top');
  highlighted = chip;
}

// The headline is three fixed nodes ("That’s a " + <strong>cat</strong> + "!").
const guessBefore = document.createTextNode('');
const guessName = document.createElement('strong');
const guessAfter = document.createTextNode('');
let guessBuilt = false;

function showHeadline(before, name, after) {
  const changed =
    !guessBuilt || guessBefore.data !== before || guessName.textContent !== name || guessAfter.data !== after;
  if (!changed) return;
  if (!guessBuilt) {
    guess.replaceChildren(guessBefore, guessName, guessAfter);
    guessBuilt = true;
  }
  if (guessBefore.data !== before) guessBefore.data = before;
  setText(guessName, name);
  if (guessAfter.data !== after) guessAfter.data = after;
  fitHeadline();
}

// A headline that is not a guess ("Loading the model…").
function sayHeadline(text) {
  guess.textContent = text;
  guessBuilt = false;
  fitHeadline();
}

// The headline is one line, so that the pad below it stays where it is. A
// sentence too long for that line (a narrow column, a wide font, a model
// retrained on "The Great Wall of China") is set smaller until it fits, and
// only past this point cut off.
const SMALLEST_HEADLINE = 0.6;
let headlineFit = 1;

function fitHeadline() {
  if (headlineFit !== 1) guess.style.removeProperty('--fit'); // measured at full size
  headlineFit = 1;
  const room = guess.clientWidth;
  const needed = guess.scrollWidth;
  if (needed <= room) return;
  // Both are whole pixels; the 1% keeps the rounding from costing a last letter.
  headlineFit = Math.max(SMALLEST_HEADLINE, (0.99 * room) / needed);
  guess.style.setProperty('--fit', headlineFit.toFixed(3));
}

new ResizeObserver(fitHeadline).observe(guess);

let announced = '';

function announce(text) {
  if (text === announced) return;
  announced = text;
  announcer.textContent = text;
}

const previewImage = previewCtx.createImageData(SIDE, SIDE); // reused for every frame
const SLOW_PREDICTION_MS = 4; // a quarter of a frame at 60 Hz, for a prediction made on the page itself

function showModelInput(input) {
  const pixels = previewImage.data;
  for (let i = 0; i < SIDE * SIDE; i++) {
    const v = input ? Math.round(input[i] * 255) : 0;
    pixels[i * 4] = v;
    pixels[i * 4 + 1] = v;
    pixels[i * 4 + 2] = v;
    pixels[i * 4 + 3] = 255;
  }
  previewCtx.putImageData(previewImage, 0, 0);
}

async function predict() {
  const drawn = strokes.filter(([xs]) => xs.length > 0);
  if (drawn.length === 0) {
    showModelInput(null);
    raw = null;
    return;
  }
  const started = performance.now();
  const { input, logits } = await engine.predict(drawn);
  showModelInput(input);
  raw = softmax(logits, temperature);
  // In a worker a prediction takes nothing from the pen, and the next one
  // starts as soon as this one is back. Without a worker it is made right
  // here, between two pen moves, so one that took long is followed by a pause
  // three times as long: most of each frame is then left to the pen.
  const cost = performance.now() - started;
  predictAfter = !engine.worker && cost > SLOW_PREDICTION_MS ? performance.now() + 3 * cost : 0;
  // A failed frame says so below the bars; once inference works again, stop saying it.
  if (status.classList.contains('error')) {
    status.classList.remove('error');
    status.textContent = readyMessage;
  }
}

// Draws the current guess. Returns true while it is still changing on its own
// (bars easing towards the model output, or a guess waiting to settle).
function render(now) {
  if (!engine) return false;
  if (raw === null) {
    steady.reset();
    showBars(null);
    highlightChip(null);
    showHeadline('Draw something…', '', '');
    return false;
  }
  const view = steady.update(raw, now, activePointer !== null);
  showBars(topK(view.probabilities, TOP_K));
  highlightChip(view.top);

  const name = labels[view.top];
  const {
    before,
    after,
    named = true,
  } = headline(name, view.probabilities[view.top], {
    settled: view.settled,
    unknown: view.top === otherIndex,
  });
  showHeadline(before, named ? name : '', after);
  if (view.settled) announce(`${before}${named ? name : ''}${after}`);
  return !view.idle;
}

// Frames are only requested while there is something to do, so an idle page
// costs nothing.
let frameQueued = false;

function requestTick() {
  if (frameQueued) return;
  frameQueued = true;
  requestAnimationFrame(tick);
}

function tick(now) {
  frameQueued = false;
  if (dirty && !busy && engine && performance.now() >= predictAfter) {
    dirty = false;
    busy = true;
    predict()
      .catch((error) => {
        console.error(error);
        status.textContent = `Prediction failed: ${error.message}`;
        status.classList.add('error');
      })
      .finally(() => {
        busy = false;
        requestTick();
      });
  }
  // While the model is still loading there is nothing to run yet; start() ticks again.
  if (render(now) || (dirty && engine)) requestTick();
}

// ------------------------------------------------------------------ start ---

let barsBuilt = false;

async function start() {
  if (!barsBuilt) {
    buildBars();
    barsBuilt = true;
  }
  showModelInput(null);
  loading.hidden = false;
  retryButton.hidden = true;
  barsList.hidden = false;
  status.classList.remove('error');
  // Drawing works while the model loads; say so when the download is a slow one.
  const slow = setTimeout(() => {
    sayHeadline('Loading the model…');
    status.textContent = 'Downloading the model…';
  }, 1000);
  try {
    const { manifest, bytes } = await modelDownload;
    const loaded = await createEngine(manifest, bytes);
    // A model with a different number of outputs than there are labels would
    // put the wrong name on every guess.
    if (loaded.outputs !== manifest.labels.length) {
      loaded.close();
      throw new Error(`the model has ${loaded.outputs} outputs but model.json names ${manifest.labels.length}`);
    }
    engine = loaded;
    labels = manifest.labels;
    temperature = manifest.temperature > 0 ? manifest.temperature : 1;
    otherIndex = manifest.other_label ? labels.indexOf(manifest.other_label) : -1;
    buildChips();
    const took = Math.round(performance.now() - loadStarted);
    readyMessage = `Model ready in ${took} ms. Runs on your device.`;
    status.textContent = readyMessage;
    dirty = strokes.length > 0; // classify anything drawn while loading
    requestTick();
    keepForOffline();
  } catch (error) {
    console.error(error);
    sayHeadline('The model didn’t load.');
    status.textContent = error.message;
    status.classList.add('error');
    // The empty bars make way for the reason and the button, which on a small
    // phone would otherwise be below the first screen.
    barsList.hidden = true;
    retryButton.hidden = false;
  } finally {
    clearTimeout(slow);
    loading.hidden = true;
  }
}

retryButton.addEventListener('click', () => {
  sayHeadline('Loading the model…');
  loadStarted = performance.now();
  modelDownload = downloadModel();
  modelDownload.catch(() => {});
  start();
});

// ---------------------------------------------------------------- offline ---

// sw.js keeps a copy of the page and the model, so that a later visit needs no
// network at all. On a first visit the service worker starts after everything
// has been fetched, so it is told what this page loaded and takes those files
// from the browser's cache. worker.js is added in case the browser's list
// leaves a worker's script out; what the worker imports, this page imports too.
async function keepForOffline() {
  if (!('serviceWorker' in navigator)) return;
  try {
    await navigator.serviceWorker.register('sw.js');
    const registration = await navigator.serviceWorker.ready;
    const loaded = performance.getEntriesByType('resource').map((entry) => entry.name);
    const worker = new URL('worker.js', import.meta.url).href;
    const urls = [...new Set([location.href.split('#')[0], worker, ...loaded])].filter((url) =>
      url.startsWith(location.origin),
    );
    const kept = new Promise((resolve) => {
      const channel = new MessageChannel();
      channel.port1.onmessage = (event) => resolve(event.data);
      registration.active.postMessage({ type: 'keep', urls }, [channel.port2]);
    });
    if ((await kept)?.ok && !status.classList.contains('error')) {
      // Kept short: the status is one line on a phone, and the layout counts on that.
      readyMessage = readyMessage.replace('Model ready', 'Ready').replace('device.', 'device, offline too.');
      status.textContent = readyMessage;
    }
  } catch (error) {
    console.warn('Offline use is not available:', error);
  }
}

start();
