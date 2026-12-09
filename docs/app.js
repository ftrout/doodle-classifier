// Doodle Classifier demo: drawing pad + live inference with ONNX Runtime Web.
// `ort` is the global from the ONNX Runtime Web script tag in index.html.

import { headline } from './phrasing.js';
import { SIDE, softmax, strokesToInput, topK } from './preprocess.js';
import { createSteadyGuess } from './steady.js';

const MODEL_URL = 'model/doodle.onnx';
const LABELS_URL = 'model/labels.json';
const INFO_URL = 'model/model_info.json';
const TOP_K = 5;

// Start the small downloads straight away; they do not need the runtime.
const loadStarted = performance.now();
const modelBytes = fetchOk(MODEL_URL).then((response) => response.arrayBuffer());
const labelsJson = fetchOk(LABELS_URL).then((response) => response.json());
const infoJson = fetchOk(INFO_URL).then((response) => response.json());
// Rejections are reported from start(); this stops an "unhandled" warning first.
for (const download of [modelBytes, labelsJson, infoJson]) download.catch(() => {});

async function fetchOk(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`could not load ${url} (HTTP ${response.status})`);
  return response;
}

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

const ctx = pad.getContext('2d');
const previewCtx = preview.getContext('2d');

// Strokes are stored as fractions of the pad size ([[xs], [ys]] per stroke) so a
// resize or rotation can redraw them. The model input does not depend on the
// coordinate system: preprocess.js normalizes position and scale.
let strokes = [];
let activePointer = null;
let session = null;
let labels = [];
let otherIndex = -1; // the model's "something else" output, if it has one
let temperature = 1; // divides the logits so the percentages shown are calibrated
let dirty = false; // the drawing changed since the last prediction
let busy = false; // a prediction is in flight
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
function addPoint(event, rect) {
  const x = (event.clientX - rect.left) / rect.width;
  const y = (event.clientY - rect.top) / rect.height;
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

function buildChips() {
  labels.forEach((name, index) => {
    if (index === otherIndex) return; // not a thing to draw
    const chip = document.createElement('li');
    chip.textContent = name;
    chips.set(index, chip);
  });
  labelsList.replaceChildren(...chips.values());
  // The heading in index.html says 30; a retrained model may know more or fewer.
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
  if (!guessBuilt) {
    guess.replaceChildren(guessBefore, guessName, guessAfter);
    guessBuilt = true;
  }
  if (guessBefore.data !== before) guessBefore.data = before;
  setText(guessName, name);
  if (guessAfter.data !== after) guessAfter.data = after;
}

let announced = '';

function announce(text) {
  if (text === announced) return;
  announced = text;
  announcer.textContent = text;
}

const previewImage = previewCtx.createImageData(SIDE, SIDE); // reused for every frame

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
  const input = strokesToInput(drawn);
  showModelInput(input);
  const feeds = { [session.inputNames[0]]: new ort.Tensor('float32', input, [1, 1, SIDE, SIDE]) };
  const output = await session.run(feeds);
  raw = softmax(output[session.outputNames[0]].data, temperature);
  // A failed frame says so below the bars; once inference works again, stop saying it.
  if (status.classList.contains('error')) {
    status.classList.remove('error');
    status.textContent = readyMessage;
  }
}

// Draws the current guess. Returns true while it is still changing on its own
// (bars easing towards the model output, or a guess waiting to settle).
function render(now) {
  if (!session) return false;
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
  const { before, after, named = true } = headline(name, view.probabilities[view.top], {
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
  if (dirty && !busy && session) {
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
  if (render(now) || (dirty && session)) requestTick();
}

// ------------------------------------------------------------------ start ---

async function start() {
  buildBars();
  showModelInput(null);
  // Drawing works while the model loads; say when the wait is the big download.
  const slow = setTimeout(() => {
    guess.textContent = 'Loading the model…';
    status.textContent = 'Downloading the runtime (first visit only)…';
  }, 1000);
  try {
    if (typeof ort === 'undefined') throw new Error('ONNX Runtime Web did not load');
    // GitHub Pages cannot send the cross-origin isolation headers that WASM
    // threads need, and this model is tiny, so run single-threaded.
    ort.env.wasm.numThreads = 1;
    // Fetch the runtime's .wasm from the folder its script came from (vendor/onnxruntime-web/).
    ort.env.wasm.wasmPaths = new URL('.', document.getElementById('ort-runtime').src).href;

    labels = await labelsJson;
    const info = await infoJson;
    temperature = info.temperature ?? 1;
    otherIndex = info.other_label ? labels.indexOf(info.other_label) : -1;
    session = await ort.InferenceSession.create(new Uint8Array(await modelBytes), {
      executionProviders: ['wasm'],
      graphOptimizationLevel: 'all',
    });
    buildChips();
    readyMessage = `Model ready in ${Math.round(performance.now() - loadStarted)} ms. Runs on your device.`;
    status.textContent = readyMessage;
    dirty = strokes.length > 0; // classify anything drawn while loading
    requestTick();
  } catch (error) {
    console.error(error);
    guess.textContent = 'The model could not be loaded.';
    status.textContent = error.message;
    status.classList.add('error');
  } finally {
    clearTimeout(slow);
    loading.hidden = true;
  }
}

start();
