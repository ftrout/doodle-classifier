// Doodle Classifier demo: a drawing pad and live guesses from a small neural
// network. The network is computed by this page's own code (net.js, run by
// engine.js); there is no machine-learning runtime to download.

import { CHALLENGE_SECONDS, clockText, createChallenge, pickTarget } from './challenge.js';
import { createEngine } from './engine.js';
import { MANIFEST_FORMAT } from './net.js';
import { headline, request } from './phrasing.js';
import { SIDE, softmax, topK } from './preprocess.js';
import { createSteadyGuess } from './steady.js';

const MANIFEST_URL = 'model/model.json';
const EXAMPLES_URL = 'examples.json';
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
const redoButton = document.getElementById('redo');
const retryButton = document.getElementById('retry');
const exampleButton = document.getElementById('example');
const emptyPanel = document.getElementById('empty');
const emptyNote = document.getElementById('empty-note');
const challengeButton = document.getElementById('challenge');
const task = document.getElementById('task');
const taskText = document.getElementById('task-text');
const taskClock = document.getElementById('task-clock');
const taskNext = document.getElementById('task-next');
const taskStop = document.getElementById('task-stop');

const ctx = pad.getContext('2d');
const previewCtx = preview.getContext('2d');
const previewBigCtx = document.getElementById('preview-big').getContext('2d');

// The model's view opens large in a popover. A browser from before popovers
// (2023 and earlier) has the small picture only, and no button that does nothing.
const modelBig = document.getElementById('model-big');
if ('popover' in HTMLElement.prototype) {
  // It closes on a press anywhere outside it. On a small phone it leaves
  // little outside, so a press on it closes it as well.
  modelBig.addEventListener('click', () => modelBig.hidePopover());
} else {
  const see = document.getElementById('see');
  see.disabled = true;
  see.setAttribute('aria-label', 'What the model sees');
}
const calm = window.matchMedia('(prefers-reduced-motion: reduce)');

// Strokes are stored as fractions of the pad size ([[xs], [ys]] per stroke) so a
// resize or rotation can redraw them. The model input does not depend on the
// coordinate system: preprocess.js normalizes position and scale.
let strokes = [];
let undone = []; // strokes taken back with Undo, for Redo to put back
let wiped = null; // what Clear (or a new challenge) took off the pad, for Undo to bring back: { strokes, raw }
let wipes = 0; // how many times the pad has been wiped (see predict)
let activePointer = null;
let example = null; // the example being drawn on the pad right now, if one is (see watchExample)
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
  if (pad.width === width && pad.height === height) return;
  pad.width = width; // which also wipes the canvas
  pad.height = height;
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
  setAttribute(undoButton, 'aria-disabled', String(empty && !wiped));
  setAttribute(redoButton, 'aria-disabled', String(undone.length === 0));
  setAttribute(clearButton, 'aria-disabled', String(empty));
  showExampleButton();
  dirty = true;
  requestTick();
}

pad.addEventListener('pointerdown', (event) => {
  if (activePointer !== null || (event.pointerType === 'mouse' && event.button !== 0)) return;
  event.preventDefault();
  stopExample();
  undone = []; // a new stroke is a new history
  wiped = null;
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
  penTouched();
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

// Takes everything off the pad. What was there is kept for one Undo: Clear is
// next to Redo, and a thing in the list is one press from a new challenge.
function wipePad() {
  stopExample();
  wiped = strokes.length > 0 ? { strokes, raw } : null;
  strokes = [];
  undone = [];
  activePointer = null;
  // The guess goes with the drawing, now and not a frame later: a challenge
  // that starts here must not be won by what was on the pad before it.
  wipes += 1;
  raw = null;
  redraw();
}

function clearDrawing() {
  if (strokes.length === 0) return;
  wipePad();
  drawingChanged();
  announce('Drawing cleared.', true);
}

function undoStroke() {
  if (activePointer !== null) return;
  if (strokes.length === 0) {
    if (!wiped) return;
    // The drawing comes back. If a challenge took it, and has not begun, that goes too.
    ({ strokes, raw } = wiped); // with the model's guess at it, so that the bars are back at once
    wiped = null;
    if (challenge.state === 'ready') endChallenge();
    redraw();
    drawingChanged();
    announce('Drawing restored.', true);
    return;
  }
  stopExample();
  undone.push(strokes.pop());
  redraw();
  drawingChanged();
  if (strokes.length === 0) announce('Drawing cleared.', true);
}

function redoStroke() {
  if (activePointer !== null || undone.length === 0) return;
  strokes.push(undone.pop());
  redraw();
  drawingChanged();
}

clearButton.addEventListener('click', clearDrawing);
undoButton.addEventListener('click', undoStroke);
redoButton.addEventListener('click', redoStroke);
document.addEventListener('keydown', (event) => {
  const modifier = event.metaKey || event.ctrlKey;
  if (!modifier || event.altKey) return;
  const key = event.key.toLowerCase();
  // Ctrl+Z takes a stroke back; Ctrl+Shift+Z, or Ctrl+Y, puts it back. (⌘Y is
  // left alone: in Safari it opens the history.)
  if (key !== 'z' && !(key === 'y' && !event.shiftKey && !event.metaKey)) return;
  event.preventDefault();
  if (key === 'z' && !event.shiftKey) undoStroke();
  else redoStroke();
});

new ResizeObserver(resizePad).observe(pad);

// A page zoomed where the pad keeps its size, or a window moved to another
// screen, changes how many of the screen's pixels the pad covers without
// resizing it, and the drawing would be scaled up and blurred. Zooming resizes
// the window; a change of screen is seen by the media query.
window.addEventListener('resize', resizePad);

function watchPixelRatio() {
  const now = window.matchMedia(`(resolution: ${window.devicePixelRatio || 1}dppx)`);
  now.addEventListener(
    'change',
    () => {
      resizePad();
      watchPixelRatio();
    },
    { once: true },
  );
}

watchPixelRatio();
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
    barRows.push({ row, label, fill, value, width: '', other: false });
  }
  showBars(null);
}

const chips = new Map(); // label index -> chip

// index.html lists the things the shipped model knows, so that the list is
// there from the first paint. Its chips are used as they are; a model that
// knows other things gets a list of its own.
function buildChips() {
  const drawable = labels.map((name, index) => ({ name, index })).filter(({ index }) => index !== otherIndex);
  let listed = [...labelsList.querySelectorAll('button')];
  const same = listed.length === drawable.length && listed.every((chip, i) => chip.textContent === drawable[i].name);
  if (!same) {
    listed = drawable.map(({ name }) => {
      const chip = document.createElement('button');
      chip.type = 'button';
      chip.textContent = name;
      return chip;
    });
    labelsList.replaceChildren(
      ...listed.map((chip) => {
        const item = document.createElement('li');
        item.append(chip);
        return item;
      }),
    );
  }
  chips.clear();
  drawable.forEach(({ index }, i) => {
    chips.set(index, listed[i]);
  });
  setText(vocabTitle, `It knows ${chips.size} things`);
}

// Pressing a thing is a challenge to draw it.
labelsList.addEventListener('click', (event) => {
  const pressed = event.target.closest('button');
  for (const [index, chip] of chips) {
    if (chip === pressed) startChallenge(index);
  }
});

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
    // "something else" is not one of the things, and is shown apart from them.
    const other = entry !== undefined && entry.index === otherIndex;
    if (row.other !== other) {
      row.other = other;
      row.row.classList.toggle('other', other);
    }
  });
}

// Under the pad are the bars, or, while there is no drawing to guess at, a
// line on what will be there ('empty'). Neither when the model did not load.
let resultsShown = 'empty';

function showResults(what) {
  if (resultsShown === what) return;
  resultsShown = what;
  barsList.hidden = what !== 'bars';
  emptyPanel.hidden = what !== 'empty';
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

// The guess is announced as it settles, which may be the same one many times
// over: those are said once. Something that happened (`event`: the pad was
// cleared, a challenge began) is said every time it happens, and a screen
// reader only speaks text that changed, hence the space.
function announce(text, event = false) {
  if (text === announced && !event) return;
  announced = text;
  announcer.textContent = event && announcer.textContent === text ? `${text}\u00a0` : text;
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
  previewBigCtx.putImageData(previewImage, 0, 0); // the same picture, for the large view
}

async function predict() {
  const drawn = strokes.filter(([xs]) => xs.length > 0);
  if (drawn.length === 0) {
    showModelInput(null);
    raw = null;
    return;
  }
  const started = performance.now();
  const wipesBefore = wipes;
  const { input, logits } = await engine.predict(drawn);
  if (wipesBefore !== wipes) return; // the pad was wiped while the model looked: this is not its drawing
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
    showResults('empty');
    highlightChip(null);
    showHeadline('Draw something…', '', '');
    return false;
  }
  // An example being drawn counts as a pen on the pad: no guess is stated before it is done.
  const view = steady.update(raw, now, activePointer !== null || example !== null);
  showBars(topK(view.probabilities, TOP_K));
  showResults('bars');
  highlightChip(view.top);
  const outcome = challenge.guess(performance.now(), view.top, view.probabilities[view.top]);
  if (outcome) challengeEnded(outcome);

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

// -------------------------------------------------------------- challenge ---

// The page names a thing and gives twenty seconds to draw it so that the
// model sees it. The rules are in challenge.js; this shows what they say.
const challenge = createChallenge();
const drawn = new Set(); // the things drawn in a challenge, by label index
let clock = null; // moves the clock while a challenge runs
let targetChip = null;
const EMPTY_NOTE = emptyNote.textContent;

function showChallenge() {
  const { state, target } = challenge;
  const on = state !== 'off';
  const over = state === 'won' || state === 'lost';
  const asked = on ? request(labels[target]) : '';
  task.hidden = !on;
  task.classList.toggle('won', state === 'won');
  taskClock.hidden = over;
  taskNext.hidden = !over;
  if (state === 'won') setText(taskText, `Got it in ${(challenge.took / 1000).toFixed(1)} s`);
  else if (state === 'lost') setText(taskText, 'Time’s up');
  else setText(taskText, asked);
  if (on && !over) setText(taskClock, clockText(challenge.secondsLeft(performance.now())));

  const chip = on ? (chips.get(target) ?? null) : null;
  if (chip !== targetChip) {
    targetChip?.classList.remove('target');
    chip?.classList.add('target');
    targetChip = chip;
  }
  // Where the bars will be, while the pad is empty: before the first stroke,
  // or after everything was cleared with the clock running.
  let note = EMPTY_NOTE;
  if (state === 'ready') note = `${asked}. You have ${CHALLENGE_SECONDS} seconds, from your first stroke.`;
  else if (state === 'running') note = `${asked}. The clock is running.`;
  setText(emptyNote, note);
  challengeButton.hidden = on;
  setAttribute(challengeButton, 'aria-disabled', String(!engine)); // nothing to challenge with yet
  showExampleButton();
}

function stopClock() {
  clearInterval(clock);
  clock = null;
}

// "Challenge me" and "Next" are gone once pressed, and so is the button that
// ends a challenge. A keyboard's focus would go with them, back to the top of
// the page; it is handed to a button that is still there.
function moveFocus(had, from, to) {
  if (from.includes(had)) to?.focus({ preventScroll: true });
}

function startChallenge(index) {
  if (!engine || !chips.has(index)) return;
  const focused = document.activeElement; // before it is hidden
  stopClock();
  wipePad();
  challenge.start(index);
  showChallenge();
  moveFocus(focused, [challengeButton, taskNext], taskStop);
  drawingChanged();
  announce(`${request(labels[index])}. You have ${CHALLENGE_SECONDS} seconds, from your first stroke.`, true);
  // A thing picked from the list, further down a phone's page, leaves the pad out of sight.
  const box = pad.getBoundingClientRect();
  if (box.top < 0 || box.bottom > window.innerHeight) {
    pad.scrollIntoView({ block: 'center', behavior: calm.matches ? 'auto' : 'smooth' });
  }
}

function nextChallenge() {
  startChallenge(pickTarget([...chips.keys()], drawn, challenge.target));
}

function endChallenge() {
  const asked = chips.get(challenge.target);
  const focused = document.activeElement;
  stopClock();
  challenge.stop();
  showChallenge();
  // "Challenge me" is back if the pad is empty; the thing that was asked for is always there.
  moveFocus(focused, [taskStop, taskNext], strokes.length === 0 ? challengeButton : asked);
}

// The clock starts with the first stroke.
function penTouched() {
  if (challenge.state !== 'ready') return;
  challenge.penDown(performance.now());
  clock = setInterval(() => {
    const now = performance.now();
    if (challenge.tick(now)) challengeEnded('lost');
    else setText(taskClock, clockText(challenge.secondsLeft(now)));
  }, 200);
  showChallenge();
}

function challengeEnded(outcome) {
  stopClock();
  const { target } = challenge;
  const name = labels[target];
  if (outcome === 'won') {
    drawn.add(target);
    chips.get(target)?.classList.add('done');
    announce(`Got it! The model saw ${name} in ${(challenge.took / 1000).toFixed(1)} seconds.`, true);
  } else {
    announce(`Time’s up. The model did not see ${name}.`, true);
  }
  showChallenge();
}

challengeButton.addEventListener('click', nextChallenge);
taskNext.addEventListener('click', nextChallenge);
taskStop.addEventListener('click', endChallenge);

// ---------------------------------------------------------------- example ---

// "Watch an example" draws one of the things on the pad, stroke by stroke, as
// a hand would, and the model guesses along. It shows what the page does to
// someone who has not drawn yet, or cannot. The drawings are real ones from
// the dataset (examples.json, written by tools/examples.mjs).
let examples = null; // the drawings, once they have been asked for
let lastExample = '';
const EXAMPLE_MARGIN = 0.15; // of the pad, around the drawing

function showExampleButton() {
  exampleButton.hidden = !engine || strokes.length > 0 || example !== null || challenge.state !== 'off';
}

function stopExample() {
  if (!example) return;
  cancelAnimationFrame(example.frame);
  example = null; // what has been drawn so far stays, as strokes like any other
}

async function watchExample() {
  if (example || strokes.length > 0) return;
  try {
    examples ??= (await (await fetchOk(EXAMPLES_URL)).json()).drawings.filter(({ category }) =>
      chips.has(labels.indexOf(category)),
    );
  } catch (error) {
    console.warn('The examples could not be loaded:', error);
    examples = null;
    // Said where a failed guess is said, and taken back by the next guess (see predict).
    status.textContent = 'The example didn’t load. Try again when you are online.';
    status.classList.add('error');
    return;
  }
  // The answer may have taken a while: the pad may be in use by now.
  if (example || strokes.length > 0 || challenge.state !== 'off' || examples.length === 0) return;
  const others = examples.filter(({ category }) => category !== lastExample);
  const picked = (others.length ? others : examples)[Math.floor(Math.random() * (others.length || examples.length))];
  lastExample = picked.category;
  playExample(picked.strokes);
}

// Dataset strokes ([[xs], [ys]] in a 0..255 square) as points on the pad, the drawing centred.
function examplePaths(drawing) {
  let width = 0;
  let height = 0;
  for (const [xs, ys] of drawing) {
    width = Math.max(width, ...xs);
    height = Math.max(height, ...ys);
  }
  const scale = (1 - 2 * EXAMPLE_MARGIN) / 255;
  const left = EXAMPLE_MARGIN + ((255 - width) * scale) / 2;
  const top = EXAMPLE_MARGIN + ((255 - height) * scale) / 2;
  return drawing.map(([xs, ys]) => xs.map((x, i) => [left + x * scale, top + ys[i] * scale]));
}

const distance = ([ax, ay], [bx, by]) => Math.hypot(bx - ax, by - ay);

// The strokes as they are once the pen has travelled `travelled` along `paths`.
function drawnSoFar(paths, travelled) {
  const partial = [];
  let left = travelled;
  for (const path of paths) {
    const xs = [path[0][0]];
    const ys = [path[0][1]];
    partial.push([xs, ys]);
    for (let i = 1; i < path.length; i++) {
      const step = distance(path[i - 1], path[i]);
      if (step > left) {
        // The pen is part of the way along this line.
        const part = left / step;
        xs.push(path[i - 1][0] + (path[i][0] - path[i - 1][0]) * part);
        ys.push(path[i - 1][1] + (path[i][1] - path[i - 1][1]) * part);
        return partial;
      }
      left -= step;
      xs.push(path[i][0]);
      ys.push(path[i][1]);
    }
  }
  return partial;
}

function playExample(drawing) {
  const paths = examplePaths(drawing);
  let length = 0;
  for (const path of paths) for (let i = 1; i < path.length; i++) length += distance(path[i - 1], path[i]);
  // Longer for a drawing of many strokes, never long; at once for someone who asked for less motion.
  const duration = calm.matches ? 0 : Math.min(3200, 1000 + 220 * paths.length);
  const started = performance.now();
  undone = [];
  wiped = null;
  example = { frame: 0 };
  const step = () => {
    const done = duration === 0 ? 1 : Math.min(1, (performance.now() - started) / duration);
    strokes = drawnSoFar(paths, done * length);
    if (done === 1) {
      example = null;
      predictAfter = 0; // the finished drawing is classified at once
    } else {
      example.frame = requestAnimationFrame(step);
    }
    redraw();
    drawingChanged();
  };
  step();
}

exampleButton.addEventListener('click', watchExample);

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
  showResults('empty');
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
    // One line on the narrowest phone, also after a slow download ("Ready in
    // 12345 ms"): the list below must not move when this appears.
    readyMessage = `Ready in ${took} ms. Runs on your device.`;
    status.textContent = readyMessage;
    dirty = strokes.length > 0; // classify anything drawn while loading
    showChallenge(); // the challenge and the example can be offered now
    requestTick();
    keepForOffline();
  } catch (error) {
    console.error(error);
    sayHeadline('The model didn’t load.');
    status.textContent = error.message;
    status.classList.add('error');
    // What is under the pad makes way for the reason and the button, which on
    // a small phone would otherwise be below the first screen.
    showResults('none');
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
// The examples are added because the page only asks for them when someone
// wants to watch one, which may be the first time without a network.
async function keepForOffline() {
  if (!('serviceWorker' in navigator)) return;
  try {
    await navigator.serviceWorker.register('sw.js');
    const registration = await navigator.serviceWorker.ready;
    const loaded = performance.getEntriesByType('resource').map((entry) => entry.name);
    const worker = new URL('worker.js', import.meta.url).href;
    const examplesFile = new URL(EXAMPLES_URL, location.href).href;
    const urls = [...new Set([location.href.split('#')[0], worker, examplesFile, ...loaded])].filter((url) =>
      url.startsWith(location.origin),
    );
    const kept = new Promise((resolve) => {
      const channel = new MessageChannel();
      channel.port1.onmessage = (event) => resolve(event.data);
      registration.active.postMessage({ type: 'keep', urls }, [channel.port2]);
    });
    if ((await kept)?.ok && !status.classList.contains('error')) {
      // Shorter than what it replaces, so that it cannot take a line more.
      readyMessage = readyMessage.replace('Runs on your device.', 'Works offline too.');
      status.textContent = readyMessage;
    }
  } catch (error) {
    console.warn('Offline use is not available:', error);
  }
}

start();
