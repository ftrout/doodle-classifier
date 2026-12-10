// Proves the browser preprocessing matches the training data.
//
// Real Quick, Draw! drawings go through the same JavaScript the demo ships
// (docs/preprocess.js) and the same ONNX model, and the results are compared
// with what Python computed for the official bitmaps (docs/model/parity_fixture.json,
// written by `python -m doodle.export`). The model and its labels are the ones
// named in docs/model/model.json, as on the page.
//
//   npm test
//   DOODLE_MODEL_DIR=build/smoke npm test   # test a different export

import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFile } from 'node:fs/promises';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';

import ort from 'onnxruntime-node';

import {
  bitmapToInput,
  normalizeStrokes,
  rasterize,
  SIDE,
  simplifyStroke,
  softmax,
  strokesToInput,
  topK,
} from '../../docs/preprocess.js';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..');
const modelDir = path.resolve(root, process.env.DOODLE_MODEL_DIR ?? 'docs/model');

// Thresholds. Measured values are printed by each test.
const MAX_MEAN_PIXEL_ERROR = 3.0; // per drawing, out of 255, renderer only
const MAX_MEAN_PIXEL_ERROR_FULL_PATH = 8.0; // per drawing, out of 255, after re-simplifying
const MAX_LOGIT_DIFF_BITMAP_PATH = 1e-3; // JS runtime vs Python runtime, identical input
// CI loosens this for its one-epoch smoke model, whose predictions are often near-ties.
const MIN_TOP1_AGREEMENT_STROKE_PATH = Number(process.env.DOODLE_MIN_STROKE_AGREEMENT ?? 0.95);

const fixture = JSON.parse(await readFile(path.join(modelDir, 'parity_fixture.json'), 'utf8'));
const manifest = JSON.parse(await readFile(path.join(modelDir, 'model.json'), 'utf8'));
const { labels } = manifest;
const session = await ort.InferenceSession.create(path.join(modelDir, manifest.file));
const samples = fixture.samples.map((sample) => ({
  ...sample,
  bitmapBytes: new Uint8Array(Buffer.from(sample.bitmap, 'base64')),
}));

async function predict(input) {
  const tensor = new ort.Tensor('float32', input, [1, 1, SIDE, SIDE]);
  const output = await session.run({ [session.inputNames[0]]: tensor });
  return Array.from(output[session.outputNames[0]].data);
}

const argmax = (values) => topK(values, 1)[0].index;

test('model.json describes the model file beside it', async () => {
  assert.equal(manifest.format, 1);
  const bytes = await readFile(path.join(modelDir, manifest.file));
  assert.equal(createHash('sha256').update(bytes).digest('hex'), manifest.sha256, 'sha256 of the model file');
  assert.equal(bytes.length, manifest.size_bytes);
  assert.ok(manifest.temperature > 0);
  assert.equal(new Set(labels).size, labels.length, 'labels are distinct');
  if (manifest.other_label !== null) assert.ok(labels.includes(manifest.other_label));
  const outputs = await predict(new Float32Array(SIDE * SIDE));
  assert.equal(outputs.length, labels.length, 'one label per model output');
});

test('fixture is usable', () => {
  assert.ok(samples.length >= 100, `need at least 100 drawings, have ${samples.length}`);
  assert.equal(labels.length, samples[0].expected_logits.length);
  for (const sample of samples) assert.equal(sample.bitmapBytes.length, SIDE * SIDE);
});

test('polarity and range: black background is 0, ink reaches 1', () => {
  const input = strokesToInput(samples[0].strokes);
  assert.equal(input.length, SIDE * SIDE);
  let min = Infinity,
    max = -Infinity;
  for (const value of input) {
    min = Math.min(min, value);
    max = Math.max(max, value);
  }
  assert.equal(min, 0);
  assert.equal(max, 1);
  assert.equal(input[0], 0, 'corner pixel must be background');
});

function meanPixelError(rendered, bytes) {
  let error = 0;
  for (let i = 0; i < rendered.length; i++) error += Math.abs(rendered[i] * 255 - bytes[i]);
  return error / rendered.length;
}

test('JS rasterizer reproduces the official dataset bitmaps', (t) => {
  // Dataset strokes are already normalized and simplified, so they go straight
  // to the renderer here. This isolates centering, pen width, padding and scale.
  let total = 0,
    worst = 0;
  for (const sample of samples) {
    const error = meanPixelError(rasterize(sample.strokes), sample.bitmapBytes);
    total += error;
    worst = Math.max(worst, error);
    assert.ok(
      error < MAX_MEAN_PIXEL_ERROR,
      `${sample.category} #${sample.row}: mean pixel error ${error.toFixed(2)}/255`,
    );
  }
  t.diagnostic(`mean pixel error ${(total / samples.length).toFixed(3)}/255, worst drawing ${worst.toFixed(3)}/255`);
});

test('the full drawing path (normalize + simplify + render) stays close to the official bitmaps', (t) => {
  // Here the dataset strokes are simplified a second time, which removes a few
  // more points than a live drawing would lose, so the bound is looser.
  let total = 0,
    worst = 0;
  for (const sample of samples) {
    const error = meanPixelError(strokesToInput(sample.strokes), sample.bitmapBytes);
    total += error;
    worst = Math.max(worst, error);
    assert.ok(
      error < MAX_MEAN_PIXEL_ERROR_FULL_PATH,
      `${sample.category} #${sample.row}: mean pixel error ${error.toFixed(2)}/255`,
    );
  }
  t.diagnostic(`mean pixel error ${(total / samples.length).toFixed(3)}/255, worst drawing ${worst.toFixed(3)}/255`);
});

test('Test A: dataset bitmaps through the JS tensor path match Python', async (t) => {
  let worstDiff = 0;
  for (const sample of samples) {
    const logits = await predict(bitmapToInput(sample.bitmapBytes));
    const diff = Math.max(...logits.map((value, i) => Math.abs(value - sample.expected_logits[i])));
    worstDiff = Math.max(worstDiff, diff);
    assert.equal(argmax(logits), argmax(sample.expected_logits), `${sample.category} #${sample.row}: top-1 differs`);
  }
  assert.ok(worstDiff < MAX_LOGIT_DIFF_BITMAP_PATH, `max logit difference ${worstDiff}`);
  t.diagnostic(`${samples.length} bitmaps, identical top-1, max |logit diff| ${worstDiff.toExponential(2)}`);
});

test('Test B: dataset strokes through the full JS drawing path match Python on the official bitmap', async (t) => {
  let agree = 0,
    worstProbDiff = 0,
    correct = 0;
  const disagreements = [];
  for (const sample of samples) {
    const logits = await predict(strokesToInput(sample.strokes));
    const got = softmax(logits);
    const want = softmax(sample.expected_logits);
    worstProbDiff = Math.max(worstProbDiff, ...got.map((value, i) => Math.abs(value - want[i])));
    if (argmax(logits) === argmax(sample.expected_logits)) agree++;
    else
      disagreements.push(
        `${sample.category} #${sample.row}: js=${labels[argmax(logits)]} python=${labels[argmax(sample.expected_logits)]}`,
      );
    if (argmax(logits) === sample.label) correct++;
  }
  const agreement = agree / samples.length;
  t.diagnostic(
    `${samples.length} drawings: top-1 agreement ${(agreement * 100).toFixed(1)}%, ` +
      `max |probability diff| ${worstProbDiff.toFixed(3)}, ` +
      `${correct} labelled correctly via the JS path`,
  );
  for (const line of disagreements) t.diagnostic(`disagreement: ${line}`);
  assert.ok(agreement >= MIN_TOP1_AGREEMENT_STROKE_PATH, `top-1 agreement ${(agreement * 100).toFixed(1)}%`);
});

test('drawing size and position on the canvas do not change the model input', () => {
  const original = samples[7].strokes;
  const moved = original.map(([xs, ys]) => [xs.map((x) => x * 0.37 + 412.5), ys.map((y) => y * 0.37 + 93.25)]);
  const a = strokesToInput(original);
  const b = strokesToInput(moved);
  let worst = 0;
  for (let i = 0; i < a.length; i++) worst = Math.max(worst, Math.abs(a[i] - b[i]));
  assert.ok(worst <= 1.5 / 255, `max pixel difference ${(worst * 255).toFixed(2)}/255`);
});

test('normalization leaves already-normalized dataset strokes almost untouched', (t) => {
  // The dataset was simplified with the same epsilon and then rounded to
  // integers, so a second pass may drop a few borderline points, but no more.
  let before = 0,
    after = 0;
  for (const sample of samples) {
    const normalized = normalizeStrokes(sample.strokes);
    assert.equal(normalized.length, sample.strokes.length, 'no stroke may disappear');
    for (const [xs] of sample.strokes) before += xs.length;
    for (const [xs] of normalized) after += xs.length;
  }
  const dropped = 1 - after / before;
  t.diagnostic(`re-simplifying drops ${(dropped * 100).toFixed(1)}% of ${before} points`);
  assert.ok(dropped < 0.08, `dropped ${(dropped * 100).toFixed(1)}% of points`);
});

test('simplifyStroke drops points on a straight line and keeps corners', () => {
  const [xs, ys] = simplifyStroke([0, 10, 20, 30, 30, 30], [0, 0.5, 0, 0, 15, 30]);
  assert.deepEqual(xs, [0, 30, 30]);
  assert.deepEqual(ys, [0, 0, 30]);
});

test('degenerate drawings do not break the pipeline', () => {
  const dot = strokesToInput([[[50], [50]]]);
  // The dot sits exactly where the four centre pixels meet, so its ink is shared between them.
  const centre = dot[13 * SIDE + 13] + dot[13 * SIDE + 14] + dot[14 * SIDE + 13] + dot[14 * SIDE + 14];
  const total = dot.reduce((a, b) => a + b, 0);
  assert.ok(centre > 1, `a single dot is rendered at the centre (ink there: ${centre.toFixed(2)})`);
  assert.ok(Math.abs(total - centre) < 0.05, 'and nowhere else');
  assert.ok(dot.every((value) => Number.isFinite(value)));
  const empty = rasterize([]);
  assert.ok(empty.every((value) => value === 0));
});

test('softmax sums to one', () => {
  const total = softmax([1, 2, 3, -4]).reduce((a, b) => a + b, 0);
  assert.ok(Math.abs(total - 1) < 1e-9);
});

test('softmax temperature sharpens or flattens without changing the order', () => {
  const logits = [2, 1, 0];
  const plain = softmax(logits);
  const sharp = softmax(logits, 0.5);
  const flat = softmax(logits, 2);
  for (const p of [plain, sharp, flat]) {
    assert.ok(Math.abs(p.reduce((a, b) => a + b, 0) - 1) < 1e-9);
    assert.ok(p[0] > p[1] && p[1] > p[2]);
  }
  assert.ok(sharp[0] > plain[0] && plain[0] > flat[0]);
  assert.deepEqual(softmax(logits, 1), plain);
});
