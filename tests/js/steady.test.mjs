// The guess shown while drawing: smoothing, and when a guess counts as settled.

import assert from 'node:assert/strict';
import test from 'node:test';

import { createSteadyGuess } from '../../docs/steady.js';

const A = [0.9, 0.1, 0];
const B = [0.1, 0.9, 0];
const options = { halfLifeMs: 100, pauseMs: 600, holdMs: 250 };

test('the first prediction is shown as it is', () => {
  const steady = createSteadyGuess(options);
  const view = steady.update(A, 0, true);
  assert.deepEqual([...view.probabilities].map((v) => +v.toFixed(3)), A);
  assert.equal(view.top, 0);
});

test('a new prediction is approached gradually, half the distance per half-life', () => {
  const steady = createSteadyGuess(options);
  steady.update(A, 0, true);
  const view = steady.update(B, 100, true);
  assert.ok(Math.abs(view.probabilities[0] - 0.5) < 1e-6, `expected 0.5, got ${view.probabilities[0]}`);
  assert.ok(Math.abs(view.probabilities[1] - 0.5) < 1e-6);
});

test('a single odd frame does not change the top guess', () => {
  const steady = createSteadyGuess(options);
  steady.update(A, 0, true);
  const blip = steady.update(B, 16, true);
  assert.equal(blip.top, 0);
  const back = steady.update(A, 32, true);
  assert.equal(back.top, 0);
});

test('the smoothed values converge on the model output exactly', () => {
  const steady = createSteadyGuess(options);
  steady.update(A, 0, false);
  let view;
  for (let now = 16; now <= 3000; now += 16) view = steady.update(B, now, false);
  assert.deepEqual([...view.probabilities].map((v) => +v.toFixed(6)), B);
  assert.equal(view.top, 1);
  assert.equal(view.idle, true);
});

test('a guess is never settled while the pen is down', () => {
  const steady = createSteadyGuess(options);
  let view;
  for (let now = 0; now <= 5000; now += 16) view = steady.update(A, now, true);
  assert.equal(view.settled, false);
  assert.equal(view.idle, true, 'nothing more will change until the drawing does');
});

test('a guess settles once the pen has been up for the pause', () => {
  const steady = createSteadyGuess(options);
  steady.update(A, 0, true);
  assert.equal(steady.update(A, 1000, false).settled, false, 'pen just lifted');
  const waiting = steady.update(A, 1500, false);
  assert.equal(waiting.settled, false);
  assert.equal(waiting.idle, false, 'the page must keep ticking until the guess settles');
  const done = steady.update(A, 1600, false);
  assert.equal(done.settled, true);
  assert.equal(done.idle, true);
});

test('putting the pen back down unsettles the guess', () => {
  const steady = createSteadyGuess(options);
  steady.update(A, 0, false);
  assert.equal(steady.update(A, 700, false).settled, true);
  assert.equal(steady.update(A, 716, true).settled, false);
  assert.equal(steady.update(A, 800, false).settled, false, 'a short lift between strokes is not a pause');
});

test('a guess does not settle while the top label has only just changed', () => {
  const steady = createSteadyGuess(options);
  steady.update(A, 0, false);
  steady.update(A, 1000, false);
  // The drawing changes with the pen up (undo): the label flips at about 1100 ms.
  let view;
  for (let now = 1016; now <= 1200; now += 16) view = steady.update(B, now, false);
  assert.equal(view.top, 1);
  assert.equal(view.settled, false);
  for (let now = 1216; now <= 1500; now += 16) view = steady.update(B, now, false);
  assert.equal(view.settled, true);
});

test('reset forgets the previous drawing', () => {
  const steady = createSteadyGuess(options);
  steady.update(A, 0, false);
  steady.update(A, 1000, false);
  steady.reset();
  const view = steady.update(B, 1016, true);
  assert.deepEqual([...view.probabilities].map((v) => +v.toFixed(3)), B);
  assert.equal(view.settled, false);
});
