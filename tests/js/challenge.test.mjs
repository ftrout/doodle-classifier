// The rules of the challenge (docs/challenge.js): twenty seconds, counted from
// the first stroke, to draw the named thing so that the model sees it.

import assert from 'node:assert/strict';
import test from 'node:test';

import { CHALLENGE_SECONDS, clockText, createChallenge, pickTarget, SEEN_AT } from '../../docs/challenge.js';

const CAT = 0;
const FISH = 1;

test('the clock waits for the first stroke', () => {
  const challenge = createChallenge();
  assert.equal(challenge.state, 'off');
  assert.equal(challenge.target, -1);
  challenge.start(CAT);
  assert.equal(challenge.state, 'ready');
  assert.equal(challenge.target, CAT);
  assert.equal(challenge.secondsLeft(1_000_000), CHALLENGE_SECONDS, 'however long the player looks at it');
  assert.equal(challenge.tick(1_000_000), null);
  assert.equal(challenge.guess(1_000_000, CAT, 1), null, 'nothing is judged before a stroke');

  challenge.penDown(5000);
  assert.equal(challenge.state, 'running');
  challenge.penDown(9000); // a second stroke does not restart it
  assert.equal(challenge.secondsLeft(5000), 20);
  assert.equal(challenge.secondsLeft(5001), 20);
  assert.equal(challenge.secondsLeft(6000), 19);
  assert.equal(challenge.secondsLeft(24_999), 1);
  assert.equal(challenge.secondsLeft(25_000), 0);
});

test('it is won when the thing is the top guess and sure enough', () => {
  const challenge = createChallenge();
  challenge.start(CAT);
  challenge.penDown(0);
  assert.equal(challenge.guess(1000, FISH, 0.99), null, 'another thing, however sure');
  assert.equal(challenge.guess(2000, CAT, SEEN_AT - 0.01), null, 'the thing, but not sure enough');
  assert.equal(challenge.state, 'running');
  assert.equal(challenge.guess(7300, CAT, SEEN_AT), 'won');
  assert.equal(challenge.state, 'won');
  assert.equal(challenge.took, 7300);
  // It stays won, whatever is drawn afterwards and however long the page stays open.
  assert.equal(challenge.guess(8000, FISH, 0.99), null);
  assert.equal(challenge.tick(60_000), null);
  assert.equal(challenge.state, 'won');
  assert.equal(challenge.secondsLeft(60_000), 0);
});

test('it is lost when the time runs out, and a right guess after that comes too late', () => {
  const byClock = createChallenge();
  byClock.start(CAT);
  byClock.penDown(100);
  assert.equal(byClock.tick(20_099), null);
  assert.equal(byClock.tick(20_100), 'lost');
  assert.equal(byClock.tick(20_300), null, 'said once');
  assert.equal(byClock.state, 'lost');

  const byGuess = createChallenge();
  byGuess.start(CAT);
  byGuess.penDown(0);
  assert.equal(byGuess.guess(20_000, CAT, 1), 'lost');
  assert.equal(byGuess.state, 'lost');
});

test('a challenge can be stopped, and another started after any ending', () => {
  const challenge = createChallenge({ seconds: 5, seenAt: 0.9 });
  challenge.start(CAT);
  challenge.penDown(0);
  assert.equal(challenge.guess(1000, CAT, 0.8), null, 'the options are used');
  assert.equal(challenge.tick(5000), 'lost');
  challenge.start(FISH);
  assert.equal(challenge.state, 'ready');
  assert.equal(challenge.target, FISH);
  challenge.penDown(10_000);
  assert.equal(challenge.guess(11_000, FISH, 0.95), 'won');
  assert.equal(challenge.took, 1000);
  challenge.stop();
  assert.equal(challenge.state, 'off');
  assert.equal(challenge.target, -1);
  challenge.penDown(12_000);
  assert.equal(challenge.state, 'off', 'drawing does not start one');
});

test('the next thing is one not drawn yet, and not the same again', () => {
  const things = [3, 5, 8, 13];
  const first = () => 0;
  const last = () => 0.999999;
  assert.equal(pickTarget(things, new Set(), -1, first), 3);
  assert.equal(pickTarget(things, new Set(), -1, last), 13);
  assert.equal(pickTarget(things, new Set(), 3, first), 5, 'not the current one');
  assert.equal(pickTarget(things, new Set([5, 8]), 3, first), 13, 'nor one already drawn');
  assert.equal(pickTarget(things, new Set(things), 13, last), 8, 'everything is drawn: anything but the current one');
  assert.equal(pickTarget([7], new Set([7]), 7, first), 7, 'a list of one');
  assert.equal(
    pickTarget(things, new Set(), -1, () => 1),
    13,
    'a random number of exactly 1 is still in range',
  );
  // Every thing comes up, and only things do.
  const seen = new Set();
  for (let i = 0; i < 400; i++) seen.add(pickTarget(things, new Set(), -1, () => i / 400));
  assert.deepEqual(
    [...seen].sort((a, b) => a - b),
    things,
  );
});

test('the clock reads minutes and seconds', () => {
  assert.equal(clockText(20), '0:20');
  assert.equal(clockText(9), '0:09');
  assert.equal(clockText(0), '0:00');
  assert.equal(clockText(83), '1:23');
});
