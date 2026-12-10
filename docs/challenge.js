// The challenge: the page names a thing, and the player has twenty seconds to
// draw it so that the model sees it.
//
// This is the game's rules only: no page, no timers of its own. The page
// tells it what happens and what time it is (tests/js/challenge.test.mjs does
// the same), and shows what it says.
//
//   off ──start──► ready ──first stroke──► running ──► won | lost
//                    ▲                                    │
//                    └──────────── start (next) ──────────┘

export const CHALLENGE_SECONDS = 20;

// The model has seen it once the thing is its top guess at this probability.
// The page hands in the steadied guess (steady.js), so one lucky frame is not
// enough, but the player does not have to stop drawing and wait either.
export const SEEN_AT = 0.5;

/**
 * @param {object} [options]
 * @param {number} [options.seconds] time allowed, counted from the first stroke
 * @param {number} [options.seenAt] probability at which the top guess counts
 */
export function createChallenge({ seconds = CHALLENGE_SECONDS, seenAt = SEEN_AT } = {}) {
  let state = 'off';
  let target = -1;
  let startedAt = 0;
  let took = 0;

  const expired = (now) => now - startedAt >= seconds * 1000;

  return {
    /** 'off', 'ready' (waiting for the first stroke), 'running', 'won' or 'lost' */
    get state() {
      return state;
    },
    /** the label index to draw, -1 when off */
    get target() {
      return target;
    },
    /** how long a won challenge took, in milliseconds */
    get took() {
      return took;
    },

    /** A new challenge: draw label `index`. The clock waits for the first stroke. */
    start(index) {
      state = 'ready';
      target = index;
      took = 0;
    },

    stop() {
      state = 'off';
      target = -1;
    },

    /** The pen touched the pad. */
    penDown(now) {
      if (state !== 'ready') return;
      state = 'running';
      startedAt = now;
    },

    /**
     * The model's guess for the drawing as it is now. Returns 'won' or 'lost'
     * when that ends the challenge, otherwise null.
     */
    guess(now, top, probability) {
      if (state !== 'running') return null;
      // A guess that arrives after the time is up comes too late, even a right one.
      if (expired(now)) {
        state = 'lost';
        return state;
      }
      if (top === target && probability >= seenAt) {
        state = 'won';
        took = now - startedAt;
        return state;
      }
      return null;
    },

    /** The clock. Returns 'lost' when the time has just run out, otherwise null. */
    tick(now) {
      if (state !== 'running' || !expired(now)) return null;
      state = 'lost';
      return state;
    },

    /** Whole seconds left to show, counting down from `seconds` to 0. */
    secondsLeft(now) {
      if (state === 'ready') return seconds;
      if (state !== 'running') return 0;
      return Math.max(0, Math.ceil(seconds - (now - startedAt) / 1000));
    },
  };
}

/**
 * The next thing to draw: one of `candidates` (label indices) that is not in
 * `done`, and not `current` when there is any other. Once everything is done,
 * anything but `current`. `random` is Math.random or a stand-in for it.
 */
export function pickTarget(candidates, done, current = -1, random = Math.random) {
  const others = candidates.filter((index) => index !== current);
  const pool = others.length ? others : candidates;
  const fresh = pool.filter((index) => !done.has(index));
  const from = fresh.length ? fresh : pool;
  return from[Math.min(from.length - 1, Math.floor(random() * from.length))];
}

/** 83 -> "1:23", for the clock. */
export function clockText(seconds) {
  return `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, '0')}`;
}
