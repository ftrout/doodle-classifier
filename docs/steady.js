// Steadies the live guess so it does not flicker while a drawing is in progress.
//
// The model is run on every frame, and a half-finished drawing often looks like
// something else for a moment (the first wheel of a bicycle is a perfect moon).
// Two things calm that down:
//
//   1. the probabilities are smoothed over time (an exponential moving average),
//      so one odd frame cannot swing the bars;
//   2. the guess only counts as "settled" once the pen has been lifted for a
//      moment and the top label has stopped changing. The page uses tentative
//      wording until then.
//
// This is display logic only: the model's own output is not altered, and the
// smoothed values converge on it as soon as the drawing stops changing.

const CONVERGED = 0.002;

/**
 * @param {object} [options]
 * @param {number} [options.halfLifeMs] time for the smoothed values to move halfway to a new prediction
 * @param {number} [options.pauseMs] how long the pen must be up before a guess is settled
 * @param {number} [options.holdMs] how long the top label must be unchanged before a guess is settled
 */
export function createSteadyGuess({ halfLifeMs = 180, pauseMs = 800, holdMs = 250 } = {}) {
  let smoothed = null;
  let lastTime = 0;
  let top = -1;
  let topSince = 0;
  let penUpSince = null;

  function reset() {
    smoothed = null;
    top = -1;
    penUpSince = null;
  }

  /**
   * @param {ArrayLike<number>} raw the model's probabilities for the drawing as it is now
   * @param {number} now a monotonic time in milliseconds
   * @param {boolean} penDown whether a stroke is being drawn right now
   * @returns {{probabilities: Float32Array, top: number, settled: boolean, idle: boolean}}
   *   `idle` is true when calling again without a new prediction would change nothing.
   */
  function update(raw, now, penDown) {
    let converged = true;
    if (smoothed === null || smoothed.length !== raw.length) {
      smoothed = Float32Array.from(raw);
      top = -1;
      penUpSince = null;
    } else {
      const elapsed = Math.max(0, now - lastTime);
      const keep = halfLifeMs > 0 ? 0.5 ** (elapsed / halfLifeMs) : 0;
      let furthest = 0;
      for (let i = 0; i < raw.length; i++) {
        smoothed[i] = raw[i] + (smoothed[i] - raw[i]) * keep;
        furthest = Math.max(furthest, Math.abs(smoothed[i] - raw[i]));
      }
      converged = furthest < CONVERGED;
      if (converged) smoothed.set(raw);
    }
    lastTime = now;

    let best = 0;
    for (let i = 1; i < raw.length; i++) if (smoothed[i] > smoothed[best]) best = i;
    if (best !== top) {
      top = best;
      topSince = now;
    }

    if (penDown) penUpSince = null;
    else if (penUpSince === null) penUpSince = now;

    const settled = penUpSince !== null && now - penUpSince >= pauseMs && now - topSince >= holdMs;
    return { probabilities: smoothed, top, settled, idle: converged && (settled || penDown) };
  }

  return { reset, update };
}
