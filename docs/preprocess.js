// Turns pen strokes into the 28x28 image the model was trained on.
//
// This is a port of the renderer Google used to produce the Quick, Draw! bitmaps
// (googlecreativelab/quickdraw-dataset, issue #19): a drawing is aligned to the
// top-left, scaled so its longest side is 255, simplified, centered in a 256 box,
// and stroked with a 16-unit round pen on a 304-unit square that is then scaled
// to 28x28. Ink is white (1.0) on black (0.0).
//
// Everything here is plain arithmetic on arrays: no canvas, no DOM. The same file
// runs in the browser and in the Node test suite, so the tests exercise exactly
// the code the demo ships.
//
// Stroke format (same as the dataset): [[x0, x1, ...], [y0, y1, ...]] per stroke.

export const SIDE = 28;

const ORIGINAL_SIDE = 256;
const LINE_DIAMETER = 16;
const PADDING = 16;
const TOTAL_PADDING = PADDING * 2 + LINE_DIAMETER; // 48
const CANVAS_UNITS = ORIGINAL_SIDE + TOTAL_PADDING; // 304
const SUPERSAMPLE = 4;
const SIMPLIFY_EPSILON = 2.0;

/** Ramer–Douglas–Peucker simplification of one stroke. */
export function simplifyStroke(xs, ys, epsilon = SIMPLIFY_EPSILON) {
  const n = xs.length;
  if (n <= 2) return [xs.slice(), ys.slice()];

  const keep = new Uint8Array(n);
  keep[0] = 1;
  keep[n - 1] = 1;
  const stack = [[0, n - 1]];
  while (stack.length) {
    const [first, last] = stack.pop();
    const ax = xs[first],
      ay = ys[first];
    const dx = xs[last] - ax,
      dy = ys[last] - ay;
    const lengthSq = dx * dx + dy * dy;
    let worst = -1;
    let worstDistSq = epsilon * epsilon;
    for (let i = first + 1; i < last; i++) {
      const px = xs[i] - ax,
        py = ys[i] - ay;
      let distSq;
      if (lengthSq === 0) {
        distSq = px * px + py * py;
      } else {
        const cross = px * dy - py * dx;
        distSq = (cross * cross) / lengthSq;
      }
      if (distSq > worstDistSq) {
        worstDistSq = distSq;
        worst = i;
      }
    }
    if (worst !== -1) {
      keep[worst] = 1;
      stack.push([first, worst], [worst, last]);
    }
  }

  const outX = [],
    outY = [];
  for (let i = 0; i < n; i++) {
    if (keep[i]) {
      outX.push(xs[i]);
      outY.push(ys[i]);
    }
  }
  return [outX, outY];
}

/**
 * Align to the top-left, scale the longest side to 255 and simplify, the same
 * normalization the dataset's "simplified" drawings went through.
 */
export function normalizeStrokes(strokes) {
  let minX = Infinity,
    minY = Infinity,
    maxX = -Infinity,
    maxY = -Infinity;
  for (const [xs, ys] of strokes) {
    for (let i = 0; i < xs.length; i++) {
      if (xs[i] < minX) minX = xs[i];
      if (xs[i] > maxX) maxX = xs[i];
      if (ys[i] < minY) minY = ys[i];
      if (ys[i] > maxY) maxY = ys[i];
    }
  }
  const extent = Math.max(maxX - minX, maxY - minY);
  const scale = extent > 0 ? 255 / extent : 1;
  return strokes
    .filter(([xs]) => xs.length > 0)
    .map(([xs, ys]) =>
      simplifyStroke(
        xs.map((x) => (x - minX) * scale),
        ys.map((y) => (y - minY) * scale),
      ),
    );
}

/** Render normalized strokes to a Float32Array(784), row-major, values in 0..1. */
export function rasterize(strokes) {
  let maxX = 0,
    maxY = 0;
  for (const [xs, ys] of strokes) {
    for (let i = 0; i < xs.length; i++) {
      if (xs[i] > maxX) maxX = xs[i];
      if (ys[i] > maxY) maxY = ys[i];
    }
  }
  const offsetX = (ORIGINAL_SIDE - maxX) / 2 + TOTAL_PADDING / 2;
  const offsetY = (ORIGINAL_SIDE - maxY) / 2 + TOTAL_PADDING / 2;

  const grid = SIDE * SUPERSAMPLE;
  const unit = CANVAS_UNITS / grid; // canvas units per sub-sample
  const radius = LINE_DIAMETER / 2;
  const reach = radius + unit; // beyond this distance a sub-sample gets no ink
  const nearestSq = new Float32Array(grid * grid).fill(Infinity);

  const stampSegment = (ax, ay, bx, by) => {
    const dx = bx - ax,
      dy = by - ay;
    const lengthSq = dx * dx + dy * dy;
    const col0 = Math.max(0, Math.floor((Math.min(ax, bx) - reach) / unit));
    const col1 = Math.min(grid - 1, Math.ceil((Math.max(ax, bx) + reach) / unit));
    const row0 = Math.max(0, Math.floor((Math.min(ay, by) - reach) / unit));
    const row1 = Math.min(grid - 1, Math.ceil((Math.max(ay, by) + reach) / unit));
    for (let row = row0; row <= row1; row++) {
      const py = (row + 0.5) * unit;
      for (let col = col0; col <= col1; col++) {
        const px = (col + 0.5) * unit;
        let t = lengthSq === 0 ? 0 : ((px - ax) * dx + (py - ay) * dy) / lengthSq;
        if (t < 0) t = 0;
        else if (t > 1) t = 1;
        const ex = px - (ax + t * dx),
          ey = py - (ay + t * dy);
        const distSq = ex * ex + ey * ey;
        const index = row * grid + col;
        if (distSq < nearestSq[index]) nearestSq[index] = distSq;
      }
    }
  };

  for (const [xs, ys] of strokes) {
    if (xs.length === 1) {
      stampSegment(xs[0] + offsetX, ys[0] + offsetY, xs[0] + offsetX, ys[0] + offsetY);
    }
    for (let i = 0; i + 1 < xs.length; i++) {
      stampSegment(xs[i] + offsetX, ys[i] + offsetY, xs[i + 1] + offsetX, ys[i + 1] + offsetY);
    }
  }

  // Antialiased pen edge, then a box filter down to 28x28. Values are snapped to
  // 1/255 steps because the training data is 8-bit.
  const image = new Float32Array(SIDE * SIDE);
  const samples = SUPERSAMPLE * SUPERSAMPLE;
  for (let row = 0; row < SIDE; row++) {
    for (let col = 0; col < SIDE; col++) {
      let sum = 0;
      for (let sy = 0; sy < SUPERSAMPLE; sy++) {
        const base = (row * SUPERSAMPLE + sy) * grid + col * SUPERSAMPLE;
        for (let sx = 0; sx < SUPERSAMPLE; sx++) {
          const distSq = nearestSq[base + sx];
          if (distSq === Infinity) continue;
          const coverage = (radius - Math.sqrt(distSq)) / unit + 0.5;
          sum += Math.min(1, Math.max(0, coverage));
        }
      }
      image[row * SIDE + col] = Math.round((sum / samples) * 255) / 255;
    }
  }
  return image;
}

/** Raw pen strokes (any coordinate system) -> model input, Float32Array(784) in 0..1. */
export function strokesToInput(strokes) {
  return rasterize(normalizeStrokes(strokes));
}

/** A dataset bitmap (784 bytes, ink = 255) -> model input, Float32Array(784) in 0..1. */
export function bitmapToInput(bytes) {
  const image = new Float32Array(bytes.length);
  for (let i = 0; i < bytes.length; i++) image[i] = bytes[i] / 255;
  return image;
}

export function softmax(logits, temperature = 1) {
  let max = -Infinity;
  for (const value of logits) if (value > max) max = value;
  const exps = Array.from(logits, (value) => Math.exp((value - max) / temperature));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((value) => value / sum);
}

/** Indices of the k largest values, best first. */
export function topK(values, k) {
  return Array.from(values, (value, index) => [value, index])
    .sort((a, b) => b[0] - a[0])
    .slice(0, k)
    .map(([value, index]) => ({ index, value }));
}
