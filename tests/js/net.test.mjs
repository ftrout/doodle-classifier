// The forward pass (docs/net.js) against a second, plainer implementation.
//
// preprocess.test.mjs compares net.js with Python on the shipped model. Here
// small random networks are computed twice: by net.js, which is written for
// speed (from the input's side, skipping zeros, four outputs at a time), and
// by the textbook loops below, which are written to be read. The weight file
// is built by hand from the layout doodle/runtime.py documents, so the test
// also pins that layout down.

import assert from 'node:assert/strict';
import test from 'node:test';

import { createNet, MANIFEST_FORMAT, SIDE } from '../../docs/net.js';

/** A repeatable stream of numbers in [0, 1) (mulberry32). */
function random(seed) {
  let state = seed;
  return () => {
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const weightCount = (layer) => (layer.kind === 'conv3x3' ? 9 : 1) * layer.in * layer.out;

/** Random scales, biases and int8 weights for `layers`, as numbers and as the bytes of a weight file. */
function randomModel(layers, seed) {
  const next = random(seed);
  const values = layers.map((layer) => ({
    scale: Array.from({ length: layer.out }, () => Math.fround(0.001 + 0.01 * next())),
    bias: Array.from({ length: layer.out }, () => Math.fround(next() - 0.5)),
    weights: Array.from({ length: weightCount(layer) }, () => Math.floor(next() * 255) - 127),
  }));
  const floats = layers.reduce((sum, layer) => sum + 8 * layer.out, 0);
  const bytes = new ArrayBuffer(floats + layers.reduce((sum, layer) => sum + weightCount(layer), 0));
  const view = new DataView(bytes);
  let at = 0;
  for (const { scale, bias } of values) {
    for (const value of [...scale, ...bias]) {
      view.setFloat32(at, value, true);
      at += 4;
    }
  }
  for (const { weights } of values) {
    for (const value of weights) view.setInt8(at++, value);
  }
  return { values, bytes };
}

/** The same network, computed the obvious way: for every output, the sum over its inputs. */
function reference(layers, values, input) {
  let current = Array.from(input);
  let size = SIDE;
  layers.slice(0, -1).forEach((layer, index) => {
    const { scale, bias, weights } = values[index];
    const output = new Array(size * size * layer.out);
    for (let y = 0; y < size; y++) {
      for (let x = 0; x < size; x++) {
        for (let co = 0; co < layer.out; co++) {
          let sum = bias[co];
          for (let ky = 0; ky < 3; ky++) {
            for (let kx = 0; kx < 3; kx++) {
              const iy = y + ky - 1;
              const ix = x + kx - 1;
              if (iy < 0 || iy >= size || ix < 0 || ix >= size) continue;
              for (let ci = 0; ci < layer.in; ci++) {
                const weight = weights[((ky * 3 + kx) * layer.in + ci) * layer.out + co] * scale[co];
                sum += current[(iy * size + ix) * layer.in + ci] * weight;
              }
            }
          }
          output[(y * size + x) * layer.out + co] = Math.max(0, sum);
        }
      }
    }
    current = output;
    if (layer.pool) {
      const half = size / 2;
      const pooled = new Array(half * half * layer.out);
      for (let y = 0; y < half; y++) {
        for (let x = 0; x < half; x++) {
          for (let ch = 0; ch < layer.out; ch++) {
            const at = (yy, xx) => current[(yy * size + xx) * layer.out + ch];
            pooled[(y * half + x) * layer.out + ch] = Math.max(
              at(2 * y, 2 * x),
              at(2 * y, 2 * x + 1),
              at(2 * y + 1, 2 * x),
              at(2 * y + 1, 2 * x + 1),
            );
          }
        }
      }
      current = pooled;
      size = half;
    }
  });
  const head = layers.at(-1);
  const { scale, bias, weights } = values.at(-1);
  return Array.from({ length: head.out }, (_, out) => {
    let sum = bias[out];
    for (let ch = 0; ch < head.in; ch++) {
      let mean = 0;
      for (let position = 0; position < size * size; position++) mean += current[position * head.in + ch];
      sum += (mean / (size * size)) * weights[ch * head.out + out] * scale[out];
    }
    return sum;
  });
}

const manifestFor = (layers) => ({ format: MANIFEST_FORMAT, layers });

// Shapes chosen to reach every branch: outputs that are and are not a multiple
// of four, pooling at both sizes and none, and the shipped network's own shape.
const SHAPES = {
  'the smallest network': [
    { kind: 'conv3x3', in: 1, out: 1 },
    { kind: 'linear', in: 1, out: 2 },
  ],
  'odd channel counts, pooled twice': [
    { kind: 'conv3x3', in: 1, out: 5, pool: true },
    { kind: 'conv3x3', in: 5, out: 7, pool: true },
    { kind: 'conv3x3', in: 7, out: 6 },
    { kind: 'linear', in: 6, out: 3 },
  ],
  'the shape of the shipped network': [
    { kind: 'conv3x3', in: 1, out: 32, pool: true },
    { kind: 'conv3x3', in: 32, out: 64, pool: true },
    { kind: 'conv3x3', in: 64, out: 256 },
    { kind: 'linear', in: 256, out: 31 },
  ],
};

for (const [name, layers] of Object.entries(SHAPES)) {
  test(`net.js computes what the textbook loops compute: ${name}`, (t) => {
    const { values, bytes } = randomModel(layers, 2);
    const net = createNet(manifestFor(layers), bytes);
    assert.equal(net.outputs, layers.at(-1).out);
    const next = random(11);
    let worst = 0;
    // A drawing-like image (mostly zeros, ink up to the borders), a full one, and an empty one.
    const images = [
      Float32Array.from({ length: SIDE * SIDE }, () => (next() < 0.25 ? Math.round(next() * 255) / 255 : 0)),
      Float32Array.from({ length: SIDE * SIDE }, () => next()),
      new Float32Array(SIDE * SIDE),
    ];
    for (const image of images) {
      const want = reference(layers, values, image);
      // A network whose last convolution never fires returns its biases whatever its weights are, and tests nothing.
      if (image.some((value) => value > 0)) assert.notDeepEqual(want, values.at(-1).bias, 'the test network is dead');
      const got = net.run(image);
      assert.equal(got.length, want.length);
      const size = Math.max(1, ...want.map(Math.abs));
      for (let i = 0; i < want.length; i++) worst = Math.max(worst, Math.abs(got[i] - want[i]) / size);
    }
    // net.js adds in float32 and in another order than the loops above, which add in float64.
    assert.ok(worst < 1e-4, `largest relative difference ${worst}`);
    t.diagnostic(`largest relative difference ${worst.toExponential(2)}`);
  });
}

test('a run does not depend on the run before it', () => {
  const layers = SHAPES['odd channel counts, pooled twice'];
  const { bytes } = randomModel(layers, 3);
  const net = createNet(manifestFor(layers), bytes);
  const next = random(5);
  const a = Float32Array.from({ length: SIDE * SIDE }, () => next());
  const b = Float32Array.from({ length: SIDE * SIDE }, () => (next() < 0.1 ? 1 : 0));
  const first = Array.from(net.run(a));
  net.run(b);
  assert.deepEqual(Array.from(net.run(a)), first);
});

test('a model this code cannot compute is refused, with the reason', () => {
  const layers = SHAPES['odd channel counts, pooled twice'];
  const { bytes } = randomModel(layers, 1);
  const refuses = (manifest, data, pattern) => assert.throws(() => createNet(manifest, data), pattern);

  refuses(
    { ...manifestFor(layers), format: MANIFEST_FORMAT + 1 },
    bytes,
    /not a model description this page understands/,
  );
  refuses(null, bytes, /not a model description/);
  refuses(manifestFor(undefined), bytes, /lists no layers/);
  refuses(manifestFor(layers.slice(-1)), bytes, /lists no layers/);
  refuses(manifestFor(layers), bytes.slice(1), /bytes, but model\.json describes one of/);
  refuses(manifestFor(layers), new ArrayBuffer(bytes.byteLength + 1), /bytes, but model\.json describes one of/);

  const changed = (index, change) =>
    manifestFor(layers.map((layer, i) => (i === index ? { ...layer, ...change } : layer)));
  refuses(changed(1, { kind: 'conv5x5' }), bytes, /layer 2 is not one this page can compute/);
  refuses(changed(3, { kind: 'conv3x3' }), bytes, /layer 4 is not one this page can compute/);
  refuses(changed(0, { out: 0 }), bytes, /layer 1 is not one this page can compute/);
  refuses(changed(0, { out: 1e9 }), bytes, /layer 1 is not one this page can compute/);
  refuses(changed(2, { in: 8 }), bytes, /layer 3 does not fit the layer before it/);
  refuses(changed(0, { in: 3 }), bytes, /layer 1 does not fit/);
  refuses(changed(3, { pool: true }), bytes, /layer 4 cannot be pooled/);
  refuses(changed(2, { pool: true }), bytes, /layer 3 cannot be pooled/); // 7 is odd

  const net = createNet(manifestFor(layers), bytes);
  assert.throws(() => net.run(new Float32Array(10)), /takes 784 values, not 10/);
});
