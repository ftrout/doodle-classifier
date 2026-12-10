// The network's forward pass, in plain JavaScript.
//
// The page needs no machine-learning runtime: the model is a few 3x3
// convolutions, a global average and one linear layer, and this file computes
// them directly from the weights `python -m doodle.export` writes. The same
// code runs in Node for the tests. doodle/runtime.py is the reference it is
// tested against, and documents the weight file's layout.
//
// Weights are stored as int8 with one float32 scale per output channel, and
// turned back into float32 when the model is loaded; the arithmetic is
// ordinary float32.

export const MANIFEST_FORMAT = 2;
export const SIDE = 28;

const CONV = 'conv3x3';
const LINEAR = 'linear';
const count = (value) => Number.isInteger(value) && value > 0 && value <= 4096;

/** Number of weights of a layer: [ky, kx, in, out] for a convolution, [in, out] for the linear layer. */
const weightCount = (layer) => (layer.kind === CONV ? 9 : 1) * layer.in * layer.out;

/** Throws unless `layers` is a network this file can compute: convolutions that fit together, then one linear layer. */
function checkLayers(layers) {
  if (!Array.isArray(layers) || layers.length < 2) throw new Error('model.json lists no layers');
  let channels = 1;
  let side = SIDE;
  layers.forEach((layer, index) => {
    const last = index === layers.length - 1;
    if (layer?.kind !== (last ? LINEAR : CONV) || !count(layer.in) || !count(layer.out)) {
      throw new Error(`model.json: layer ${index + 1} is not one this page can compute`);
    }
    if (layer.in !== channels) throw new Error(`model.json: layer ${index + 1} does not fit the layer before it`);
    if (layer.pool) {
      if (last || side % 2) throw new Error(`model.json: layer ${index + 1} cannot be pooled`);
      side /= 2;
    }
    channels = layer.out;
  });
}

/**
 * 3x3 convolution (stride 1, zero padding 1) followed by ReLU.
 * `input` is [size, size, cin], `output` [size, size, cout], both row-major with the channel last.
 *
 * Written from the input's side: each input value is added, times nine rows
 * of weights, to the nine output positions it reaches. A value of zero is
 * skipped altogether, and a doodle is mostly zeros: the black background at
 * first, and after each ReLU every feature that did not fire.
 */
function convRelu(input, size, cin, weights, bias, cout, output) {
  for (let position = 0; position < size * size; position++) output.set(bias, position * cout);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const from = (y * size + x) * cin;
      for (let ci = 0; ci < cin; ci++) {
        const value = input[from + ci];
        if (value === 0) continue;
        for (let ky = 0; ky < 3; ky++) {
          const oy = y + 1 - ky; // the output row whose tap ky lies on input row y
          if (oy < 0 || oy >= size) continue;
          for (let kx = 0; kx < 3; kx++) {
            const ox = x + 1 - kx;
            if (ox < 0 || ox >= size) continue;
            const w = ((ky * 3 + kx) * cin + ci) * cout;
            const to = (oy * size + ox) * cout;
            // Nearly all of the time is spent here; four at a time is about a third faster.
            let co = 0;
            for (; co + 4 <= cout; co += 4) {
              output[to + co] += value * weights[w + co];
              output[to + co + 1] += value * weights[w + co + 1];
              output[to + co + 2] += value * weights[w + co + 2];
              output[to + co + 3] += value * weights[w + co + 3];
            }
            for (; co < cout; co++) output[to + co] += value * weights[w + co];
          }
        }
      }
    }
  }
  for (let i = 0; i < output.length; i++) if (output[i] < 0) output[i] = 0;
}

/** 2x2 max-pooling of [size, size, channels] into [size / 2, size / 2, channels]. */
function maxPool(input, size, channels, output) {
  const half = size / 2;
  for (let y = 0; y < half; y++) {
    for (let x = 0; x < half; x++) {
      const a = (2 * y * size + 2 * x) * channels;
      const b = a + channels;
      const c = a + size * channels;
      const d = c + channels;
      const to = (y * half + x) * channels;
      for (let ch = 0; ch < channels; ch++) {
        output[to + ch] = Math.max(input[a + ch], input[b + ch], input[c + ch], input[d + ch]);
      }
    }
  }
}

/**
 * Builds the network from its manifest (model.json) and weight file.
 * Returns `{ outputs, run }`, where `run(input)` takes the Float32Array of
 * SIDE x SIDE values that strokesToInput() makes and returns the logits.
 * The returned array is reused by the next call.
 * Throws if the manifest and the file do not describe a network this code computes.
 */
export function createNet(manifest, bytes) {
  if (manifest?.format !== MANIFEST_FORMAT)
    throw new Error('model.json is not a model description this page understands');
  const layers = manifest.layers;
  checkLayers(layers);
  const floats = layers.reduce((sum, layer) => sum + 8 * layer.out, 0);
  const expected = layers.reduce((sum, layer) => sum + weightCount(layer), floats);
  if (bytes.byteLength !== expected) {
    throw new Error(`the model file is ${bytes.byteLength} bytes, but model.json describes one of ${expected}`);
  }

  // For every layer a scale and a bias per output (float32, little-endian), then every layer's int8 weights.
  const view = new DataView(bytes);
  const int8 = new Int8Array(bytes);
  let floatAt = 0;
  let weightAt = floats;
  const steps = layers.map((layer) => {
    const scale = new Float32Array(layer.out);
    const bias = new Float32Array(layer.out);
    for (const values of [scale, bias]) {
      for (let i = 0; i < layer.out; i++, floatAt += 4) values[i] = view.getFloat32(floatAt, true);
    }
    const weights = new Float32Array(weightCount(layer));
    for (let i = 0; i < weights.length; i++) weights[i] = int8[weightAt + i] * scale[i % layer.out];
    weightAt += weights.length;
    return { ...layer, weights, bias };
  });

  // Every buffer the forward pass writes to, made once.
  let side = SIDE;
  for (const step of steps.slice(0, -1)) {
    step.size = side;
    step.activations = new Float32Array(side * side * step.out);
    if (step.pool) {
      side /= 2;
      step.pooled = new Float32Array(side * side * step.out);
    }
  }
  const head = steps[steps.length - 1];
  const features = new Float32Array(head.in);
  const logits = new Float32Array(head.out);

  function run(input) {
    if (input.length !== SIDE * SIDE) throw new Error(`the network takes ${SIDE * SIDE} values, not ${input.length}`);
    let current = input;
    let size = SIDE;
    for (const step of steps.slice(0, -1)) {
      convRelu(current, step.size, step.in, step.weights, step.bias, step.out, step.activations);
      current = step.activations;
      if (step.pool) {
        maxPool(current, step.size, step.out, step.pooled);
        current = step.pooled;
        size = step.size / 2;
      } else {
        size = step.size;
      }
    }
    // Global average of each feature, then the linear layer.
    features.fill(0);
    const positions = size * size;
    for (let position = 0; position < positions; position++) {
      for (let ch = 0; ch < head.in; ch++) features[ch] += current[position * head.in + ch];
    }
    logits.set(head.bias);
    for (let ch = 0; ch < head.in; ch++) {
      const value = features[ch] / positions;
      if (value === 0) continue;
      const w = ch * head.out;
      for (let out = 0; out < head.out; out++) logits[out] += value * head.weights[w + out];
    }
    return logits;
  }

  return { outputs: head.out, run };
}
