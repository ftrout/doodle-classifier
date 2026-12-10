// docs/examples.json: the drawings "Watch an example" puts on the pad. There
// is one for each thing the model knows, and the model must recognize every
// one of them, or the page would show itself getting its own example wrong.

import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';

import { createNet } from '../../docs/net.js';
import { softmax, strokesToInput } from '../../docs/preprocess.js';

const docs = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..', 'docs');
const manifest = JSON.parse(await readFile(path.join(docs, 'model', 'model.json'), 'utf8'));
const examples = JSON.parse(await readFile(path.join(docs, 'examples.json'), 'utf8'));
const weights = await readFile(path.join(docs, 'model', manifest.file));
const net = createNet(manifest, weights.buffer.slice(weights.byteOffset, weights.byteOffset + weights.byteLength));

test('there is one example of each thing, credited to the dataset', () => {
  assert.deepEqual(
    examples.drawings.map(({ category }) => category),
    manifest.labels.filter((name) => name !== manifest.other_label),
    'run `npm run examples` after changing the categories',
  );
  assert.match(examples.source, /quickdraw-dataset/);
  assert.match(examples.license, /CC BY 4\.0/);
});

test('every example is a drawing in dataset coordinates', () => {
  for (const { category, strokes } of examples.drawings) {
    assert.ok(strokes.length > 0, category);
    for (const [xs, ys] of strokes) {
      assert.ok(xs.length > 0 && xs.length === ys.length, category);
      for (const value of [...xs, ...ys]) assert.ok(Number.isInteger(value) && value >= 0 && value <= 255, category);
    }
  }
});

test('the model states every example as what it is', () => {
  for (const { category, strokes } of examples.drawings) {
    const probabilities = softmax(net.run(strokesToInput(strokes)), manifest.temperature);
    const sure = probabilities[manifest.labels.indexOf(category)];
    // 80% is where the headline says "That’s a …!" (docs/phrasing.js).
    assert.ok(sure >= 0.8, `${category}: ${(sure * 100).toFixed(1)}%; run \`npm run examples\` after retraining`);
  }
});
