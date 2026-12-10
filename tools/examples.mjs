// Writes docs/examples.json: one drawing of each thing the model knows, for
// the page's "Watch an example".
//
//     node tools/examples.mjs
//
// The drawings are picked from the parity fixture (real Quick, Draw! drawings,
// docs/model/parity_fixture.json): for each category, the one the shipped
// model is surest of. Run it again after retraining or rebuilding the fixture;
// tests/js/examples.test.mjs fails while the file and the model disagree.

import { readFile, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { createNet } from '../docs/net.js';
import { softmax, strokesToInput } from '../docs/preprocess.js';

const docs = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', 'docs');
const manifest = JSON.parse(await readFile(path.join(docs, 'model', 'model.json'), 'utf8'));
const fixture = JSON.parse(await readFile(path.join(docs, 'model', 'parity_fixture.json'), 'utf8'));
const weights = await readFile(path.join(docs, 'model', manifest.file));
const net = createNet(manifest, weights.buffer.slice(weights.byteOffset, weights.byteOffset + weights.byteLength));

const drawings = [];
for (const [label, category] of manifest.labels.entries()) {
  if (category === manifest.other_label) continue;
  let best = null;
  for (const sample of fixture.samples) {
    if (sample.category !== category) continue;
    const sure = softmax(net.run(strokesToInput(sample.strokes)), manifest.temperature)[label];
    if (best === null || sure > best.sure) best = { sure, strokes: sample.strokes };
  }
  if (best === null) throw new Error(`the fixture has no drawing of "${category}"`);
  console.log(`${category.padEnd(12)} ${(best.sure * 100).toFixed(1)}%  ${best.strokes.length} strokes`);
  drawings.push({ category, strokes: best.strokes });
}

const file = path.join(docs, 'examples.json');
const text = `${JSON.stringify({
  description: 'One drawing of each thing the model knows, for "Watch an example". Written by tools/examples.mjs.',
  source: fixture.source,
  license: fixture.license,
  // Strokes as in the dataset: [[x0, x1, ...], [y0, y1, ...]] per stroke, in a 0..255 square.
  drawings,
})}\n`;
await writeFile(file, text);
console.log(`${path.relative(process.cwd(), file)}: ${drawings.length} drawings, ${text.length} bytes`);
