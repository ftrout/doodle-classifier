// What does a visitor experience? Replays real, timestamped Quick, Draw!
// drawings through the page's own code (docs/preprocess.js, steady.js,
// phrasing.js) and the shipped model, and reports:
//
//   - accuracy on finished drawings, upright and tilted / stretched / mirrored;
//   - how the headline behaves while each drawing is being made, at the speed
//     it was really drawn: how often it states a wrong answer as fact, and how
//     many times its text changes.
//
//     python -m doodle.fetch_timed     # once: 50 timed drawings per class
//     node tools/probe.mjs             # writes reports/probe.json
//
// Options: --model-dir <dir> (default docs/model), --strokes <file>, --out <file>.

import { readFile, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';

import ort from 'onnxruntime-node';

import { headline } from '../docs/phrasing.js';
import { softmax, strokesToInput } from '../docs/preprocess.js';
import { createSteadyGuess } from '../docs/steady.js';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const { values: options } = parseArgs({
  options: {
    'model-dir': { type: 'string', default: path.join(root, 'docs', 'model') },
    strokes: { type: 'string', default: path.join(root, 'data', 'timed', 'strokes.json') },
    out: { type: 'string', default: path.join(root, 'reports', 'probe.json') },
  },
});

const readJson = async (file) => JSON.parse(await readFile(file, 'utf8'));
const info = await readJson(path.join(options['model-dir'], 'model.json'));
const { labels } = info;
const drawings = await readJson(options.strokes);
const session = await ort.InferenceSession.create(path.join(options['model-dir'], info.file));
const temperature = info.temperature ?? 1;
const otherIndex = info.other_label ? labels.indexOf(info.other_label) : -1;

async function probabilities(strokes) {
  const input = strokesToInput(strokes);
  const result = await session.run({ [session.inputNames[0]]: new ort.Tensor('float32', input, [1, 1, 28, 28]) });
  return softmax(result[session.outputNames[0]].data, temperature);
}

const argmax = (values) => values.reduce((best, value, i) => (value > values[best] ? i : best), 0);
const percent = (count, total) => +((100 * count) / total).toFixed(1);
// 95% confidence interval for a share measured as `count` out of `total` (Wilson score), in percent.
function interval(count, total) {
  const z = 1.96;
  const share = count / total;
  const spread = z * Math.sqrt((share * (1 - share)) / total + (z * z) / (4 * total * total));
  const centre = share + (z * z) / (2 * total);
  const scale = 1 + (z * z) / total;
  return [(centre - spread) / scale, (centre + spread) / scale].map((v) => +(100 * v).toFixed(1));
}
const known = labels.filter((_, index) => index !== otherIndex);
const total = known.reduce((sum, name) => sum + drawings[name].length, 0);

// ---------------------------------------------------- finished drawings ---

const rotate = (degrees) => {
  const a = (degrees * Math.PI) / 180;
  return (x, y) => [Math.cos(a) * x - Math.sin(a) * y, Math.sin(a) * x + Math.cos(a) * y];
};
const variants = {
  'as drawn': [(x, y) => [x, y]],
  mirrored: [(x, y) => [-x, y]],
  'tilted 10°': [rotate(10), rotate(-10)],
  'tilted 20°': [rotate(20), rotate(-20)],
  'tilted 30°': [rotate(30), rotate(-30)],
  'stretched 1.5× wide': [(x, y) => [1.5 * x, y]],
  'stretched 1.5× tall': [(x, y) => [x, 1.5 * y]],
};

const finished = {};
const finishedInterval = {};
let sentToOther = 0;
for (const [variant, transforms] of Object.entries(variants)) {
  let right = 0;
  for (const transform of transforms) {
    for (const name of known) {
      for (const strokes of drawings[name]) {
        const moved = strokes.map(([xs, ys]) => {
          const points = xs.map((x, i) => transform(x, ys[i]));
          return [points.map((p) => p[0]), points.map((p) => p[1])];
        });
        const top = argmax(await probabilities(moved));
        if (top === labels.indexOf(name)) right += 1;
        if (variant === 'as drawn' && top === otherIndex) sentToOther += 1;
      }
    }
  }
  finished[variant] = percent(right, total * transforms.length);
  finishedInterval[variant] = interval(right, total * transforms.length);
}

// ------------------------------------------------- while it is being drawn ---

const FRAME = 1000 / 30;
const TAIL = 2000; // keep watching after the last stroke so the guess can settle
const modes = { 'steadied (the page)': () => createSteadyGuess(), 'every frame as it comes': () => null };
const replay = Object.fromEntries(
  Object.keys(modes).map((mode) => [
    mode,
    { wrongStated: 0, changes: 0, finalRight: 0, finalStatedRight: 0, delays: [] },
  ]),
);

for (const name of known) {
  const label = labels.indexOf(name);
  for (const strokes of drawings[name]) {
    const first = strokes[0][2][0];
    const last = strokes.at(-1)[2].at(-1);
    // The model's answer on every frame, computed once and shared by both modes.
    const frames = [];
    let shown = -1;
    let raw = null;
    for (let now = first; now <= last + TAIL; now += FRAME) {
      const visible = [];
      let points = 0;
      let penDown = false;
      for (const [xs, ys, ts] of strokes) {
        if (ts[0] > now) break;
        let n = 0;
        while (n < ts.length && ts[n] <= now) n += 1;
        visible.push([xs.slice(0, n), ys.slice(0, n)]);
        points += n;
        if (now <= ts.at(-1)) penDown = true;
      }
      if (points !== shown) {
        raw = await probabilities(visible);
        shown = points;
      }
      frames.push({ now, raw, penDown });
    }

    for (const [mode, make] of Object.entries(modes)) {
      const steady = make();
      const stats = replay[mode];
      const texts = [];
      let wrongStated = false;
      let top = -1;
      for (const { now, raw: frameRaw, penDown } of frames) {
        let value;
        let settled = true;
        if (steady) {
          const view = steady.update(frameRaw, now, penDown);
          top = view.top;
          value = view.probabilities[top];
          settled = view.settled;
        } else {
          top = argmax(frameRaw);
          value = frameRaw[top];
        }
        const { before, after, named = true } = headline(labels[top], value, { settled, unknown: top === otherIndex });
        const text = named ? `${before}${labels[top]}${after}` : before;
        if (texts.length && text !== texts.at(-1)) stats.changes += 1;
        if (text.endsWith('!') && top !== label) wrongStated = true;
        texts.push(text);
      }
      if (wrongStated) stats.wrongStated += 1;
      if (top === label) stats.finalRight += 1;
      if (top === label && texts.at(-1).endsWith('!')) stats.finalStatedRight += 1;
      let since = texts.length - 1;
      while (since > 0 && texts[since - 1] === texts.at(-1)) since -= 1;
      stats.delays.push(Math.max(0, frames[since].now - last));
    }
  }
}

const median = (values) => [...values].sort((a, b) => a - b)[Math.floor(values.length / 2)];
const report = {
  drawings: total,
  model: { precision: info.precision, size_bytes: info.size_bytes, temperature, other_label: info.other_label ?? null },
  finished_drawings_top1_percent: finished,
  finished_drawings_top1_percent_ci95: finishedInterval,
  finished_drawings_called_something_else_percent: otherIndex < 0 ? null : percent(sentToOther, total),
  while_drawing: Object.fromEntries(
    Object.entries(replay).map(([mode, stats]) => [
      mode,
      {
        drawings_where_a_wrong_answer_was_stated_as_fact_percent: percent(stats.wrongStated, total),
        drawings_where_a_wrong_answer_was_stated_as_fact_percent_ci95: interval(stats.wrongStated, total),
        headline_changes_per_drawing: +(stats.changes / total).toFixed(1),
        final_guess_right_percent: percent(stats.finalRight, total),
        final_guess_right_and_stated_as_fact_percent: percent(stats.finalStatedRight, total),
        final_guess_right_and_stated_as_fact_percent_ci95: interval(stats.finalStatedRight, total),
        median_ms_from_last_stroke_to_final_headline: Math.round(median(stats.delays)),
      },
    ]),
  ),
};

await writeFile(options.out, `${JSON.stringify(report, null, 2)}\n`);
console.log(JSON.stringify(report, null, 2));
console.log(`\nWrote ${path.relative(root, options.out)}`);
