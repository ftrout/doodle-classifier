import { bitmapToInput, rasterize, SIDE, softmax, strokesToInput, topK } from './preprocess.js';

// Same thresholds as tests/js/preprocess.test.mjs. The expected outputs were
// computed by native onnxruntime in Python; the WASM build must reproduce them.
const MAX_MEAN_PIXEL_ERROR = 3.0;
const MAX_PROB_DIFF_BITMAP_PATH = 1e-3;
const MIN_TOP1_AGREEMENT = 0.95;

const rows = document.getElementById('rows');
const summary = document.getElementById('summary');
const results = [];

function report(name, pass, measured) {
  results.push({ name, pass, measured });
  const row = rows.insertRow();
  row.insertCell().textContent = name;
  const cell = row.insertCell();
  cell.textContent = pass ? 'PASS' : 'FAIL';
  cell.className = pass ? 'pass' : 'fail';
  row.insertCell().textContent = measured;
}

const argmax = (values) => topK(values, 1)[0].index;
const decode = (base64) => Uint8Array.from(atob(base64), (c) => c.charCodeAt(0));

async function fetchJson(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`could not load ${url} (HTTP ${response.status})`);
  return response.json();
}

try {
  if (typeof ort === 'undefined') throw new Error('ONNX Runtime Web did not load');
  ort.env.wasm.numThreads = 1;
  // The folder the runtime script came from, as in app.js.
  ort.env.wasm.wasmPaths = new URL('.', document.getElementById('ort-runtime').src).href;
  const manifest = await fetchJson('model/model.json');
  const [fixture, session] = await Promise.all([
    fetchJson('model/parity_fixture.json'),
    ort.InferenceSession.create(`model/${manifest.file}`, { executionProviders: ['wasm'] }),
  ]);
  const predict = async (input) => {
    const output = await session.run({ [session.inputNames[0]]: new ort.Tensor('float32', input, [1, 1, SIDE, SIDE]) });
    return Array.from(output[session.outputNames[0]].data);
  };

  let pixelWorst = 0,
    pixelTotal = 0;
  let bitmapAgree = 0,
    bitmapWorstProb = 0,
    bitmapWorstLogit = 0;
  let strokeAgree = 0,
    strokeWorstProb = 0;
  for (const sample of fixture.samples) {
    const bytes = decode(sample.bitmap);
    const want = softmax(sample.expected_logits);

    // Renderer alone (dataset strokes are already normalized), then the full path.
    const direct = rasterize(sample.strokes);
    let error = 0;
    for (let i = 0; i < direct.length; i++) error += Math.abs(direct[i] * 255 - bytes[i]);
    error /= direct.length;
    pixelTotal += error;
    pixelWorst = Math.max(pixelWorst, error);
    const rendered = strokesToInput(sample.strokes);

    const fromBitmap = await predict(bitmapToInput(bytes));
    if (argmax(fromBitmap) === argmax(sample.expected_logits)) bitmapAgree++;
    bitmapWorstLogit = Math.max(bitmapWorstLogit, ...fromBitmap.map((v, i) => Math.abs(v - sample.expected_logits[i])));
    bitmapWorstProb = Math.max(bitmapWorstProb, ...softmax(fromBitmap).map((v, i) => Math.abs(v - want[i])));

    const fromStrokes = await predict(rendered);
    if (argmax(fromStrokes) === argmax(sample.expected_logits)) strokeAgree++;
    strokeWorstProb = Math.max(strokeWorstProb, ...softmax(fromStrokes).map((v, i) => Math.abs(v - want[i])));
  }

  const n = fixture.samples.length;
  report(
    'Rasterizer reproduces the official bitmaps',
    pixelWorst < MAX_MEAN_PIXEL_ERROR,
    `mean pixel error ${(pixelTotal / n).toFixed(3)}/255, worst drawing ${pixelWorst.toFixed(3)}/255`,
  );
  report(
    'Test A: dataset bitmaps → tensor → ONNX Runtime Web match Python',
    bitmapAgree === n && bitmapWorstProb < MAX_PROB_DIFF_BITMAP_PATH,
    `${bitmapAgree}/${n} identical top-1, max |probability diff| ${bitmapWorstProb.toFixed(4)}, max |logit diff| ${bitmapWorstLogit.toExponential(2)}`,
  );
  report(
    'Test B: dataset strokes → full drawing path match Python on the official bitmap',
    strokeAgree / n >= MIN_TOP1_AGREEMENT,
    `${strokeAgree}/${n} identical top-1 (${((strokeAgree / n) * 100).toFixed(1)}%), max |probability diff| ${strokeWorstProb.toFixed(3)}`,
  );
} catch (error) {
  console.error(error);
  report('Self-test ran to completion', false, String(error));
}

const passed = results.every((r) => r.pass);
summary.textContent = passed ? 'All checks passed' : 'Some checks FAILED';
document.title = `${passed ? 'PASS' : 'FAIL'} — Doodle Classifier self-test`;
window.__selftest = { passed, results };
