// The model, on a thread of its own.
//
// engine.js starts this worker and sends it the model once, then the strokes of
// the drawing each time it has changed. Rendering the strokes and running the
// network both happen here, so neither can hold up the pen on the page.
//
//   page -> worker   { type: 'load', manifest, bytes }
//   worker -> page   { type: 'ready', outputs }  or  { type: 'failed', message }
//   page -> worker   { type: 'predict', id, strokes }
//   worker -> page   { type: 'result', id, input, logits }  or  { type: 'error', id, message }

import { createNet } from './net.js';
import { strokesToInput } from './preprocess.js';

let net = null;

self.onmessage = ({ data }) => {
  if (data.type === 'load') {
    try {
      net = createNet(data.manifest, data.bytes);
      self.postMessage({ type: 'ready', outputs: net.outputs });
    } catch (error) {
      self.postMessage({ type: 'failed', message: error.message });
    }
  } else if (data.type === 'predict') {
    try {
      const input = strokesToInput(data.strokes);
      // run() returns the same array every time, so the page is sent a copy.
      const logits = net.run(input).slice();
      self.postMessage({ type: 'result', id: data.id, input, logits }, [input.buffer, logits.buffer]);
    } catch (error) {
      self.postMessage({ type: 'error', id: data.id, message: error.message });
    }
  }
};
