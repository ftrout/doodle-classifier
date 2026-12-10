// Runs the model for the page: in a worker where there can be one, on the page
// itself where there cannot.
//
// A prediction renders the drawing and runs the network (net.js), which takes a
// few milliseconds on a laptop and several times that on a slow phone. In a
// worker that time is not taken from the pen. Browsers that cannot start a
// worker from a module (Firefox before 114, Safari before 15) compute on the
// page instead, with the same code and the same results.

import { createNet } from './net.js';
import { strokesToInput } from './preprocess.js';

/** The in-page engine. Throws if the manifest and the bytes do not describe a network net.js computes. */
function createLocal(manifest, bytes) {
  const net = createNet(manifest, bytes);
  return {
    outputs: net.outputs,
    worker: false,
    async predict(strokes) {
      const input = strokesToInput(strokes);
      return { input, logits: net.run(input) };
    },
    close() {},
  };
}

/** Starts worker.js and hands it the model. Rejects if the worker does not start or does not accept the model. */
function createRemote(manifest, bytes) {
  return new Promise((resolve, reject) => {
    const worker = new Worker(new URL('worker.js', import.meta.url), { type: 'module' });
    const waiting = new Map(); // prediction id -> { resolve, reject }
    let nextId = 0;
    let broken = null; // the error that stopped the worker, once one has

    const stop = (error) => {
      broken = error;
      worker.terminate();
      for (const { reject: rejectPrediction } of waiting.values()) rejectPrediction(error);
      waiting.clear();
      reject(error); // has no effect once the engine is in use
    };
    // A script that could not be fetched or parsed, or an error nothing in it caught.
    worker.onerror = (event) => {
      event.preventDefault?.();
      stop(new Error(event.message || 'the model’s worker stopped'));
    };
    worker.onmessageerror = () => stop(new Error('the model’s worker sent something unreadable'));
    worker.onmessage = ({ data }) => {
      if (data.type === 'ready') {
        resolve({
          outputs: data.outputs,
          worker: true,
          predict(strokes) {
            if (broken) return Promise.reject(broken);
            return new Promise((resolvePrediction, rejectPrediction) => {
              const id = nextId++;
              waiting.set(id, { resolve: resolvePrediction, reject: rejectPrediction });
              worker.postMessage({ type: 'predict', id, strokes });
            });
          },
          close: () => stop(new Error('the model was closed')),
        });
      } else if (data.type === 'failed') {
        stop(new Error(data.message));
      } else {
        const prediction = waiting.get(data.id);
        waiting.delete(data.id);
        if (data.type === 'result') prediction?.resolve({ input: data.input, logits: data.logits });
        else prediction?.reject(new Error(data.message));
      }
    };
    worker.postMessage({ type: 'load', manifest, bytes });
  });
}

/**
 * Makes the model ready to use, from its manifest (model.json) and weight file.
 *
 * Resolves to `{ outputs, worker, predict, close }`:
 *   - `outputs`: how many values the network returns;
 *   - `worker`: whether predictions run off the page's own thread;
 *   - `predict(strokes)`: resolves to `{ input, logits }` for a drawing with at
 *     least one point, where `input` is the 28x28 image the network was given.
 *     Both arrays are only good until the next prediction;
 *   - `close()`: lets go of the worker.
 * Rejects if the manifest and the file do not describe a network net.js computes.
 */
export async function createEngine(manifest, bytes) {
  if (typeof Worker === 'function') {
    try {
      return await createRemote(manifest, bytes);
    } catch (error) {
      // Whatever went wrong, the page can do the same work itself; if it is the model that is wrong, that says so.
      console.info(`Running the model on the page, without a worker (${error.message}).`);
    }
  }
  return createLocal(manifest, bytes);
}
