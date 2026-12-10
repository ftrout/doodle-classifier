// docs/sw.js, run outside a browser: the service worker's script with stand-ins
// for the network and for the browser's cache storage. What a browser test
// cannot arrange is here: storage that fails.

import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import vm from 'node:vm';

const source = await readFile(
  path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..', 'docs', 'sw.js'),
  'utf8',
);
const SCOPE = 'https://example.test/doodle/';

/**
 * Starts the worker. `network(url)` answers a fetch or throws; `storage`
 * says what the cache storage does: 'works', 'cannot write' or 'cannot open'.
 */
function startWorker({ network, storage = 'works' }) {
  const kept = new Map(); // url -> Response
  const cache = {
    match: async (url, options) => {
      const key = [...kept.keys()].find(
        (k) => k === url || (options?.ignoreSearch && k.split('?')[0] === url.split('?')[0]),
      );
      return key ? kept.get(key).clone() : undefined;
    },
    put: async (url, response) => {
      if (storage === 'cannot write') throw new DOMException('quota exceeded', 'QuotaExceededError');
      kept.set(url, response);
    },
    keys: async () => [...kept.keys()].map((url) => ({ url })),
    delete: async (request) => kept.delete(request.url ?? request),
  };
  const listeners = {};
  const warnings = [];
  const context = vm.createContext({
    URL,
    Request,
    Response,
    console: { warn: (...args) => warnings.push(args.join(' ')) },
    fetch: async (request) => network(typeof request === 'string' ? request : request.url),
    caches: {
      open: async () => {
        if (storage === 'cannot open') throw new DOMException('storage is not available', 'SecurityError');
        return cache;
      },
      keys: async () => [],
      delete: async () => true,
    },
    self: {
      registration: { scope: SCOPE },
      addEventListener: (type, listener) => {
        listeners[type] = listener;
      },
      skipWaiting() {},
      clients: { claim: async () => {} },
    },
  });
  vm.runInContext(source, context);
  return {
    kept,
    warnings,
    /** What the page gets for a GET of `url`: a Response, or a rejection. */
    fetch(url, init = {}) {
      let answer;
      listeners.fetch({
        request: new Request(new URL(url, SCOPE), init),
        respondWith: (promise) => {
          answer = promise;
        },
      });
      assert.ok(answer, `the worker left ${url} alone`);
      return answer;
    },
  };
}

const page = () => new Response('<!doctype html>the page', { status: 200 });
// What sw.js keeps is a "basic" response, which is what a same-origin fetch
// gives a real worker, and what a copy of one is too.
function basic(response) {
  const clone = response.clone.bind(response);
  Object.defineProperty(response, 'type', { value: 'basic' });
  response.clone = () => basic(clone());
  return response;
}
const offline = () => {
  throw new TypeError('Failed to fetch');
};

test('a page file comes from the network, and from the copy kept when there is none', async () => {
  let online = true;
  const worker = startWorker({ network: () => (online ? basic(page()) : offline()) });
  assert.equal(await (await worker.fetch('index.html')).text(), '<!doctype html>the page');
  assert.ok(worker.kept.has(`${SCOPE}index.html`));
  online = false;
  assert.equal(await (await worker.fetch('index.html')).text(), '<!doctype html>the page');
  await assert.rejects(worker.fetch('never-seen.js'), /Failed to fetch/);
});

test('a file with a version in its address comes from the copy kept, without the network', async () => {
  let asked = 0;
  const worker = startWorker({
    network: () => {
      asked += 1;
      return basic(new Response('weights'));
    },
  });
  await worker.fetch('model/doodle.bin?v=abc');
  await worker.fetch('model/doodle.bin?v=abc');
  assert.equal(asked, 1);
  // A new version takes the place of the old one.
  await worker.fetch('model/doodle.bin?v=def');
  assert.deepEqual([...worker.kept.keys()], [`${SCOPE}model/doodle.bin?v=def`]);
});

test('storage that fails does not cost the page what the network sent', async () => {
  // A full disk: the copy cannot be written.
  const full = startWorker({ network: () => basic(page()), storage: 'cannot write' });
  assert.equal(await (await full.fetch('index.html')).text(), '<!doctype html>the page');
  assert.equal(await (await full.fetch('model/doodle.bin?v=abc')).text(), '<!doctype html>the page');
  assert.equal(full.kept.size, 0);
  assert.equal(full.warnings.length, 2, 'and says so in the console');

  // No storage at all.
  const none = startWorker({ network: () => basic(page()), storage: 'cannot open' });
  assert.equal(await (await none.fetch('index.html')).text(), '<!doctype html>the page');
});
