// Service worker: keeps a copy of the page, the runtime and the model, so that
// the demo opens without a network and never downloads the 4 MB runtime twice.
//
// Two kinds of file, two rules:
//
//   - The page's own files (HTML, CSS, scripts, model.json) come from the
//     network whenever there is one, exactly as they would without a service
//     worker, and from the copy kept here when there is not.
//   - The runtime in vendor/ and anything with a version in its address
//     (the model, "?v=<hash>") come from the copy kept here. The runtime's
//     files are checked against the server afterwards and replaced together,
//     so that they always belong to the same release; a new release is used
//     from the next visit.
//
// Only this site's own files are handled; nothing here talks to another host.

const CACHE = 'doodle-classifier-v1';
const STAGING = `${CACHE}-incoming`; // a runtime release while it is being downloaded
const scope = new URL(self.registration.scope);

self.addEventListener('install', () => self.skipWaiting());

self.addEventListener('activate', (event) => {
  event.waitUntil(
    (async () => {
      for (const name of await caches.keys()) {
        if (name.startsWith('doodle-classifier-') && name !== CACHE) await caches.delete(name);
      }
      await self.clients.claim();
    })(),
  );
});

const isRuntime = (url) => url.pathname.startsWith(`${scope.pathname}vendor/`);
const isVersioned = (url) => url.searchParams.has('v');

// What a response is a copy of, as far as the server says.
const version = (response) =>
  `${response.headers.get('etag')}|${response.headers.get('last-modified')}|${response.headers.get('content-length')}`;

async function keep(cache, request, response) {
  if (response.status !== 200 || response.type !== 'basic') return;
  const url = new URL(request.url);
  if (isVersioned(url)) {
    // A new version of a file replaces the old one: drop its other addresses.
    for (const key of await cache.keys()) {
      const other = new URL(key.url);
      if (other.pathname === url.pathname && other.search !== url.search) await cache.delete(key);
    }
  }
  await cache.put(request.url, response);
}

async function fromNetwork(cache, request) {
  const response = await fetch(request);
  // clone() before the body is handed to the page.
  if (response.ok) await keep(cache, request, response.clone());
  return response;
}

// Ask the server about the runtime's files again and, if it has another
// release, replace the kept ones all together: a script from one release would
// not run with the WebAssembly file of another. Unchanged files cost one small
// request each; they are not downloaded again.
async function refreshRuntime(cache) {
  const fresh = [];
  let changed = false;
  for (const request of await cache.keys()) {
    if (!isRuntime(new URL(request.url))) continue;
    const response = await fetch(request.url, { cache: 'no-cache' });
    fresh.push([request, response]);
    if (response.status !== 200 || response.type !== 'basic') {
      changed = false; // One file cannot be had: keep the release that is here, whole.
      break;
    }
    if (version(response) !== version(await cache.match(request))) changed = true;
  }
  if (!changed) {
    for (const [, response] of fresh) await response.body?.cancel();
    return;
  }
  // Every file is downloaded in full, into a cache of its own, before the first one is replaced.
  const staging = await caches.open(STAGING);
  try {
    for (const [request, response] of fresh) await staging.put(request, response);
    for (const [request] of fresh) await cache.put(request, await staging.match(request));
  } finally {
    await caches.delete(STAGING);
  }
}

let runtimeCheck = null;

/** One check at a time, however many of the runtime's files the page asks for. */
function checkRuntime(cache) {
  runtimeCheck ??= refreshRuntime(cache)
    .catch(() => {}) // Offline: the copies stay as they are.
    .finally(() => {
      runtimeCheck = null;
    });
  return runtimeCheck;
}

async function respond(event) {
  const { request } = event;
  const url = new URL(request.url);
  const cache = await caches.open(CACHE);
  // "reload" is the page asking for the file past every cache (see downloadModel in app.js).
  const pinned = (isRuntime(url) || isVersioned(url)) && request.cache !== 'reload';

  if (pinned) {
    const kept = await cache.match(request.url);
    if (kept) {
      if (isRuntime(url)) event.waitUntil(checkRuntime(cache));
      return kept;
    }
    return fromNetwork(cache, request);
  }

  try {
    return await fromNetwork(cache, request);
  } catch (error) {
    const kept =
      (await cache.match(request.url)) ??
      // The page itself, whatever was after the "?" in its address.
      (request.mode === 'navigate' ? await cache.match(request.url, { ignoreSearch: true }) : undefined);
    if (kept) return kept;
    throw error;
  }
}

self.addEventListener('fetch', (event) => {
  const { request } = event;
  if (request.method !== 'GET' || !request.url.startsWith(scope.href)) return;
  event.respondWith(respond(event));
});

// On a first visit the page has loaded everything before this worker starts.
// It sends the list of what it loaded; files not kept yet are taken from the
// browser's own cache, where they still are, and kept here.
self.addEventListener('message', (event) => {
  if (event.data?.type !== 'keep' || !Array.isArray(event.data.urls)) return;
  event.waitUntil(
    (async () => {
      const cache = await caches.open(CACHE);
      let ok = true;
      for (const address of event.data.urls) {
        if (typeof address !== 'string' || !address.startsWith(scope.href)) continue;
        if (await cache.match(address)) continue;
        try {
          const response = await fetch(address);
          if (response.ok) await keep(cache, new Request(address), response);
          else ok = false;
        } catch {
          ok = false;
        }
      }
      // Files of a runtime release the page no longer loads are let go.
      const loaded = new Set(event.data.urls);
      const runtimeLoaded = event.data.urls.some(
        (address) => typeof address === 'string' && isRuntime(new URL(address)),
      );
      for (const request of runtimeLoaded ? await cache.keys() : []) {
        if (isRuntime(new URL(request.url)) && !loaded.has(request.url)) await cache.delete(request);
      }
      event.ports[0]?.postMessage({ ok });
    })(),
  );
});
