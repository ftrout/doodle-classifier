// Service worker: keeps a copy of the page and the model, so that the demo
// opens without a network.
//
// Two kinds of file, two rules:
//
//   - The page's own files (HTML, CSS, scripts, model.json) come from the
//     network whenever there is one, exactly as they would without a service
//     worker, and from the copy kept here when there is not.
//   - A file with a version in its address (the model, "?v=<hash>") never
//     changes, so it comes from the copy kept here.
//
// Only this site's own files are handled; nothing here talks to another host.

const CACHE = 'doodle-classifier-v1';
const scope = new URL(self.registration.scope);

// What earlier versions of the page kept and this one has no use for: ONNX
// Runtime Web (15 MB of it) and its model, from before the page computed the
// network itself. They are let go when this worker takes over.
const isRetired = (url) =>
  url.pathname.startsWith(`${scope.pathname}vendor/`) || /\/(?:preload\.js|doodle\.onnx)$/.test(url.pathname);

self.addEventListener('install', () => self.skipWaiting());

self.addEventListener('activate', (event) => {
  event.waitUntil(
    (async () => {
      for (const name of await caches.keys()) {
        if (name.startsWith('doodle-classifier-') && name !== CACHE) await caches.delete(name);
      }
      const cache = await caches.open(CACHE);
      for (const request of await cache.keys()) {
        if (isRetired(new URL(request.url))) await cache.delete(request);
      }
      await self.clients.claim();
    })(),
  );
});

const isVersioned = (url) => url.searchParams.has('v');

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
  if (response.ok) {
    try {
      await keep(cache, request, response.clone()); // clone() before the body is handed to the page
    } catch (error) {
      // A full disk, or storage the browser will not give: the page still gets
      // what the network sent. Only the copy for later is missing.
      console.warn('Could not keep a copy for offline use:', error);
    }
  }
  return response;
}

async function respond(request) {
  const url = new URL(request.url);
  let cache;
  try {
    cache = await caches.open(CACHE);
  } catch {
    return fetch(request); // no storage at all: as if there were no service worker
  }
  // "reload" is the page asking for the file past every cache (see downloadModel in app.js).
  if (isVersioned(url) && request.cache !== 'reload') {
    return (await cache.match(request.url)) ?? fromNetwork(cache, request);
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
  event.respondWith(respond(request));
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
      event.ports[0]?.postMessage({ ok });
    })(),
  );
});
