// Starts the download of the WebAssembly runtime, by far the largest file the
// page needs, while the rest of the page is still being read.
//
// Only on a visit that no service worker is serving. On a later visit the file
// comes from the copy sw.js keeps, so there is nothing to get ahead of, and
// some browsers (Chrome 153, for one) cannot hand a preload answered by a
// service worker to the runtime's own fetch(): they warn and read the file a
// second time.
//
// `crossOrigin` makes the preload match that fetch(), so the browser uses it
// instead of downloading twice.

if (!navigator.serviceWorker?.controller) {
  const link = document.createElement('link');
  link.rel = 'preload';
  link.as = 'fetch';
  link.type = 'application/wasm';
  link.crossOrigin = 'anonymous';
  link.href = 'vendor/onnxruntime-web/ort-wasm-simd-threaded.wasm';
  document.head.append(link);
}
