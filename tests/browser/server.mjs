// A static file server for docs/, for the browser tests. Like GitHub Pages it
// sends the right Content-Type for .wasm (the runtime needs it to compile while
// downloading) and an ETag for every file.

import { createHash } from 'node:crypto';
import { readFile } from 'node:fs/promises';
import http from 'node:http';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const docs = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..', 'docs');
const TYPES = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json',
  '.wasm': 'application/wasm',
  '.onnx': 'application/octet-stream',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
};

/**
 * Starts the server on a free port. Returns its base URL, a function that stops
 * it, and `overrides`: a Map from a path ("/sw.js") to the bytes to send in
 * place of the file, or to an HTTP status to fail with.
 */
export async function serveDocs() {
  const overrides = new Map();
  const server = http.createServer(async (request, response) => {
    const { pathname } = new URL(request.url, 'http://localhost');
    const override = overrides.get(pathname);
    if (typeof override === 'number') {
      response.writeHead(override).end();
      return;
    }
    const file = path.join(docs, decodeURIComponent(pathname.endsWith('/') ? `${pathname}index.html` : pathname));
    if (!file.startsWith(docs + path.sep)) {
      response.writeHead(403).end();
      return;
    }
    try {
      const body = override ?? (await readFile(file));
      const etag = `"${createHash('sha1').update(body).digest('hex')}"`;
      if (request.headers['if-none-match'] === etag) {
        response.writeHead(304, { ETag: etag }).end();
        return;
      }
      response.writeHead(200, {
        'Content-Type': TYPES[path.extname(file)] ?? 'application/octet-stream',
        'Content-Length': body.length,
        'Cache-Control': 'max-age=600', // what GitHub Pages sends
        ETag: etag,
      });
      response.end(body);
    } catch {
      response.writeHead(404).end('not found');
    }
  });
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  return {
    url: `http://localhost:${server.address().port}/`,
    overrides,
    close: () => new Promise((resolve) => server.close(resolve)),
  };
}
