// Copies the ONNX Runtime Web files the demo needs from node_modules into
// docs/vendor/onnxruntime-web/, so GitHub Pages serves them from the site's own
// origin and the page loads nothing from any other host.
//
//     npm ci && npm run vendor
//
// The version is the exact "onnxruntime-web" pin in package.json; npm checks the
// package against the hash in package-lock.json when it installs it. Run this
// again after changing that pin: `npm test` fails while the copies differ from
// the installed package.

import { copyFile, mkdir, readdir, readFile, rm, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

export const RUNTIME_FILES = [
  'ort.wasm.min.js', // the `ort` global: the API the page calls
  'ort-wasm-simd-threaded.mjs', // the WebAssembly loader, imported by the script above
  'ort-wasm-simd-threaded.wasm', // the runtime itself
];

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
export const VENDOR_DIR = path.join(root, 'docs', 'vendor', 'onnxruntime-web');
export const PACKAGE_DIR = path.join(root, 'node_modules', 'onnxruntime-web');

const LICENSE = `ONNX Runtime Web, copied unchanged from the onnxruntime-web npm package.
https://github.com/microsoft/onnxruntime

MIT License

Copyright (c) Microsoft Corporation

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
`;

async function main() {
  const pinned = JSON.parse(await readFile(path.join(root, 'package.json'), 'utf8')).devDependencies['onnxruntime-web'];
  const installed = JSON.parse(await readFile(path.join(PACKAGE_DIR, 'package.json'), 'utf8')).version;
  if (installed !== pinned) {
    throw new Error(`node_modules has onnxruntime-web ${installed}, package.json pins ${pinned}: run \`npm ci\` first`);
  }
  // Start from an empty folder so a file dropped from the list does not linger.
  await rm(VENDOR_DIR, { recursive: true, force: true });
  await mkdir(VENDOR_DIR, { recursive: true });
  for (const name of RUNTIME_FILES) await copyFile(path.join(PACKAGE_DIR, 'dist', name), path.join(VENDOR_DIR, name));
  await writeFile(path.join(VENDOR_DIR, 'LICENSE.txt'), LICENSE);
  console.log(
    `Copied onnxruntime-web ${installed} to ${path.relative(root, VENDOR_DIR)}: ${(await readdir(VENDOR_DIR)).join(', ')}`,
  );
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) await main();
