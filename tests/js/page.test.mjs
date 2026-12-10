// The pages load nothing from any other host.
//
// ONNX Runtime Web is served from docs/vendor/onnxruntime-web/, copied by
// `npm run vendor` from the exact version package.json pins (npm checks that
// package against package-lock.json). These checks keep it that way: the
// copies must be the installed files byte for byte, both pages must load them
// from there, and the Content-Security-Policy must admit this site and nothing
// else. Pages and scripts are read as text; nothing is fetched.

import assert from 'node:assert/strict';
import { readdir, readFile } from 'node:fs/promises';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';

import { PACKAGE_DIR, RUNTIME_FILES, VENDOR_DIR } from '../../tools/vendor-ort.mjs';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..');
const docs = path.join(root, 'docs');
// Every page and script in docs/ (the vendored runtime aside), so a reference that moves between files is still seen.
const sources = new Map();
for (const name of await readdir(docs)) {
  if (/\.(html|js|css)$/.test(name)) sources.set(name, await readFile(path.join(docs, name), 'utf8'));
}
const PAGES = ['index.html', 'selftest.html']; // the pages that load the runtime
const RUNTIME_FOLDER = 'vendor/onnxruntime-web/';

const tags = (html, name) => [...html.matchAll(new RegExp(`<${name}\\b[^>]*>`, 'g'))].map((m) => m[0]);
const attribute = (tag, name) => tag.match(new RegExp(`\\s${name}="([^"]*)"`))?.[1];

function policy(html) {
  const meta = tags(html, 'meta').filter((tag) => /http-equiv="Content-Security-Policy"/.test(tag));
  assert.equal(meta.length, 1, 'exactly one Content-Security-Policy meta tag');
  const content = attribute(meta[0], 'content');
  const directives = new Map(
    content
      .split(';')
      .map((part) => part.trim().split(/\s+/))
      .map(([name, ...values]) => [name, values]),
  );
  return { content, directives };
}

test('the vendored runtime is the installed onnxruntime-web, unchanged', async () => {
  const packageJson = JSON.parse(await readFile(path.join(root, 'package.json'), 'utf8'));
  const pinned = packageJson.devDependencies['onnxruntime-web'];
  assert.match(pinned, /^\d+\.\d+\.\d+$/, 'an exact version, not a range or a tag');
  const installed = JSON.parse(await readFile(path.join(PACKAGE_DIR, 'package.json'), 'utf8')).version;
  assert.equal(installed, pinned, 'node_modules matches package.json (run `npm ci`)');

  const vendored = (await readdir(VENDOR_DIR)).sort();
  assert.deepEqual(vendored, [...RUNTIME_FILES, 'LICENSE.txt'].sort(), 'exactly the runtime files and the license');
  for (const name of RUNTIME_FILES) {
    const [copy, original] = await Promise.all([
      readFile(path.join(VENDOR_DIR, name)),
      readFile(path.join(PACKAGE_DIR, 'dist', name)),
    ]);
    assert.ok(copy.equals(original), `${name} differs from onnxruntime-web ${pinned}: run \`npm run vendor\``);
  }
});

test('no page or script refers to another host', () => {
  for (const [name, text] of sources) {
    // Links people click (<a href>) may go anywhere; nothing may be loaded from elsewhere.
    const loaded = text.replace(/<a\s[^>]*>/g, '').replace(/<meta\s[^>]*>/g, '');
    assert.doesNotMatch(loaded, /(?:src|href)="(?:https?:)?\/\//, `${name} loads a file from another host`);
    assert.doesNotMatch(text, /cdn\.|jsdelivr|unpkg/, `${name} mentions a CDN`);
  }
});

test('every runtime file a script names is one of the vendored files', () => {
  for (const [name, text] of sources) {
    for (const [, file] of text.matchAll(/vendor\/onnxruntime-web\/([\w.-]+\.\w+)/g)) {
      assert.ok(RUNTIME_FILES.includes(file), `${name} names ${file}, which is not vendored`);
    }
  }
  assert.match(sources.get('preload.js'), /vendor\/onnxruntime-web\/[\w.-]+\.wasm/, 'preload.js preloads the runtime');
});

for (const page of PAGES) {
  const html = sources.get(page);

  test(`${page}: loads the runtime from the vendored folder`, () => {
    const runtime = tags(html, 'script').filter((tag) => attribute(tag, 'src')?.includes('onnxruntime'));
    assert.equal(runtime.length, 1);
    assert.equal(attribute(runtime[0], 'src'), `${RUNTIME_FOLDER}ort.wasm.min.js`);
    assert.equal(attribute(runtime[0], 'id'), 'ort-runtime', 'the scripts find the runtime folder through this id');
    for (const link of tags(html, 'link').filter((tag) => attribute(tag, 'href')?.includes('onnxruntime'))) {
      const name = attribute(link, 'href').slice(RUNTIME_FOLDER.length);
      assert.ok(attribute(link, 'href').startsWith(RUNTIME_FOLDER) && RUNTIME_FILES.includes(name), link);
    }
  });

  test(`${page}: the Content-Security-Policy admits this site and nothing else`, () => {
    const { content, directives } = policy(html);
    assert.deepEqual(directives.get('default-src'), ["'self'"]);
    assert.deepEqual(directives.get('script-src'), ["'self'", "'wasm-unsafe-eval'"]);
    assert.deepEqual(directives.get('connect-src'), ["'self'"]);
    assert.deepEqual(directives.get('style-src'), ["'self'"]);
    assert.deepEqual(directives.get('img-src'), ["'self'"]);
    assert.deepEqual(directives.get('object-src'), ["'none'"]);
    assert.deepEqual(directives.get('base-uri'), ["'self'"]);
    assert.deepEqual(directives.get('form-action'), ["'none'"]);
    assert.doesNotMatch(content, /'unsafe-inline'|'unsafe-eval'|\*|https?:|data:|blob:/);
  });

  test(`${page}: the policy comes before anything it governs, and the page has no inline script or style`, () => {
    const policyAt = html.indexOf('http-equiv="Content-Security-Policy"');
    for (const first of ['<script', '<link'])
      assert.ok(policyAt < html.indexOf(first), `policy precedes the first ${first}`);
    for (const script of tags(html, 'script')) assert.ok(attribute(script, 'src'), `inline script: ${script}`);
    assert.equal(tags(html, 'style').length, 0);
    assert.doesNotMatch(html, /\sstyle="|\son[a-z]+="/, 'no inline style or event-handler attributes');
  });
}

test('both pages use the same policy', () => {
  const [demo, selftest] = PAGES.map((page) => sources.get(page));
  assert.equal(policy(selftest).content, policy(demo).content);
});
