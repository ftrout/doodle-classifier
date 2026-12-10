// The pages load nothing from any other host, and nothing they cannot name.
//
// The demo is a handful of hand-written files in docs/ with no build step and
// no library: the network is computed by docs/net.js. These checks keep it that
// way: every file a page or script names is there, nothing comes from another
// host, there is no WebAssembly or other compiled code to trust, and the
// Content-Security-Policy admits this site's own scripts and nothing else.
// Pages and scripts are read as text; nothing is fetched.

import assert from 'node:assert/strict';
import { readdir, readFile } from 'node:fs/promises';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..');
const docs = path.join(root, 'docs');
const files = await readdir(docs, { recursive: true });
// Every page, script and stylesheet in docs/, so a reference that moves between files is still seen.
const sources = new Map();
for (const name of files) {
  if (/\.(html|js|css)$/.test(name)) sources.set(name, await readFile(path.join(docs, name), 'utf8'));
}
const PAGES = ['index.html', 'selftest.html'];
const SCRIPTS = [
  'app.js',
  'challenge.js',
  'engine.js',
  'net.js',
  'worker.js',
  'preprocess.js',
  'steady.js',
  'phrasing.js',
  'sw.js',
];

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

test('no page or script refers to another host', () => {
  for (const [name, text] of sources) {
    // Links people click (<a href>) may go anywhere; nothing may be loaded from elsewhere.
    const loaded = text.replace(/<a\s[^>]*>/g, '').replace(/<meta\s[^>]*>/g, '');
    assert.doesNotMatch(loaded, /(?:src|href)="(?:https?:)?\/\//, `${name} loads a file from another host`);
    assert.doesNotMatch(text, /cdn\.|jsdelivr|unpkg/, `${name} mentions a CDN`);
  }
});

test('every file a page or script names is in docs/', () => {
  const named = [];
  for (const [name, text] of sources) {
    if (name.endsWith('.html')) {
      for (const tag of [...tags(text, 'script'), ...tags(text, 'link')]) {
        named.push([name, attribute(tag, 'src') ?? attribute(tag, 'href')]);
      }
    } else if (name.endsWith('.js')) {
      // import ... from './x.js', new URL('x.js', import.meta.url), register('sw.js')
      for (const [, file] of text.matchAll(/(?:from\s+|import\(|new URL\(|register\()'(?:\.\/)?([\w./-]+\.js)'/g)) {
        named.push([name, file]);
      }
    }
  }
  for (const [from, file] of named) {
    assert.ok(files.includes(path.normalize(file)), `${from} names ${file}, which is not in docs/`);
  }
  // The scripts the demo cannot run without, each reached from the page: were
  // one of them not found, the patterns above would no longer match the code.
  const reached = new Set(named.map(([, file]) => file));
  for (const file of SCRIPTS) assert.ok(reached.has(file), `nothing names ${file}`);
});

test('the site ships no runtime: hand-written scripts and one weight file, nothing compiled', () => {
  const kinds = new Set(files.map((name) => path.extname(name)).filter(Boolean)); // folders and .nojekyll have none
  assert.deepEqual([...kinds].sort(), [
    '.bin',
    '.css',
    '.html',
    '.jpg',
    '.js',
    '.json',
    '.png',
    '.svg',
    '.webmanifest',
  ]);
  assert.equal(files.filter((name) => name.endsWith('.bin')).length, 1, 'one weight file');
  let bytes = 0;
  for (const [name, text] of sources) {
    if (!name.endsWith('.js')) continue;
    bytes += Buffer.byteLength(text);
    assert.doesNotMatch(
      text,
      /WebAssembly|\beval\(|new Function\(|importScripts\(/,
      `${name} runs code it did not ship`,
    );
  }
  assert.ok(bytes < 80_000, `the scripts are ${bytes} bytes together`);
});

for (const page of PAGES) {
  const html = sources.get(page);

  test(`${page}: the Content-Security-Policy admits this site's scripts and nothing else`, () => {
    const { content, directives } = policy(html);
    assert.deepEqual(directives.get('default-src'), ["'self'"]);
    assert.deepEqual(directives.get('script-src'), ["'self'"]);
    assert.deepEqual(directives.get('worker-src'), ["'self'"]);
    assert.deepEqual(directives.get('connect-src'), ["'self'"]);
    assert.deepEqual(directives.get('style-src'), ["'self'"]);
    assert.deepEqual(directives.get('img-src'), ["'self'"]);
    assert.deepEqual(directives.get('object-src'), ["'none'"]);
    assert.deepEqual(directives.get('base-uri'), ["'self'"]);
    assert.deepEqual(directives.get('form-action'), ["'none'"]);
    assert.doesNotMatch(content, /'unsafe-inline'|eval'|\*|https?:|data:|blob:/);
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

test('the list of things in index.html is the model’s', async () => {
  // The page shows this list from its first paint, before model.json has
  // arrived (app.js then uses it as it is). After a retrain with other
  // categories it has to be brought up to date by hand.
  const manifest = JSON.parse(await readFile(path.join(docs, 'model', 'model.json'), 'utf8'));
  const html = sources.get('index.html');
  const list = html.match(/<ul id="labels"[^>]*>([\s\S]*?)<\/ul>/)[1];
  const listed = [...list.matchAll(/<li><button type="button">([^<]*)<\/button><\/li>/g)].map((m) => m[1]);
  assert.deepEqual(
    listed,
    manifest.labels.filter((name) => name !== manifest.other_label),
  );
  assert.match(html, new RegExp(`<h2 id="vocab-title">It knows ${listed.length} things</h2>`));
});

test('the page can be installed: its manifest names icons that are there', async () => {
  const link = tags(sources.get('index.html'), 'link').find((tag) => attribute(tag, 'rel') === 'manifest');
  assert.ok(link, 'index.html links a manifest');
  const manifest = JSON.parse(await readFile(path.join(docs, attribute(link, 'href')), 'utf8'));
  assert.equal(manifest.display, 'standalone');
  // Relative, so that the app opens where the page is served, under any path.
  assert.equal(manifest.start_url, '.');
  assert.equal(manifest.scope, '.');
  const sizes = new Set();
  for (const icon of manifest.icons) {
    assert.ok(files.includes(icon.src), `${icon.src} is not in docs/`);
    const png = await readFile(path.join(docs, icon.src));
    // A PNG states its width and height in bytes 16 to 23.
    assert.equal(`${png.readUInt32BE(16)}x${png.readUInt32BE(20)}`, icon.sizes, icon.src);
    sizes.add(`${icon.sizes} ${icon.purpose ?? 'any'}`);
  }
  for (const needed of ['192x192 any', '512x512 any', '512x512 maskable']) assert.ok(sizes.has(needed), needed);
});
