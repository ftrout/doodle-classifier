// Grammar of the headline guess for every label the model can produce.

import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';

import { headline, request } from '../../docs/phrasing.js';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..');
const lines = async (name) => (await readFile(path.join(root, name), 'utf8')).split(/\r?\n/).filter(Boolean);
const categories = await lines('categories.txt');
const allCategories = await lines('all_categories.txt');

const sentence = (name, probability, options) => {
  const { before, after, named } = headline(name, probability, options);
  return named === false ? before : `${before}${name}${after}`;
};

test('countable labels take the right article', () => {
  assert.equal(sentence('cat', 0.9), 'That’s a cat!');
  assert.equal(sentence('umbrella', 0.9), 'That’s an umbrella!');
  assert.equal(sentence('ice cream', 0.9), 'That’s an ice cream!');
  assert.equal(sentence('hourglass', 0.9), 'That’s an hourglass!');
  assert.equal(sentence('bird', 0.4), 'Maybe a bird?');
});

test('plural labels are not given a singular article', () => {
  assert.equal(sentence('scissors', 0.9), 'Those are scissors!');
  assert.equal(sentence('eyeglasses', 0.85), 'Those are eyeglasses!');
  assert.equal(sentence('eyeglasses', 0.4), 'Maybe eyeglasses?');
});

test('uncountable labels and proper names get no article', () => {
  assert.equal(sentence('lightning', 0.97), 'That’s lightning!');
  assert.equal(sentence('lightning', 0.4), 'Maybe lightning?');
  assert.equal(sentence('The Eiffel Tower', 0.9), 'That’s The Eiffel Tower!');
});

test('low confidence asks to keep drawing', () => {
  assert.equal(sentence('pizza', 0.1), 'Hmm… pizza?');
});

test('a drawing still in progress is worded tentatively', () => {
  const drawing = { settled: false };
  assert.equal(sentence('cat', 0.95, drawing), 'Looks like a cat…');
  assert.equal(sentence('umbrella', 0.4, drawing), 'Looks like an umbrella…');
  assert.equal(sentence('scissors', 0.9, drawing), 'Looks like scissors…');
  assert.equal(sentence('lightning', 0.9, drawing), 'Looks like lightning…');
  assert.equal(sentence('pizza', 0.1, drawing), 'Keep drawing…', 'a wild guess is not named mid-drawing');
});

test('the "something else" output is never named as a guess', () => {
  assert.equal(sentence('something else', 0.9, { unknown: true }), 'Hmm, I don’t know that one.');
  assert.equal(sentence('something else', 0.9, { unknown: true, settled: false }), 'Keep drawing…');
});

test('only a settled guess is stated as fact', () => {
  for (const name of categories) {
    for (const probability of [0.99, 0.75, 0.4, 0.1]) {
      assert.doesNotMatch(sentence(name, probability, { settled: false }), /!/);
    }
    assert.match(sentence(name, 0.99), /!$/);
  }
});

test('no label this model knows produces "a/an" before a plural or uncountable noun', () => {
  for (const name of categories) {
    for (const probability of [0.9, 0.4]) {
      for (const settled of [true, false]) {
        const text = sentence(name, probability, { settled });
        assert.doesNotMatch(text, /\ban? (lightning|scissors|eyeglasses)\b/, text);
      }
    }
  }
});

test('every plural or uncountable name in the whole dataset is worded without "a/an"', () => {
  // So that the wording stays right when categories.txt is changed. Names
  // ending in "s" are plural unless listed here; the rest are checked by hand.
  const singularDespiteTheS = new Set([
    'bus',
    'cactus',
    'compass',
    'hourglass',
    'octopus',
    'rhinoceros',
    'school bus',
    'wine glass',
  ]);
  const uncountable = [
    'animal migration',
    'asparagus',
    'bread',
    'broccoli',
    'camouflage',
    'grass',
    'lightning',
    'rain',
    'toothpaste',
    'underwear',
    'yoga',
  ];
  assert.equal(allCategories.length, 345);
  for (const name of uncountable) assert.ok(allCategories.includes(name), `${name} is a dataset category`);
  for (const name of allCategories) {
    const plural = name.endsWith('s') && !singularDespiteTheS.has(name) && !uncountable.includes(name);
    const text = sentence(name, 0.9);
    if (plural) assert.equal(text, `Those are ${name}!`);
    else if (uncountable.includes(name) || name.startsWith('The ')) assert.equal(text, `That’s ${name}!`);
    else assert.match(text, /^That’s an? /, text);
    if (plural || uncountable.includes(name)) {
      assert.equal(sentence(name, 0.4), `Maybe ${name}?`);
      assert.equal(sentence(name, 0.9, { settled: false }), `Looks like ${name}…`);
    }
  }
});

test('a guess is only stated as fact at 80% or more', () => {
  assert.equal(sentence('cat', 0.8), 'That’s a cat!');
  assert.equal(sentence('cat', 0.79), 'Maybe a cat?');
  assert.equal(sentence('cat', 0.3), 'Maybe a cat?');
  assert.equal(sentence('cat', 0.29), 'Hmm… cat?');
});

test('the challenge asks for a thing with the same grammar', () => {
  assert.equal(request('cat'), 'Draw a cat');
  assert.equal(request('ice cream'), 'Draw an ice cream');
  assert.equal(request('scissors'), 'Draw scissors');
  assert.equal(request('lightning'), 'Draw lightning');
  assert.equal(request('The Eiffel Tower'), 'Draw The Eiffel Tower');
  for (const name of allCategories) {
    // The article, or its absence, is the one the headline uses for the same thing.
    const stated = sentence(name, 0.9)
      .replace(/^(That’s|Those are) /, '')
      .replace(/!$/, '');
    assert.equal(request(name), `Draw ${stated}`);
  }
});
