// Wording for the headline guess ("That's a cat!").
//
// Most labels take "a" or "an", but some Quick, Draw! category names are plural
// ("scissors") or uncountable ("lightning") and need different grammar. The
// sets cover all 345 dataset categories, not just this model's 30 classes, so
// the wording stays right if categories.txt is changed and the model retrained
// (tests/js/phrasing.test.mjs goes through the whole list).

const PLURAL = new Set([
  'binoculars',
  'drums',
  'eyeglasses',
  'flip flops',
  'grapes',
  'headphones',
  'matches',
  'pants',
  'peas',
  'pliers',
  'rollerskates',
  'scissors',
  'shorts',
  'stairs',
  'stitches',
]);

const UNCOUNTABLE = new Set([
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
]);

function article(name) {
  return /^([aeiou]|hour)/i.test(name) ? 'an' : 'a';
}

/** What the challenge asks for: "Draw a cat", "Draw scissors", "Draw The Eiffel Tower". */
export function request(name) {
  const key = name.toLowerCase();
  const bare = PLURAL.has(key) || UNCOUNTABLE.has(key) || key.startsWith('the ');
  return bare ? `Draw ${name}` : `Draw ${article(name)} ${name}`;
}

/**
 * Text to put before and after the label for a guess with the given probability.
 * The label itself is rendered separately so the page can highlight it.
 *
 * `settled` is false while the drawing is still changing (see steady.js). A
 * confident guess is then worded tentatively ("Looks like a cat…") and only
 * becomes "That’s a cat!" once it has settled.
 *
 * When `named` is false in the result, `before` is the whole sentence and the
 * label is not shown.
 */
export function headline(name, probability, { settled = true, unknown = false } = {}) {
  // `unknown`: the top guess is the model's "something else" output, meaning
  // the drawing is none of the things it knows (or not yet).
  if (unknown) {
    return { before: settled ? 'Hmm, I don’t know that one.' : 'Keep drawing…', after: '', named: false };
  }
  const key = name.toLowerCase();
  const plural = PLURAL.has(key);
  // Proper names such as "The Eiffel Tower" already carry their article.
  const bare = plural || UNCOUNTABLE.has(key) || key.startsWith('the ');

  if (!settled) {
    // Below 30% the top label changes from frame to frame, so it is not named.
    if (probability < 0.3) return { before: 'Keep drawing…', after: '', named: false };
    return { before: bare ? 'Looks like ' : `Looks like ${article(name)} `, after: '…', named: true };
  }
  if (probability >= 0.8) {
    if (plural) return { before: 'Those are ', after: '!' };
    return { before: bare ? 'That’s ' : `That’s ${article(name)} `, after: '!' };
  }
  if (probability >= 0.3) {
    return { before: bare ? 'Maybe ' : `Maybe ${article(name)} `, after: '?' };
  }
  // Kept short, like every sentence here: the headline is one line (see style.css).
  return { before: 'Hmm… ', after: '?' };
}
