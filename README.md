# Doodle Classifier

**Live demo: <https://ftrout.github.io/doodle-classifier/>**

**Video tutorial: <https://youtu.be/AOCCOJv2NfI>**

Draw a doodle and a small neural network guesses what it is, live, with confidence bars. Everything runs in your browser: there is no backend, the drawing never leaves the page, and after the first visit the page works offline.

![Doodle Classifier demo: a drawn cat recognized as "cat"](docs/screenshot.jpg)

| | |
|---|---|
| Classes | 30 everyday things (cat, bicycle, pizza, …), plus a "something else" answer for everything it does not know |
| Model | 3-layer CNN, 174,847 parameters |
| Test accuracy | **91.87%** top-1 for the shipped int8 model (95% interval 91.56 to 92.18; top-5 97.74%) |
| Model file | **185 KB** (int8 ONNX; the fp32 export is 686 KB) |
| Training | 26 minutes on 4 CPU threads, no GPU |

## How it works

```
Quick, Draw! bitmaps ─┐
   28x28, finished    ├─► PyTorch CNN ──► ONNX (fp32) ──► int8 ONNX ──► ONNX Runtime Web
Quick, Draw! strokes ─┘     train.py       export.py      export.py       docs/app.js
   cut short, rendered
```

1. **Data.** Google's [Quick, Draw! dataset](https://github.com/googlecreativelab/quickdraw-dataset) ships 28x28 grayscale bitmaps, one `.npy` file of roughly 100 MB per category. `doodle/download.py` reads each file's header and fetches only the rows it needs with HTTP Range requests: 10,000 for each of the 30 classes and 1,000 for each of the dataset's other 315 categories (615,000 bitmaps, about 480 MB). The rows are not simply the first ones in each file: they are 20 runs of consecutive rows (4 for the other categories), one at a seeded random place in each equal stretch of the first 40% of the file. Each class is split 8,000 / 1,000 / 1,000 into train, validation and test with a fixed seed.
2. **Unfinished drawings.** The page runs the model while you are still drawing, but every bitmap in the dataset is a finished drawing. `doodle/partials.py` therefore takes 3,000 stroke records per class, cuts each one off at two random points between 20% and 100% of its pen path, and renders what had been drawn by then exactly as the dataset renders a finished drawing (rescaled to fill the box, as the page does). A fresh random 30,000 of these 162,000 images join every training epoch, labelled as the thing they were on the way to becoming.
3. **Model.** `Conv(1→32) → Conv(32→64) → Conv(64→256)`, each followed by batch norm and ReLU, with max-pooling after the first two, then global average pooling, dropout and a linear layer. Trained for 10 epochs with AdamW, a one-cycle learning rate and label smoothing. Training images are randomly shifted, tilted by up to 20° and squeezed by up to 30% along one axis, because people do not draw as upright as the dataset's average.
4. **"Something else".** The model has a 31st output for drawings that are none of its classes, trained on some of every other Quick, Draw! category. See [Knowing what it doesn't know](#knowing-what-it-doesnt-know).
5. **Export.** `doodle/export.py` exports to ONNX with the current (dynamo) PyTorch exporter, then quantizes activations to int8 and weights to 7 bits with ONNX Runtime's static quantization, calibrated on a random 1,000 training images in the mix the model was trained on (eight drawings of the classes to one of anything else). (With full 8-bit weights, ONNX Runtime's integer code on x86 processors without VNNI can overflow an intermediate sum, and the same model once gave different answers on two CI machines. 7-bit weights are ONNX Runtime's documented remedy and cost no accuracy here.) It then checks the ONNX models against PyTorch on 1,000 held-out images and refuses to write anything if they diverge. What it writes is the model file and one description of it, `docs/model/model.json`: the labels, the temperature, and the file's SHA-256.
6. **Browser.** `docs/` is a static page with no build step. [ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/) (WebAssembly) runs the model on every animation frame while you draw. Preprocessing and inference together take well under a millisecond per frame for an ordinary drawing; for a very long scribble, where preparing the image costs more than a few milliseconds, the page predicts less often instead of falling behind the pen. The runtime is served from the site itself (`docs/vendor/onnxruntime-web/`, an unchanged copy of the npm package), and the page's Content-Security-Policy admits the site's own files and nothing from any other host (see [Updating ONNX Runtime Web](#updating-onnx-runtime-web)).

### Matching the training data in the browser

A model like this is only as good as the match between what it was trained on and what the page feeds it. Rather than approximating the dataset's look from canvas pixels, `docs/preprocess.js` re-implements the renderer Google used to produce the bitmaps ([published in the dataset's issue tracker](https://github.com/googlecreativelab/quickdraw-dataset/issues/19#issuecomment-402247262)):

1. Record the pen strokes as points (not pixels).
2. Move the drawing to the origin and scale it so its longest side is 255.
3. Simplify each stroke with Ramer–Douglas–Peucker, ε = 2.
4. Center it in a 256 box and stroke it with a 16-unit round pen on a 304-unit square (24 units of margin on each side).
5. Scale to 28x28 with antialiasing: white ink (1.0) on black (0.0).

Because the pen width is tied to the drawing's own size, a small doodle in the corner and a large one filling the canvas produce the same model input. The rasterizer is plain JavaScript arithmetic rather than canvas drawing, so it behaves identically in every browser and in Node, where the tests run it. The demo shows the resulting 28x28 image under the canvas.

This is tested with real dataset drawings (`npm test`, and `docs/selftest.html` for the same checks inside a real browser; that page loads the same runtime under the same Content-Security-Policy as the demo):

| Check | Result |
|---|---|
| Stroke records rendered by the JS rasterizer vs. the official bitmap of the same drawing | mean pixel error 0.55 / 255 (worst drawing 1.39 / 255) |
| **Test A.** Official bitmaps → JS tensor code → ONNX Runtime: same output as Python? | 150 of 150 identical top-1, largest logit difference 5.0e-6 |
| **Test B.** Official strokes → full JS drawing path → model: same top-1 as Python on the official bitmap? | 150 of 150 identical top-1 (100.0%) |

### A guess that doesn't flicker

Running the model on every frame is easy; making the result pleasant to watch is not. A half-finished drawing often looks like something else for a moment: the first wheel of a bicycle is a perfect moon. Shown raw, the headline changes about 19 times per drawing and, at some point, states a wrong answer as fact in 34.5% of drawings.

Two things work on this. Training on unfinished drawings (step 2 above) makes the model itself less sure of a half-drawn thing: the same network trained on finished drawings only states a wrong answer in 42.3% of drawings ([`reports/finished_only/probe.json`](reports/finished_only/probe.json)). And `docs/steady.js` calms what is left without touching the model's output:

- the probabilities behind the bars are smoothed over time (half-life 180 ms), so one odd frame cannot swing them;
- while the pen is moving the headline is tentative ("Looks like a cat…", or just "Keep drawing…" when nothing reaches 30%);
- only when the pen has been up for 0.8 s and the top guess has stopped changing does the page commit: "That’s a cat!" at 80% or more, "Maybe a cat?" below that;
- a drawing changed with the pen up (**Undo**) starts that wait again, so the page never states its answer to the drawing that was there a moment ago.

Measured by replaying 1,500 real drawings at the speed they were drawn (`tools/probe.mjs`, see [Results](#what-a-visitor-experiences)), a wrong answer is now stated as fact in 3.0% of drawings, and the headline changes 6 times per drawing instead of 19. The price is that the final "That’s a …!" arrives 0.8 s after the last stroke.

Of the two, `steady.js` does most of the work a visitor sees. With it, the network trained on finished drawings only states a wrong answer in 4.1% of drawings, which 1,500 drawings cannot tell apart from 3.0%. What the unfinished drawings buy is a model that needs less covering for: fewer wrong statements before the page's patience is applied, at the cost of a raw output that crosses the wording thresholds more often (19 changes per drawing against 12).

### Knowing what it doesn't know

A 30-way classifier must answer with one of its 30 classes, however confident or wrong. Draw a dog and it will say "cat". A confidence cut-off does not fix this: in an earlier version of this model, a cut-off that kept 90% of the known drawings still let through about half of the unknown ones.

So the model has an extra output, trained on 800 drawings from each of 307 other Quick, Draw! categories (a fresh random 30,000 of those 245,600 per epoch). When that output wins, the page says "Hmm, I don’t know that one." Eight more categories (banana, clock, dog, door, face, hand, shoe, The Eiffel Tower) are kept out of training entirely, to measure how the model treats things it has truly never seen. (If you retrain with one of them as a class, it leaves this held-out set.)

Every known drawing the extra output claims is one the model can no longer get right, so there is a trade. After training, `doodle/train.py` handicaps the extra output just enough that it costs at most one point of validation accuracy on the real classes (`--other-max-cost`). At that setting it claims 3.2% of the test drawings of known classes, and catches 57% of drawings of unknown things.

### Percentages that mean what they say

Label smoothing makes the network under-confident: its raw top probability averages 83% on test drawings, while it is right 92% of the time. `doodle/export.py` fits a single temperature on validation images (0.68) and stores it in `model.json`; the page divides the logits by it before the softmax. On the test set this cuts the gap between stated confidence and actual accuracy (expected calibration error) from 8.5% to 1.4%. It does not change which answer comes first.

### One model, described once, kept for next time

The page reads `model/model.json` first. It names the model file, gives its SHA-256 and lists the labels, so the three can never come from different releases: the page asks for `model/doodle.onnx?v=<start of the hash>`, checks the bytes it receives against the hash, and checks that the model has as many outputs as there are labels. A copy that fails (a stale cache, a deploy caught half-way) is fetched once more past every cache; if that fails too, the page says so and offers **Try again** instead of running a model it cannot vouch for.

A service worker (`docs/sw.js`) then keeps what the page loaded. The page's own files still come from the network whenever there is one, exactly as without the worker, and from the kept copies when there is none: the demo works offline after one visit. The runtime and the model, which only change with a release, are served from the kept copies straight away; the runtime is checked against the server in the background, and a new release replaces the old one whole (script and WebAssembly together) for the next visit. Without this, GitHub Pages lets a browser reuse a file for only ten minutes, so every later visit went back to the server for a 4 MB runtime. It does nothing for the first visit, which still downloads it.

## Results

Measured on the 30,000 held-out test images (1,000 per class), which are never used for training or model selection, with the model file the page loads. The "something else" output counts as a wrong answer here. Ranges are 95% confidence intervals: with 30,000 test images, differences of a few tenths of a point are within the noise.

| Model | Top-1 accuracy | Size |
|---|---|---|
| PyTorch (fp32) | 91.94% | n/a |
| ONNX fp32 | 91.94% | 686 KB |
| **ONNX int8 (shipped)** | **91.87%** (91.56 to 92.18) | **185 KB** |

**Run to run.** The interval above says how far this model's score could be from its true accuracy. A different question is how much a re-run of the whole recipe moves it. Three runs that differ only in seed (which also changes the split, so each is scored on its own test images; PyTorch checkpoints, before quantization) scored between 91.82% and 92.23% top-1, and recognized between 52.9% and 57.2% of unknown drawings ([`reports/seeds.json`](reports/seeds.json)). The shipped model is the seed-0 run. A difference smaller than that between two versions of this model means nothing, and unknown-drawing detection in particular moves by about 4 points on the seed alone.

![Confusion matrix](reports/confusion_matrix.png)

Most-confused pairs (errors in both directions, out of 2,000 test images per pair):

| Pair | Mistakes | Breakdown |
|---|---|---|
| mushroom ↔ umbrella | 46 | mushroom→umbrella: 25, umbrella→mushroom: 21 |
| moon ↔ pizza | 44 | moon→pizza: 34, pizza→moon: 10 |
| tree ↔ mushroom | 43 | tree→mushroom: 30, mushroom→tree: 13 |
| bird ↔ airplane | 41 | bird→airplane: 32, airplane→bird: 9 |
| mushroom ↔ light bulb | 39 | mushroom→light bulb: 20, light bulb→mushroom: 19 |
| key ↔ guitar | 38 | key→guitar: 21, guitar→key: 17 |
| tree ↔ flower | 30 | tree→flower: 13, flower→tree: 17 |
| star ↔ airplane | 30 | star→airplane: 9, airplane→star: 21 |

![Per-class accuracy](reports/per_class_accuracy.png)

Per-class accuracy ranges from 79.5% (bird) to 96.8% (bicycle). Birds are the hardest class: people draw them as anything from a flying "V" to a detailed side view (see [`reports/samples.png`](reports/samples.png)). The model gives up on 67 of the 1,000 test birds ("something else"), and airplane is the most common wrong class. The other frequent mix-ups are shapes that plausibly look alike at 28x28: a mushroom and an umbrella are both a dome on a stick, a tree drawn as a round crown on a trunk is a mushroom too, and a key and a guitar are both a round body with a long neck.

### How the page words a finished drawing

For test drawings of known classes, using the calibrated probabilities the page shows:

| The page says | Share of drawings | Right |
|---|---|---|
| "That’s a cat!" (80% or more) | 84.0% | 99.0% of the time (98.9 to 99.1) |
| "Maybe a cat?" (30–80%) | 12.2% | 69.7% (68.1 to 71.1) |
| "Hmm… cat? Keep drawing." (under 30%) | 0.6% | 30.4% (24.3 to 37.2) |
| "Hmm, I don’t know that one." | 3.2% | n/a |

### Drawings of things it has no class for

| | Recognized as unknown | Stated as a known class ("That’s a …!") |
|---|---|---|
| 307 categories it saw examples of (30,700 held-out drawings) | 57.2% (56.6 to 57.7) | 10.8% (10.4 to 11.1) |
| 8 categories never trained on (8,000 drawings) | 46.8% (45.7 to 47.9) | 12.2% (11.5 to 12.9) |

The rest get a hedged wrong guess ("Maybe a cat?"). With the extra output switched off, the same network states a known class for 23.4% and 26.8% of these drawings and, of course, recognizes none; it would also score 92.9% instead of 91.9% on the known classes, which is the one point the extra output is allowed to cost. The eight unseen categories vary a lot: a door is caught 97% of the time, a clock (which looks like the model's moon) 20%.

### What a visitor experiences

Test accuracy on dataset bitmaps is not quite what a visitor sees: they draw at an angle, and they watch the guess while they draw. `tools/probe.mjs` replays 1,500 real drawings (50 per class, with their original pen timestamps) through the page's own code and the shipped model. With 1,500 drawings the intervals are wider: about ±1.5 points around 90%, ±2 around 80%.

Finished drawings, top-1:

| Drawing | Accuracy |
|---|---|
| As drawn | 90.9% (89.4 to 92.3) |
| Mirrored | 90.2% |
| Tilted 10° | 90.1% |
| Tilted 20° | 86.6% |
| Tilted 30° | 72.0% |
| Stretched 1.5× wide / tall | 85.6% / 85.9% |

While drawing, at the speed each drawing was really made:

| | Model output shown raw | With `steady.js` (the page) |
|---|---|---|
| Drawings where a wrong answer was stated as fact at some point | 34.5% | 3.0% (2.2 to 4.0) |
| Headline changes per drawing | 19.0 | 5.9 |
| Final guess right and stated as fact | 81.7% | 81.7% (79.6 to 83.5) |
| Time from last stroke to final headline (median) | 0 s | 0.84 s |

### Which drawings are used for what

No drawing serves two purposes. The three downloads of a category (bitmaps, simplified strokes, raw timed strokes) hold the same drawings in the same order, so position in the file keeps them apart:

| Part of each category's file | Used for |
|---|---|
| First 40% | bitmaps: training, validation and test splits |
| From 60% | the 50 timed drawings per class that `tools/probe.mjs` replays |
| From 75% | the stroke records cut short for unfinished-drawing training |

`python -m doodle.partials --check-regions` checks this against the dataset itself, by finding the bitmap of the first drawing of each stroke download.

Full numbers are in [`reports/metrics.json`](reports/metrics.json) and [`reports/probe.json`](reports/probe.json), the training log in [`reports/training_log.json`](reports/training_log.json), and the run-to-run spread in [`reports/seeds.json`](reports/seeds.json).

## Run the demo locally

```bash
python -m http.server 8000 --directory docs
```

Then open <http://localhost:8000>. Any static file server works; opening `index.html` straight from disk does not, because browsers block module scripts and `fetch` on `file://` pages. (On `localhost` the page installs its service worker too. While editing the page's own files that changes nothing, because those always come from the server first; a hard reload bypasses the worker altogether.)

## Retrain

Requires Python 3.11 or newer.

```bash
python -m venv .venv && source .venv/bin/activate
# Linux only: take the CPU-only torch wheel first, to avoid downloading the CUDA libraries
pip install --no-deps --index-url https://download.pytorch.org/whl/cpu "$(grep -m 1 '^torch==' requirements.txt)"
pip install -r requirements.txt

python -m doodle.download            # about 480 MB of bitmaps into data/
python -m doodle.partials            # unfinished drawings: about 140 MB more, a few minutes
python -m doodle.train --log reports/training_log.json   # writes checkpoints/model.pt
python -m doodle.export              # ONNX + int8, parity check, writes docs/model/
python -m doodle.evaluate            # the exported model: accuracy, confusion matrix and figures into reports/
```

The Linux-only line reads torch's version from `requirements.txt`, the one place it is written. `--no-deps` takes only the torch wheel from the PyTorch index; the next line then installs torch's own dependencies from PyPI, where they are current (the copies on the PyTorch index lag behind and miss security fixes).

Training took 26 minutes on the four CPU threads of the cloud machine this model was made on; `python -m doodle.train --epochs 8` is a quicker run. The download can be interrupted and run again: it skips the categories it already has, and a file is only given its final name once it is complete.

`evaluate` measures the exported model, not the checkpoint, and refuses to run if `docs/model/` was exported from a different checkpoint, so the numbers in `reports/` are always those of the file the page loads.

To change what the model recognizes, edit [`categories.txt`](categories.txt) (any of the dataset's [345 category names](all_categories.txt), spelled and capitalized as they are there; the download stops with the offending names otherwise), run `python -m doodle.make_fixture` to rebuild the test fixture, and repeat the steps above (the export stops and says so if the fixture was made for other classes). The page takes its list of things, and how many there are, from the exported `model.json`. Seeds are fixed, so a re-run on the same machine reproduces the same split and, on the same hardware and library versions, the same numbers.

## Tests

```bash
npm ci                 # dev-only: ONNX Runtime for Node, Playwright and Biome (install scripts are off, see .npmrc)
npm test               # preprocessing parity, headline wording, guess steadying and page integrity, against docs/model/
npm run lint           # Biome: lint and formatting of the JavaScript

npx playwright install chromium
npm run test:browser   # the demo itself in headless Chromium

pip install -r requirements-dev.txt
ruff check doodle tests && ruff format --check doodle tests
python -m unittest discover -s tests/py   # no network or dataset needed
```

The JS tests need Node 22 or newer. Of the packages in `requirements.txt`, the Python tests need only NumPy; those that exercise training and export code are skipped when PyTorch is not installed.

The browser tests open the demo and `selftest.html` in Chromium and fail on any console error or failed request. They draw a dataset drawing with the pointer and check that it is recognized and announced, that Undo makes the page take its answer back, that a second visit works with the network switched off, that a new runtime release replaces the kept one whole or not at all, that a model file which does not match `model.json` is refused and can be retried, and that a 6,000-point scribble does not stop the page from keeping up with the pen.

`python -m doodle.export` runs the ONNX/PyTorch parity check as part of every export. The GitHub Actions workflow in [`.github/workflows/smoke.yml`](.github/workflows/smoke.yml) runs the linters, the JS tests against the committed model, the browser tests and the Python unit tests, then renders a few unfinished drawings, trains for one epoch on a tiny subset, exports, checks parity, evaluates, and runs the JS tests again against that fresh model. Its first step prints the runner's processor, because quantized inference takes different code paths on different x86 CPUs and a failure should be traceable to hardware.

A second workflow, [`.github/workflows/codeql.yml`](.github/workflows/codeql.yml), runs GitHub's CodeQL static analysis on the JavaScript, the Python and the workflow files, on every pull request, on `main` and once a week. Its findings are listed under the repository's Security tab, in Code scanning.

To reproduce the visitor-experience numbers:

```bash
python -m doodle.fetch_timed   # 50 timestamped drawings per class, about 5 MB into data/timed/
npm run probe                  # writes reports/probe.json
```

The comparison with a network trained on finished drawings only ([`reports/finished_only/`](reports/finished_only/)) is the same pipeline with one option changed and its output kept out of `docs/`:

```bash
python -m doodle.train --partial-per-epoch 0 --out checkpoints/finished_only.pt
python -m doodle.export --checkpoint checkpoints/finished_only.pt --build-dir build/finished_only --out-dir build/finished_only/model
python -m doodle.evaluate --checkpoint checkpoints/finished_only.pt --model-dir build/finished_only/model --out-dir reports/finished_only
node tools/probe.mjs --model-dir build/finished_only/model --out reports/finished_only/probe.json
```

The run-to-run spread is two more training runs and one command:

```bash
python -m doodle.train --seed 1 --out checkpoints/seed1.pt
python -m doodle.train --seed 2 --out checkpoints/seed2.pt
python -m doodle.seeds checkpoints/model.pt checkpoints/seed1.pt checkpoints/seed2.pt   # writes reports/seeds.json
```

`npm run screenshots` redraws `docs/screenshot.jpg` and `docs/social.jpg` from the page as it is now.

## Updating ONNX Runtime Web

The page serves its own copy of the runtime from `docs/vendor/onnxruntime-web/`: three files from the npm package's `dist/` folder, unchanged, and their license. The version is written in one place, the exact `onnxruntime-web` pin in `package.json`. Dependabot proposes `onnxruntime-web` and `onnxruntime-node` together; its pull request fails `npm test` until the copies are refreshed, which is the point of the check and takes one more commit on that branch:

```bash
npm install --save-dev --save-exact onnxruntime-web@VERSION onnxruntime-node@VERSION   # not needed on a Dependabot branch
npm run vendor   # copies the files into docs/vendor/onnxruntime-web/
npm test && npm run test:browser
```

npm checks the package against the hash in `package-lock.json` when it installs it. `npm test` fails while the copies differ from the installed package, if either page loads anything from another host, or if a Content-Security-Policy admits more than the site itself; the browser tests fail on anything the new runtime prints to the console.

## Repository layout

```
categories.txt        the 30 class names; line order is the class index
all_categories.txt    the dataset's 345 category names (the rest feed "something else")
doodle/               Python: download, partials, train, export, evaluate, seeds, reference rasterizer
docs/                 the static demo (GitHub Pages root)
  app.js              the page: drawing, loading and checking the model, the prediction loop
  preload.js          starts the runtime's download early on a first visit
  preprocess.js       strokes → 28x28 model input, shared by the page and the tests
  steady.js           smooths the live guess and decides when it has settled
  phrasing.js         wording of the headline guess
  sw.js               service worker: keeps the page, runtime and model for later visits and offline
  model/              shipped ONNX model, model.json (labels, calibration, hash) and the parity fixture
  vendor/             ONNX Runtime Web, copied from node_modules by `npm run vendor`
reports/              metrics and figures from the last full run
tests/                Node tests (js/), browser tests (browser/), Python unit tests (py/), the stroke/bitmap fixture
tools/probe.mjs       replays timed drawings through the page's code
tools/screenshots.mjs redraws the README and social images from the live page
tools/vendor-ort.mjs  copies ONNX Runtime Web into docs/vendor/
```

## Limitations

- "Something else" catches 57% of the drawings it should, and 47% for categories it was never shown. The rest still get the nearest known class, usually hedged, sometimes not: a plain circle is a moon as far as the model is concerned, and the letter A is a house. More data did not visibly help: the previous version of this model was trained on a third as many drawings of other categories (320 per category instead of 1,000) and caught the same 57% of these test drawings, and re-runs of the current recipe land between 53% and 57%. It looks like a limit of a network this small looking at 28x28 pixels, and of the one point of accuracy the extra output is allowed to cost.
- Accuracy falls with tilt: 87% at 20° and 72% at 30°, against 91% upright.
- A guess shown while you are still drawing is about the drawing so far, and can be wrong until the last stroke.
- Training samples the first 40% of each category file; the rest is reserved for measurement or not used.
- Quick, Draw! includes drawings the original game did not recognize, so some test images are scribbles that no model could label; that puts a ceiling on accuracy.
- ONNX Runtime Web's WebAssembly runtime (15 MB, about 4 MB compressed) is far larger than the model itself, and a first visit has to download it. The page starts that download before anything else and you can draw while it loads; later visits use the kept copy. A forward pass written by hand for this one network would remove the download, at the price of maintaining it; the runtime is what makes swapping in a different model a one-file change.
- The runtime's files are committed to the repository (GitHub Pages serves `docs/` as it is), so each runtime update adds about 15 MB to the repository's history.

## Attribution and license

Training data and the drawings in `tests/fixtures/` and `docs/model/parity_fixture.json` come from the [Quick, Draw! dataset](https://github.com/googlecreativelab/quickdraw-dataset), made available by Google, Inc. under the [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/) license. The trained model in `docs/model/` is derived from that data, and [`all_categories.txt`](all_categories.txt) is the dataset's category list.

The code in this repository is released under the [MIT License](LICENSE).
