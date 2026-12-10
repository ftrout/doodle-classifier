# Doodle Classifier

**Live demo: <https://ftrout.github.io/doodle-classifier/>**

**Video tutorial: <https://youtu.be/AOCCOJv2NfI>**

Draw a doodle and a small neural network guesses what it is, live, with confidence bars. Everything runs in your browser, in the page's own JavaScript: there is no backend and no machine-learning library, the drawing never leaves the page, and after the first visit the page works offline (it can be installed as an app). The page can also challenge you to draw one of its things against a clock, or draw one itself for you to watch.

![Doodle Classifier demo: a drawn cat recognized as "cat"](docs/screenshot.jpg)

| | |
|---|---|
| Classes | 30 everyday things (cat, bicycle, pizza, …), plus a "something else" answer for everything it does not know |
| Model | 3-layer CNN, 174,847 parameters |
| Test accuracy | **91.93%** top-1 for the shipped model (95% interval 91.62 to 92.24; top-5 97.74%) |
| Model file | **173 KB** of 8-bit weights (682 KB as float32) |
| Runtime | none: the forward pass is under 200 lines of JavaScript in the page. A first visit downloads about 195 KB in all, compressed |
| Training | 26 minutes on 4 CPU threads, no GPU |

## How it works

```
Quick, Draw! bitmaps ─┐
   28x28, finished    ├─► PyTorch CNN ──► 8-bit weight file ──► forward pass in plain JavaScript
Quick, Draw! strokes ─┘     train.py          export.py                  docs/net.js
   cut short, rendered
```

1. **Data.** Google's [Quick, Draw! dataset](https://github.com/googlecreativelab/quickdraw-dataset) ships 28x28 grayscale bitmaps, one `.npy` file of roughly 100 MB per category. `doodle/download.py` reads each file's header and fetches only the rows it needs with HTTP Range requests: 10,000 for each of the 30 classes and 1,000 for each of the dataset's other 315 categories (615,000 bitmaps, about 480 MB). The rows are not simply the first ones in each file: they are 20 runs of consecutive rows (4 for the other categories), one at a seeded random place in each equal stretch of the first 40% of the file. Each class is split 8,000 / 1,000 / 1,000 into train, validation and test with a fixed seed.
2. **Unfinished drawings.** The page runs the model while you are still drawing, but every bitmap in the dataset is a finished drawing. `doodle/partials.py` therefore takes 3,000 stroke records per class, cuts each one off at two random points between 20% and 100% of its pen path, and renders what had been drawn by then exactly as the dataset renders a finished drawing (rescaled to fill the box, as the page does). A fresh random 30,000 of these 162,000 images join every training epoch, labelled as the thing they were on the way to becoming.
3. **Model.** `Conv(1→32) → Conv(32→64) → Conv(64→256)`, each followed by batch norm and ReLU, with max-pooling after the first two, then global average pooling, dropout and a linear layer. Trained for 10 epochs with AdamW, a one-cycle learning rate and label smoothing. Training images are randomly shifted, tilted by up to 20° and squeezed by up to 30% along one axis, because people do not draw as upright as the dataset's average.
4. **"Something else".** The model has a 31st output for drawings that are none of its classes, trained on some of every other Quick, Draw! category. See [Knowing what it doesn't know](#knowing-what-it-doesnt-know).
5. **Export.** `doodle/export.py` folds each batch norm into the convolution before it, which leaves three convolutions and one linear layer, and writes their weights to one small file, `docs/model/doodle.bin`: every weight as a signed byte, with one float32 scale per output channel to turn it back into a number. Only the storage is 8-bit. The arithmetic is ordinary float32, so the export needs no calibration images and the result does not depend on how a processor happens to add up integers. Before writing anything it runs the network both ways, with exact and with rounded weights, against PyTorch on 1,000 held-out images, and refuses to continue if they diverge. Beside the weights it writes one description of them, `docs/model/model.json`: the layers, the labels, the temperature, and the file's SHA-256.
6. **Browser.** `docs/` is a static page with no build step and no library. The network is computed by the page's own code, `docs/net.js` (see [No runtime](#no-runtime)), in a web worker, so that a prediction never takes time from the pen; the page asks for the next one as soon as the last is back. The page's Content-Security-Policy admits the site's own scripts and nothing else: no other host, no WebAssembly, no `eval`.

### No runtime

Earlier versions of this page ran the model with [ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/): a 15 MB WebAssembly runtime (about 4 MB compressed) to run a 190 KB model. But this network is three 3x3 convolutions, two max-poolings, an average and one matrix product, and that is under 200 lines of JavaScript. So the page now computes it itself, and a first visit downloads about 195 KB in all (compressed, as GitHub Pages sends it): the page, its scripts and the weights.

`docs/net.js` computes each convolution from the input's side: every input value is added, times its weights, to the nine output positions it reaches, and a value of zero is skipped. A doodle is mostly zeros (the black background at first, and after each ReLU every feature that did not fire), so about half of the multiplications are never done.

What this costs:

- **Speed.** A prediction takes about 8 ms (headless Chromium on the 4-core cloud machine this was developed on), where the WebAssembly runtime took under 1 ms. That is still far more predictions per second than a drawing needs, and because they are made in a worker (`docs/worker.js`) a slow phone gets fewer of them rather than a pen that lags. A browser that cannot start a worker from a module (Firefox before 114, Safari before 15) runs the same code on the page, and pauses between predictions to leave most of each frame to the pen.
- **Generality.** `net.js` computes this one shape of network. A different architecture means changing it and its Python twin together; with a runtime it was a one-file swap.

And how it is kept right:

- `doodle/runtime.py` is the same forward pass in NumPy, reading the same weight file. Every number under [Results](#results) is measured with it, on the bytes the page loads. The export checks it against PyTorch (largest logit difference 5.7e-6 before the weights are rounded).
- `docs/net.js` is tested against that reference on 150 real drawings (Test A below), and against a deliberately plain second implementation on random networks of several shapes (`tests/js/net.test.mjs`).
- `docs/selftest.html` repeats the comparison in the browser you open it with, through the worker and without it.

### Matching the training data in the browser

A model like this is only as good as the match between what it was trained on and what the page feeds it. Rather than approximating the dataset's look from canvas pixels, `docs/preprocess.js` re-implements the renderer Google used to produce the bitmaps ([published in the dataset's issue tracker](https://github.com/googlecreativelab/quickdraw-dataset/issues/19#issuecomment-402247262)):

1. Record the pen strokes as points (not pixels).
2. Move the drawing to the origin and scale it so its longest side is 255.
3. Simplify each stroke with Ramer–Douglas–Peucker, ε = 2.
4. Center it in a 256 box and stroke it with a 16-unit round pen on a 304-unit square (24 units of margin on each side).
5. Scale to 28x28 with antialiasing: white ink (1.0) on black (0.0).

Because the pen width is tied to the drawing's own size, a small doodle in the corner and a large one filling the canvas produce the same model input. The rasterizer is plain JavaScript arithmetic rather than canvas drawing, so it behaves identically in every browser and in Node, where the tests run it. The demo shows the resulting 28x28 image under the canvas.

This is tested with real dataset drawings (`npm test`, and `docs/selftest.html` for the same checks inside a real browser, under the same Content-Security-Policy as the demo):

| Check | Result |
|---|---|
| Stroke records rendered by the JS rasterizer vs. the official bitmap of the same drawing | mean pixel error 0.55 / 255 (worst drawing 1.39 / 255) |
| **Test A.** Official bitmaps → JS forward pass: same output as the Python reference? | 150 of 150 identical top-1, largest logit difference 7.6e-6 |
| **Test B.** Official strokes → full JS drawing path → model: same top-1 as Python on the official bitmap? | 149 of 150 identical top-1 (99.3%) |

### A guess that doesn't flicker

Running the model on every frame is easy; making the result pleasant to watch is not. A half-finished drawing often looks like something else for a moment: the first wheel of a bicycle is a perfect moon. Shown raw, the headline changes about 19 times per drawing and, at some point, states a wrong answer as fact in 34.1% of drawings.

Two things work on this. Training on unfinished drawings (step 2 above) makes the model itself less sure of a half-drawn thing: the same network trained on finished drawings only states a wrong answer in 42.9% of drawings ([`reports/finished_only/probe.json`](reports/finished_only/probe.json)). And `docs/steady.js` calms what is left without touching the model's output:

- the probabilities behind the bars are smoothed over time (half-life 180 ms), so one odd frame cannot swing them;
- while the pen is moving the headline is tentative ("Looks like a cat…", or just "Keep drawing…" when nothing reaches 30%);
- only when the pen has been up for 0.8 s and the top guess has stopped changing does the page commit: "That’s a cat!" at 80% or more, "Maybe a cat?" below that;
- a drawing changed with the pen up (**Undo**) starts that wait again, so the page never states its answer to the drawing that was there a moment ago.

Measured by replaying 1,500 real drawings at the speed they were drawn (`tools/probe.mjs`, see [Results](#what-a-visitor-experiences)), a wrong answer is now stated as fact in 3.0% of drawings, and the headline changes 6 times per drawing instead of 19. The price is that the final "That’s a …!" arrives 0.8 s after the last stroke.

Of the two, `steady.js` does most of the work a visitor sees. With it, the network trained on finished drawings only states a wrong answer in 4.5% of drawings, which 1,500 drawings cannot tell apart from 3.0%. What the unfinished drawings buy is a model that needs less covering for: fewer wrong statements before the page's patience is applied, at the cost of a raw output that crosses the wording thresholds more often (19 changes per drawing against 11).

### A challenge, an example, a closer look

The page is more than a pad and five bars:

- **A challenge.** Press one of the 30 things, or **Challenge me** for one picked at random, and the page asks for it: "Draw a bicycle". The clock starts with the first stroke and gives twenty seconds. The challenge is won the moment the thing is the model's top guess at 50% or more, measured on the steadied guess described above, so that one lucky frame is not enough and nobody has to stop drawing and wait. Things drawn this way are ticked in the list, and **Next** asks for one that is not. The rules are a small state machine with no page and no timer in it (`docs/challenge.js`), tested on their own.
- **An example.** On an empty pad, **Watch an example** draws one of the things stroke by stroke, as a hand would, while the model guesses along. It shows what the page does to someone who has not drawn yet, and to someone who cannot draw with a pointer at all. The drawings are real ones from the dataset, one per thing: of the fixture's five, the one the shipped model is surest of (`docs/examples.json`, written by `npm run examples`; a test fails if the model stops recognizing any of them). With reduced motion asked for, the drawing appears at once.
- **Undo and Redo**, with Ctrl+Z and Ctrl+Shift+Z (or Ctrl+Y). Undo also brings back a drawing that **Clear** took off the pad, or that a new challenge did: Clear is next to Redo, and a thing in the list is one press from a challenge. Where the pad is too small for three names, the buttons show icons.
- **What the model sees.** The small picture beside the buttons is the 28x28 input itself. Pressing it shows it large, with its caption beside it on a screen too short to have it below (a phone held sideways); a press anywhere closes it.
- **Before the first stroke** there are no bars, only a line saying what will be there. And "something else" is drawn apart from the things in the bars: it is not one of them.
- **For keyboards, large text and touch.** A challenge button that goes away when pressed hands the keyboard's focus to one that is still there. Rows and labels grow with the browser's text size rather than cut their letters. Hover colours are for pointers that hover, and do not stay on a button a finger tapped.
- **Installable.** `docs/manifest.webmanifest` and three icons (`npm run icons` draws them from the favicon) let a phone or computer install the page as an app. Offline use was already there.

### Knowing what it doesn't know

A 30-way classifier must answer with one of its 30 classes, however confident or wrong. Draw a dog and it will say "cat". A confidence cut-off does not fix this: in an earlier version of this model, a cut-off that kept 90% of the known drawings still let through about half of the unknown ones.

So the model has an extra output, trained on 800 drawings from each of 307 other Quick, Draw! categories (a fresh random 30,000 of those 245,600 per epoch). When that output wins, the page says "Hmm, I don’t know that one." Eight more categories (banana, clock, dog, door, face, hand, shoe, The Eiffel Tower) are kept out of training entirely, to measure how the model treats things it has truly never seen. (If you retrain with one of them as a class, it leaves this held-out set.)

Every known drawing the extra output claims is one the model can no longer get right, so there is a trade. After training, `doodle/train.py` handicaps the extra output just enough that it costs at most one point of validation accuracy on the real classes (`--other-max-cost`). At that setting it claims 3.1% of the test drawings of known classes, and catches 57% of drawings of unknown things.

### Percentages that mean what they say

Label smoothing makes the network under-confident: its raw top probability averages 83% on test drawings, while it is right 92% of the time. `doodle/export.py` fits a single temperature on validation images (0.68) and stores it in `model.json`; the page divides the logits by it before the softmax. On the test set this cuts the gap between stated confidence and actual accuracy (expected calibration error) from 8.5% to 1.5%. It does not change which answer comes first.

### One model, described once, kept for next time

The page reads `model/model.json` first. It names the model file, gives its SHA-256 and lists the labels, so the three can never come from different releases: the page asks for `model/doodle.bin?v=<start of the hash>`, checks the bytes it receives against the hash, and checks that the layers account for every byte of the file and end in as many outputs as there are labels. A copy that fails (a stale cache, a deploy caught half-way) is fetched once more past every cache; if that fails too, the page says so and offers **Try again** instead of running a model it cannot vouch for.

A service worker (`docs/sw.js`) then keeps what the page loaded. The page's own files still come from the network whenever there is one, exactly as without the worker, and from the kept copies when there is none: the demo works offline after one visit. The model, whose address changes whenever it does, is served from the kept copy straight away. If the browser will not store a copy (a full disk, storage switched off), the page still gets what the network sent, and only offline use is lost. For visitors who used an earlier version, the worker also deletes the copy of ONNX Runtime Web that version kept (15 MB) on their next visit.

## Results

Measured on the 30,000 held-out test images (1,000 per class), which are never used for training or model selection, with the weight file the page loads. The "something else" output counts as a wrong answer here. Ranges are 95% confidence intervals: with 30,000 test images, differences of a few tenths of a point are within the noise.

| Model | Top-1 accuracy | Size |
|---|---|---|
| PyTorch (fp32) | 91.94% | n/a |
| Batch norm folded in, float32 weights | 91.94% | 682 KB |
| **8-bit weights (shipped)** | **91.93%** (91.62 to 92.24) | **173 KB** |

**Run to run.** The interval above says how far this model's score could be from its true accuracy. A different question is how much a re-run of the whole recipe moves it. Three runs that differ only in seed (which also changes the split, so each is scored on its own test images; PyTorch checkpoints, before their weights are rounded to 8 bits) scored between 91.82% and 92.23% top-1, and recognized between 52.9% and 57.2% of unknown drawings ([`reports/seeds.json`](reports/seeds.json)). The shipped model is the seed-0 run. A difference smaller than that between two versions of this model means nothing, and unknown-drawing detection in particular moves by about 4 points on the seed alone.

![Confusion matrix](reports/confusion_matrix.png)

Most-confused pairs (errors in both directions, out of 2,000 test images per pair):

| Pair | Mistakes | Breakdown |
|---|---|---|
| bird ↔ airplane | 47 | bird→airplane: 31, airplane→bird: 16 |
| mushroom ↔ umbrella | 45 | mushroom→umbrella: 27, umbrella→mushroom: 18 |
| moon ↔ pizza | 44 | moon→pizza: 34, pizza→moon: 10 |
| key ↔ guitar | 43 | key→guitar: 27, guitar→key: 16 |
| tree ↔ mushroom | 42 | tree→mushroom: 28, mushroom→tree: 14 |
| mushroom ↔ light bulb | 38 | mushroom→light bulb: 19, light bulb→mushroom: 19 |
| tree ↔ flower | 29 | tree→flower: 11, flower→tree: 18 |
| star ↔ airplane | 29 | star→airplane: 8, airplane→star: 21 |

![Per-class accuracy](reports/per_class_accuracy.png)

Per-class accuracy ranges from 80.5% (bird) to 97.2% (bicycle). Birds are the hardest class: people draw them as anything from a flying "V" to a detailed side view (see [`reports/samples.png`](reports/samples.png)). The model gives up on 60 of the 1,000 test birds ("something else"), and airplane is the most common wrong class. The other frequent mix-ups are shapes that plausibly look alike at 28x28: a mushroom and an umbrella are both a dome on a stick, a tree drawn as a round crown on a trunk is a mushroom too, and a key and a guitar are both a round body with a long neck.

### How the page words a finished drawing

For test drawings of known classes, using the calibrated probabilities the page shows:

| The page says | Share of drawings | Right |
|---|---|---|
| "That’s a cat!" (80% or more) | 84.2% | 99.0% of the time (98.9 to 99.1) |
| "Maybe a cat?" (30–80%) | 12.1% | 69.6% (68.1 to 71.1) |
| "Hmm… cat?" (under 30%) | 0.7% | 32.1% (26.1 to 38.7) |
| "Hmm, I don’t know that one." | 3.1% | n/a |

### Drawings of things it has no class for

| | Recognized as unknown | Stated as a known class ("That’s a …!") |
|---|---|---|
| 307 categories it saw examples of (30,700 held-out drawings) | 56.8% (56.2 to 57.3) | 11.0% (10.6 to 11.3) |
| 8 categories never trained on (8,000 drawings) | 46.5% (45.4 to 47.6) | 12.2% (11.5 to 12.9) |

The rest get a hedged wrong guess ("Maybe a cat?"). With the extra output switched off, the same network states a known class for 23.0% and 25.9% of these drawings and, of course, recognizes none; it would also score 92.9% instead of 91.9% on the known classes, which is the one point the extra output is allowed to cost. The eight unseen categories vary a lot: a door is caught 97% of the time, a clock (which looks like the model's moon) 21%.

### What a visitor experiences

Test accuracy on dataset bitmaps is not quite what a visitor sees: they draw at an angle, and they watch the guess while they draw. `tools/probe.mjs` replays 1,500 real drawings (50 per class, with their original pen timestamps) through the page's own code and the shipped model. With 1,500 drawings the intervals are wider: about ±1.5 points around 90%, ±2 around 80%.

Finished drawings, top-1:

| Drawing | Accuracy |
|---|---|
| As drawn | 90.9% (89.4 to 92.3) |
| Mirrored | 90.2% |
| Tilted 10° | 90.1% |
| Tilted 20° | 86.6% |
| Tilted 30° | 72.2% |
| Stretched 1.5× wide / tall | 85.4% / 86.0% |

While drawing, at the speed each drawing was really made:

| | Model output shown raw | With `steady.js` (the page) |
|---|---|---|
| Drawings where a wrong answer was stated as fact at some point | 34.1% | 3.0% (2.2 to 4.0) |
| Headline changes per drawing | 18.9 | 5.8 |
| Final guess right and stated as fact | 81.6% | 81.6% (79.6 to 83.5) |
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
python -m doodle.export              # folds, rounds to 8 bits, checks against PyTorch, writes docs/model/
python -m doodle.evaluate            # the exported model: accuracy, confusion matrix and figures into reports/
```

The Linux-only line reads torch's version from `requirements.txt`, the one place it is written. `--no-deps` takes only the torch wheel from the PyTorch index; the next line then installs torch's own dependencies from PyPI, where they are current (the copies on the PyTorch index lag behind and miss security fixes).

Training took 26 minutes on the four CPU threads of the cloud machine this model was made on; `python -m doodle.train --epochs 8` is a quicker run. The download can be interrupted and run again: it skips the categories it already has, and a file is only given its final name once it is complete.

`evaluate` measures the exported weights (with the NumPy forward pass the page's JavaScript is tested against), not the checkpoint, and refuses to run if `docs/model/` was exported from a different checkpoint, so the numbers in `reports/` are always those of the file the page loads.

To change what the model recognizes, edit [`categories.txt`](categories.txt) (any of the dataset's [345 category names](all_categories.txt), spelled and capitalized as they are there; the download stops with the offending names otherwise), run `python -m doodle.make_fixture` to rebuild the test fixture, repeat the steps above, and run `npm run examples` to pick the page's example drawings again (the export stops and says so if the fixture was made for other classes). The page takes its list of things, and how many there are, from the exported `model.json`; bring the copy of that list in `docs/index.html` up to date as well (it is what the page shows before the model has arrived, and `npm test` fails while the two differ). Seeds are fixed, so a re-run on the same machine reproduces the same split and, on the same hardware and library versions, the same numbers.

## Tests

```bash
npm ci                 # dev-only: Playwright and Biome (install scripts are off, see .npmrc)
npm test               # forward pass, preprocessing parity, wording, guess steadying, challenge rules, examples, service worker and page integrity
npm run lint           # Biome: lint and formatting of the JavaScript

npx playwright install chromium
npm run test:browser   # the demo itself in headless Chromium

pip install -r requirements-dev.txt
ruff check doodle tests && ruff format --check doodle tests
python -m unittest discover -s tests/py   # no network or dataset needed
```

The JS tests need Node 22 or newer. Of the packages in `requirements.txt`, the Python tests need only NumPy; those that exercise training and export code are skipped when PyTorch is not installed.

The browser tests open the demo and `selftest.html` in Chromium and fail on any console error or failed request. They draw a dataset drawing with the pointer and check that it is recognized and announced, that Undo makes the page take its answer back and Redo brings the drawing back, that Undo brings back what Clear or a new challenge took off the pad, that an example is drawn on the pad and named by the model (and stops where it is when someone draws over it, and says so when it cannot be loaded), that a challenge waits for the first stroke, is won by drawing the thing and lost after twenty seconds on the page's clock, that the keyboard's focus stays on a button through a challenge, that large text is not cut off and a tapped button keeps no hover colour, that the model's view can be shown large and fits the screen of a phone held sideways, that the pad is redrawn sharp when a zoom changes the screen's density, that the buttons fit under the pad at every size, that a first visit downloads under 300 KB, that a second visit works with the network switched off (examples included), that the model gives the same answers in a worker and without one, that what an earlier version kept for ONNX Runtime is deleted, that a model file which does not match `model.json` is refused and can be retried (with the reason and the button on the first screen of a small phone), that a pen which leaves the pad does not change what the model is shown, that a headline too long for its line is set smaller rather than cut off, that nothing on the page moves while it loads (at four screen sizes, through a slow download, until the page says it works offline), and that a 6,000-point scribble does not stop the page from keeping up with the pen.

`python -m doodle.export` runs the parity check against PyTorch as part of every export. The GitHub Actions workflow in [`.github/workflows/smoke.yml`](.github/workflows/smoke.yml) runs the linters, the JS tests against the committed model, the browser tests and the Python unit tests, then renders a few unfinished drawings, trains for one epoch on a tiny subset, exports, checks parity, evaluates, and runs the JS tests again against that fresh model.

A second workflow, [`.github/workflows/codeql.yml`](.github/workflows/codeql.yml), runs GitHub's CodeQL static analysis on the JavaScript, the Python and the workflow files, on every pull request, on `main` and once a week. Its findings are listed under the repository's Security tab, in Code scanning.

To reproduce the visitor-experience numbers:

```bash
python -m doodle.fetch_timed   # 50 timestamped drawings per class, about 5 MB into data/timed/
npm run probe                  # writes reports/probe.json; about 25 minutes
```

The comparison with a network trained on finished drawings only ([`reports/finished_only/`](reports/finished_only/)) is the same pipeline with one option changed and its output kept out of `docs/`:

```bash
python -m doodle.train --partial-per-epoch 0 --out checkpoints/finished_only.pt
python -m doodle.export --checkpoint checkpoints/finished_only.pt --out-dir build/finished_only/model
python -m doodle.evaluate --checkpoint checkpoints/finished_only.pt --model-dir build/finished_only/model --out-dir reports/finished_only
node tools/probe.mjs --model-dir build/finished_only/model --out reports/finished_only/probe.json
```

The run-to-run spread is two more training runs and one command:

```bash
python -m doodle.train --seed 1 --out checkpoints/seed1.pt
python -m doodle.train --seed 2 --out checkpoints/seed2.pt
python -m doodle.seeds checkpoints/model.pt checkpoints/seed1.pt checkpoints/seed2.pt   # writes reports/seeds.json
```

`npm run screenshots` redraws `docs/screenshot.jpg` and `docs/social.jpg` from the page as it is now, `npm run examples` writes `docs/examples.json`, and `npm run icons` draws the app icons.

## Repository layout

```
categories.txt        the 30 class names; line order is the class index
all_categories.txt    the dataset's 345 category names (the rest feed "something else")
doodle/               Python: download, partials, train, export, evaluate, seeds, reference rasterizer and forward pass
docs/                 the static demo (GitHub Pages root)
  app.js              the page: drawing, loading and checking the model, the prediction loop, challenge and example
  challenge.js        the rules of the challenge: a thing to draw, twenty seconds, won or lost
  net.js              the network's forward pass, shared by the page and the tests
  engine.js           runs net.js in a worker, or on the page where there cannot be one
  worker.js           the worker: strokes in, model input and outputs back
  preprocess.js       strokes → 28x28 model input, shared by the page and the tests
  steady.js           smooths the live guess and decides when it has settled
  phrasing.js         wording of the headline guess
  sw.js               service worker: keeps the page and the model for later visits and offline
  examples.json       one dataset drawing of each thing, for "Watch an example"
  manifest.webmanifest, icon-*.png   what a phone or computer needs to install the page as an app
  model/              shipped weights, model.json (layers, labels, calibration, hash) and the parity fixture
reports/              metrics and figures from the last full run
tests/                Node tests (js/), browser tests (browser/), Python unit tests (py/), the stroke/bitmap fixture
tools/probe.mjs       replays timed drawings through the page's code
tools/screenshots.mjs redraws the README and social images from the live page
tools/examples.mjs    picks the example drawings from the fixture (the ones the model is surest of)
tools/icons.mjs       draws the app icons from docs/favicon.svg
```

## Limitations

- "Something else" catches 57% of the drawings it should, and 46% for categories it was never shown. The rest still get the nearest known class, usually hedged, sometimes not: a plain circle is a moon as far as the model is concerned, and the letter A is a house. More data did not visibly help: the previous version of this model was trained on a third as many drawings of other categories (320 per category instead of 1,000) and caught the same 57% of these test drawings, and re-runs of the current recipe land between 53% and 57%. It looks like a limit of a network this small looking at 28x28 pixels, and of the one point of accuracy the extra output is allowed to cost.
- Accuracy falls with tilt: 87% at 20° and 72% at 30°, against 91% upright.
- A guess shown while you are still drawing is about the drawing so far, and can be wrong until the last stroke.
- A challenge is won when the model sees the thing, not when a person would. A drawing the model mistakes for the thing wins, and a good drawing it does not recognize loses.
- Drawing needs a pointer. With a keyboard alone the page can be watched (the example) but not drawn on.
- Training samples the first 40% of each category file; the rest is reserved for measurement or not used.
- Quick, Draw! includes drawings the original game did not recognize, so some test images are scribbles that no model could label; that puts a ceiling on accuracy.
- The forward pass is written for this one shape of network and is several times slower than a WebAssembly runtime (see [No runtime](#no-runtime)). Both are fine for a network this small; neither would be for a much larger one.
- The repository's history still holds the copies of ONNX Runtime Web that earlier versions served (about 15 MB each).

## Attribution and license

Training data and the drawings in `tests/fixtures/`, `docs/model/parity_fixture.json` and `docs/examples.json` come from the [Quick, Draw! dataset](https://github.com/googlecreativelab/quickdraw-dataset), made available by Google, Inc. under the [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/) license. The trained model in `docs/model/` is derived from that data, and [`all_categories.txt`](all_categories.txt) is the dataset's category list.

The code in this repository is released under the [MIT License](LICENSE).
