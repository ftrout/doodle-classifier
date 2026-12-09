# Doodle Classifier

**Live demo: <https://ftrout.github.io/doodle-classifier/>**

**Video tutorial: <https://youtu.be/AOCCOJv2NfI>**

Draw a doodle and a small neural network guesses what it is, live, with confidence bars. Everything runs in your browser: there is no backend, and the drawing never leaves the page.

<!-- Screenshot / GIF slot: replace docs/screenshot.jpg with a better capture or a GIF of someone drawing. -->
![Doodle Classifier demo: a drawn cat recognized as "cat"](docs/screenshot.jpg)

| | |
|---|---|
| Classes | 30 everyday things (cat, bicycle, pizza, …), plus a "something else" answer for everything it does not know |
| Model | 3-layer CNN, 174,847 parameters |
| Test accuracy | **92.16%** top-1 for the shipped int8 model (92.03% in PyTorch, where top-5 is 97.70%) |
| Model file | **185 KB** (int8 ONNX; the fp32 export is 686 KB) |
| Training | 13.9 minutes on a laptop CPU (Apple silicon, 8 threads, no GPU) |

## How it works

```
Quick, Draw! bitmaps ──► PyTorch CNN ──► ONNX (fp32) ──► int8 ONNX ──► ONNX Runtime Web
   28x28, 30 classes       train.py        export.py      export.py       docs/app.js
```

1. **Data.** Google's [Quick, Draw! dataset](https://github.com/googlecreativelab/quickdraw-dataset) ships 28x28 grayscale bitmaps, one `.npy` file of roughly 100 MB per category. `doodle/download.py` reads each file's header and fetches only the first rows with an HTTP Range request: 10,000 for each of the 30 classes, and 320 for each of the dataset's other 315 categories (about 315 MB in total). Each class is split 8,000 / 1,000 / 1,000 into train, validation and test with a fixed seed.
2. **Model.** `Conv(1→32) → Conv(32→64) → Conv(64→256)`, each followed by batch norm and ReLU, with max-pooling after the first two, then global average pooling, dropout and a linear layer. Trained for 10 epochs with AdamW, a one-cycle learning rate and label smoothing. Training images are randomly shifted, tilted by up to 20° and squeezed by up to 30% along one axis, because people do not draw as upright as the dataset's average.
3. **"Something else".** The model has a 31st output for drawings that are none of its classes, trained on a little of every other Quick, Draw! category. See [Knowing what it doesn't know](#knowing-what-it-doesnt-know).
4. **Export.** `doodle/export.py` exports to ONNX with the current (dynamo) PyTorch exporter, then quantizes activations to int8 and weights to 7 bits with ONNX Runtime's static quantization, calibrated on 1,000 training images. (With full 8-bit weights, ONNX Runtime's integer code on x86 processors without VNNI can overflow an intermediate sum, and the same model once gave different answers on two CI machines. 7-bit weights are ONNX Runtime's documented remedy and cost no accuracy here.) It then checks the ONNX models against PyTorch on 1,000 held-out images and refuses to write anything if they diverge.
5. **Browser.** `docs/` is a static page with no build step. [ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/) (WebAssembly) runs the model on every animation frame while you draw. Preprocessing and inference together take well under a millisecond per frame (about 0.1 ms and 0.5 ms on the laptop used here). The runtime is served from the site itself (`docs/vendor/onnxruntime-web/`, an unchanged copy of the npm package), and the page's Content-Security-Policy admits the site's own files and nothing from any other host (see [Updating ONNX Runtime Web](#updating-onnx-runtime-web)).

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
| **Test A.** Official bitmaps → JS tensor code → ONNX Runtime: same output as Python? | 150 of 150 identical top-1, largest logit difference 4.9e-6 (same in Node and in the browser's WASM runtime) |
| **Test B.** Official strokes → full JS drawing path → model: same top-1 as Python on the official bitmap? | 149 of 150 identical top-1 (99.3%) |

### A guess that doesn't flicker

Running the model on every frame is easy; making the result pleasant to watch is not. A half-finished drawing often looks like something else for a moment: the first wheel of a bicycle is a perfect moon. Shown raw, the headline changes about 12 times per drawing and, at some point, states a wrong answer as fact in 44.5% of drawings.

`docs/steady.js` calms this down without touching the model's output:

- the probabilities behind the bars are smoothed over time (half-life 180 ms), so one odd frame cannot swing them;
- while the pen is moving the headline is tentative ("Looks like a cat…", or just "Keep drawing…" when nothing reaches 30%);
- only when the pen has been up for 0.8 s and the top guess has stopped changing does the page commit: "That’s a cat!" at 80% or more, "Maybe a cat?" below that.

Measured by replaying 1,500 real drawings at the speed they were drawn (`tools/probe.mjs`, see [Results](#what-a-visitor-experiences)), a wrong answer is now stated as fact in 3.9% of drawings, and the headline changes 5 times per drawing instead of 12. The price is that the final "That’s a …!" arrives 0.8 s after the last stroke.

### Knowing what it doesn't know

A 30-way classifier must answer with one of its 30 classes, however confident or wrong. Draw a dog and it will say "cat". A confidence cut-off does not fix this: in an earlier version of this model, a cut-off that kept 90% of the known drawings still let through about half of the unknown ones.

So the model has an extra output, trained on 320 drawings from each of 307 other Quick, Draw! categories (a fresh random 30,000 of them per epoch). When that output wins, the page says "Hmm, I don’t know that one." Eight more categories (banana, clock, dog, door, face, hand, shoe, The Eiffel Tower) are kept out of training entirely, to measure how the model treats things it has truly never seen. (If you retrain with one of them as a class, it leaves this held-out set.)

Every known drawing the extra output claims is one the model can no longer get right, so there is a trade. After training, `doodle/train.py` handicaps the extra output just enough that it costs at most one point of validation accuracy on the real classes (`--other-max-cost`). At that setting it claims 2.8% of the test drawings of known classes, and catches 59% of drawings of unknown things.

### Percentages that mean what they say

Label smoothing makes the network under-confident: its raw top probability averages 84% on test drawings, while it is right 92% of the time. `doodle/export.py` fits a single temperature on validation images (0.70) and stores it in `model_info.json`; the page divides the logits by it before the softmax. On the test set this cuts the gap between stated confidence and actual accuracy (expected calibration error) from 8.4% to 1.4%. It does not change which answer comes first.

## Results

Measured on the 30,000 held-out test images (1,000 per class), which are never used for training or model selection. The "something else" output counts as a wrong answer here.

| Model | Top-1 accuracy | Size |
|---|---|---|
| PyTorch (fp32) | 92.03% | n/a |
| ONNX fp32 | 92.03% | 686 KB |
| **ONNX int8 (shipped)** | **92.16%** | **185 KB** |

![Confusion matrix](reports/confusion_matrix.png)

Most-confused pairs (errors in both directions, out of 2,000 test images per pair):

| Pair | Mistakes | Breakdown |
|---|---|---|
| mushroom ↔ umbrella | 53 | mushroom→umbrella: 31, umbrella→mushroom: 22 |
| bird ↔ airplane | 49 | bird→airplane: 38, airplane→bird: 11 |
| moon ↔ pizza | 39 | moon→pizza: 25, pizza→moon: 14 |
| key ↔ guitar | 38 | key→guitar: 20, guitar→key: 18 |
| tree ↔ flower | 37 | tree→flower: 18, flower→tree: 19 |
| mushroom ↔ light bulb | 37 | mushroom→light bulb: 12, light bulb→mushroom: 25 |
| cat ↔ bird | 34 | cat→bird: 15, bird→cat: 19 |
| star ↔ airplane | 33 | star→airplane: 10, airplane→star: 23 |

![Per-class accuracy](reports/per_class_accuracy.png)

Per-class accuracy ranges from 80.1% (bird) to 97.4% (house). Birds are the hardest class: people draw them as anything from a flying "V" to a detailed side view (see [`reports/samples.png`](reports/samples.png)), and airplane is the most common wrong answer. The other frequent mix-ups are shapes that plausibly look alike at 28x28: a mushroom and an umbrella are both a dome on a stick, and a key and a guitar are both a round body with a long neck.

### How the page words a finished drawing

For test drawings of known classes, using the calibrated probabilities the page shows:

| The page says | Share of drawings | Right |
|---|---|---|
| "That’s a cat!" (80% or more) | 83.7% | 98.9% of the time |
| "Maybe a cat?" (30–80%) | 12.7% | 70.8% |
| "Hmm… cat? Keep drawing." (under 30%) | 0.8% | 28.3% |
| "Hmm, I don’t know that one." | 2.8% | n/a |

### Drawings of things it has no class for

| | Recognized as unknown | Stated as a known class ("That’s a …!") |
|---|---|---|
| 307 categories it saw examples of (9,824 held-out drawings) | 58.6% | 10.8% |
| 8 categories never trained on (2,560 drawings) | 50.4% | 13.0% |

The rest get a hedged wrong guess ("Maybe a cat?"). With the extra output switched off, the same network states a known class for 23.0% and 30.6% of these drawings and, of course, recognizes none; it would also score 93.0% instead of 92.0% on the known classes, which is the one point the extra output is allowed to cost. The eight unseen categories vary a lot: a door is caught 98% of the time, a clock (which looks like the model's moon) 27%.

### What a visitor experiences

Test accuracy on dataset bitmaps is not quite what a visitor sees: they draw at an angle, and they watch the guess while they draw. `tools/probe.mjs` replays 1,500 real drawings (50 per class, with their original pen timestamps, taken from a part of the dataset far from the training rows) through the page's own code and the shipped model.

Finished drawings, top-1:

| Drawing | Accuracy |
|---|---|
| As drawn | 91.3% |
| Mirrored | 90.5% |
| Tilted 10° | 90.6% |
| Tilted 20° | 86.9% |
| Tilted 30° | 73.2% |
| Stretched 1.5× wide / tall | 86.8% / 86.9% |

An earlier, smaller model trained without the tilt and squeeze augmentation scored 82.2% at 20° and 62.3% at 30°, and about the same as this one on stretched drawings.

While drawing, at the speed each drawing was really made:

| | Model output shown raw | With `steady.js` (the page) |
|---|---|---|
| Drawings where a wrong answer was stated as fact at some point | 44.5% | 3.9% |
| Headline changes per drawing | 12.1 | 5.3 |
| Final guess right and stated as fact | 81.3% | 81.3% |
| Time from last stroke to final headline (median) | 0 s | 0.84 s |

Full numbers are in [`reports/metrics.json`](reports/metrics.json) and [`reports/probe.json`](reports/probe.json), and the training log in [`reports/training_log.json`](reports/training_log.json).

## Run the demo locally

```bash
python -m http.server 8000 --directory docs
```

Then open <http://localhost:8000>. Any static file server works; opening `index.html` straight from disk does not, because browsers block module scripts and `fetch` on `file://` pages.

## Retrain

Requires Python 3.11 or newer.

```bash
python -m venv .venv && source .venv/bin/activate
# Linux only: take the CPU-only torch wheel first, to avoid downloading the CUDA libraries
pip install --no-deps --index-url https://download.pytorch.org/whl/cpu "$(grep -m 1 '^torch==' requirements.txt)"
pip install -r requirements.txt

python -m doodle.download            # about 315 MB into data/
python -m doodle.train               # about 14 minutes on a laptop CPU, writes checkpoints/model.pt
python -m doodle.evaluate            # accuracy, confusion matrix and figures into reports/
python -m doodle.export              # ONNX + int8, parity check, writes docs/model/
```

The Linux-only line reads torch's version from `requirements.txt`, the one place it is written. `--no-deps` takes only the torch wheel from the PyTorch index; the next line then installs torch's own dependencies from PyPI, where they are current (the copies on the PyTorch index lag behind and miss security fixes).

Training is close to the 15-minute mark on the laptop it was measured on; `python -m doodle.train --epochs 8` is a quicker run if yours is slower. The download can be interrupted and run again: it skips the categories it already has, and a file is only given its final name once it is complete.

To change what the model recognizes, edit [`categories.txt`](categories.txt) (any of the dataset's [345 category names](all_categories.txt), spelled and capitalized as they are there; the download stops with the offending names otherwise), run `python -m doodle.make_fixture` to rebuild the test fixture, and repeat the steps above. The page takes its list of things, and how many there are, from the exported `labels.json`. Seeds are fixed, so a re-run on the same machine reproduces the same split and, on the same hardware and library versions, the same numbers.

## Tests

```bash
npm ci        # dev-only: ONNX Runtime for Node, used by the tests (install scripts are off, see .npmrc)
npm test      # preprocessing parity, headline wording, guess steadying and page integrity, against docs/model/

python -m unittest discover -s tests/py   # download and category handling, repository checks; no network or dataset needed
```

The JS tests need Node 22 or newer. Of the packages in `requirements.txt`, the Python tests need only NumPy.

`python -m doodle.export` runs the ONNX/PyTorch parity check as part of every export. The GitHub Actions workflow in [`.github/workflows/smoke.yml`](.github/workflows/smoke.yml) runs the JS tests against the committed model and the Python unit tests, then trains for one epoch on a tiny subset, exports, checks parity, and runs the JS tests again against that fresh model. Its first step prints the runner's processor, because quantized inference takes different code paths on different x86 CPUs and a failure should be traceable to hardware.

A second workflow, [`.github/workflows/codeql.yml`](.github/workflows/codeql.yml), runs GitHub's CodeQL static analysis on the JavaScript, the Python and the workflow files, on every pull request, on `main` and once a week. Its findings are listed under the repository's Security tab, in Code scanning.

To reproduce the visitor-experience numbers:

```bash
python -m doodle.fetch_timed   # 50 timestamped drawings per class, about 5 MB into data/timed/
npm run probe                  # writes reports/probe.json
```

## Updating ONNX Runtime Web

The page serves its own copy of the runtime from `docs/vendor/onnxruntime-web/`: three files from the npm package's `dist/` folder, unchanged, and their license. The version is written in one place, the exact `onnxruntime-web` pin in `package.json` (Dependabot proposes new versions there). npm checks the package against the hash in `package-lock.json` when it installs it. To move to another version:

```bash
npm install --save-dev --save-exact onnxruntime-web@VERSION
npm run vendor   # copies the files into docs/vendor/onnxruntime-web/
npm test
```

`npm test` fails while the copies differ from the installed package, if either page loads anything from another host, or if a Content-Security-Policy admits more than the site itself. Then open the page and `selftest.html` and check that the browser console is clean.

## Repository layout

```
categories.txt        the 30 class names; line order is the class index
all_categories.txt    the dataset's 345 category names (the rest feed "something else")
doodle/               Python: download, train, evaluate, export, reference rasterizer
docs/                 the static demo (GitHub Pages root)
  preprocess.js       strokes → 28x28 model input, shared by the page and the tests
  steady.js           smooths the live guess and decides when it has settled
  phrasing.js         wording of the headline guess
  model/              shipped ONNX model, labels, calibration and the parity fixture
  vendor/             ONNX Runtime Web, copied from node_modules by `npm run vendor`
reports/              metrics and figures from the last full run
tests/                Node tests (js/), Python unit tests (py/) and the stroke/bitmap fixture
tools/probe.mjs       replays timed drawings through the page's code
tools/vendor-ort.mjs  copies ONNX Runtime Web into docs/vendor/
```

## Limitations

- "Something else" catches about half of the drawings it should. The rest still get the nearest known class, usually hedged, sometimes not: a plain circle is a moon as far as the model is concerned, and the letter A is a house.
- Accuracy falls with tilt: 87% at 20° and 73% at 30°, against 91% upright.
- A guess shown while you are still drawing is about the drawing so far, and can be wrong until the last stroke.
- Training uses the first 10,000 drawings of each category file rather than a random sample of all of them.
- Quick, Draw! includes drawings the original game did not recognize, so some test images are scribbles that no model could label; that puts a ceiling on accuracy.
- ONNX Runtime Web's WebAssembly runtime (15 MB, about 4 MB compressed) is far larger than the model itself. The page starts that download before anything else and you can draw while it loads; the browser caches it for later visits.

## Attribution and license

Training data and the drawings in `tests/fixtures/` and `docs/model/parity_fixture.json` come from the [Quick, Draw! dataset](https://github.com/googlecreativelab/quickdraw-dataset), made available by Google, Inc. under the [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/) license. The trained model in `docs/model/` is derived from that data, and [`all_categories.txt`](all_categories.txt) is the dataset's category list.

The code in this repository is released under the [MIT License](LICENSE).
