"""Render unfinished drawings for training.

    python -m doodle.partials                  # 3,000 drawings per class, about 40 MB into data/partial/
    python -m doodle.partials --check-regions  # measure where the stroke files' byte offsets are, in rows

The demo runs the model on every frame while a drawing is being made, but the
dataset's bitmaps are all finished drawings. So that the model has seen what a
drawing looks like on the way, this takes stroke records (which do keep the
order the lines were drawn in), cuts each one off part of the way along the pen's
path, and renders what was there at that moment the way the page would: the
part drawn so far is moved to the corner, scaled to fill the box and drawn with
the dataset's pen (``doodle.raster``).

The records come from far into each simplified stroke file, away from the rows
the bitmaps are taken from and from the drawings ``tools/probe.mjs`` replays
(see the top of ``doodle/data.py``).
"""

from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .data import (
    BITMAP_REGION,
    BITMAP_URL,
    DATA_DIR,
    IMAGE_PIXELS,
    PARTIAL_START,
    RAW_URL,
    SIMPLIFIED_URL,
    TIMED_START,
    category_url,
    fetch_range,
    fetch_records,
    load_categories,
    parse_npy_header,
    partial_path,
)
from .raster import strokes_to_bitmap

MIN_FRACTION = 0.2  # the shortest stage kept, as a share of the finished drawing's pen path
NO_LENGTH = 1e-9  # a path shorter than this (in the drawing's 0..255 units) is no path


def cut_strokes(strokes: list, fraction: float) -> list:
    """The first ``fraction`` of a drawing, measured along the pen's path; the last line may end mid-way."""
    lengths = [np.hypot(np.diff(np.asarray(xs, float)), np.diff(np.asarray(ys, float))) for xs, ys in strokes]
    whole = float(sum(length.sum() for length in lengths))
    if whole <= 0:  # nothing but dots: there is no path to be part of the way along
        return [[[float(x) for x in xs], [float(y) for y in ys]] for xs, ys in strokes]
    remaining = fraction * whole
    kept = []
    for (xs, ys), length in zip(strokes, lengths):
        if remaining <= NO_LENGTH and kept:
            break
        xs, ys = [float(x) for x in xs], [float(y) for y in ys]
        total = float(length.sum())
        if total <= remaining:
            kept.append([xs, ys])
            remaining -= total
            continue
        # The pen is part of the way along this stroke: keep whole segments, then a piece of the next.
        out_x, out_y = [xs[0]], [ys[0]]
        for i, step in enumerate(length):
            if remaining <= NO_LENGTH:
                break
            if step <= remaining:
                out_x.append(xs[i + 1])
                out_y.append(ys[i + 1])
                remaining -= float(step)
            else:
                share = remaining / float(step)
                out_x.append(xs[i] + (xs[i + 1] - xs[i]) * share)
                out_y.append(ys[i] + (ys[i + 1] - ys[i]) * share)
                break
        kept.append([out_x, out_y])
        remaining = 0.0
    return kept


def normalize(strokes: list) -> list:
    """Move to the top-left and scale the longer side to 255, as the page does with whatever has been drawn."""
    xs = np.concatenate([np.asarray(stroke[0], float) for stroke in strokes])
    ys = np.concatenate([np.asarray(stroke[1], float) for stroke in strokes])
    extent = max(xs.max() - xs.min(), ys.max() - ys.min())
    scale = 255.0 / extent if extent > 0 else 1.0
    return [
        [((np.asarray(sx, float) - xs.min()) * scale).tolist(), ((np.asarray(sy, float) - ys.min()) * scale).tolist()]
        for sx, sy in strokes
    ]


def render_stages(strokes: list, fractions: np.ndarray) -> np.ndarray:
    """uint8 [len(fractions), 784]: the drawing as it stood at each of those shares of its pen path."""
    return np.stack([strokes_to_bitmap(normalize(cut_strokes(strokes, f))).reshape(-1) for f in fractions])


def render_category(job: tuple[str, int, int, int, float, str]) -> tuple[str, int]:
    name, count, stages, seed, start_fraction, data_dir = job
    path = partial_path(name, Path(data_dir))
    if path.exists():
        try:
            cached = np.load(path, mmap_mode="r").shape
        except (ValueError, OSError, EOFError):
            cached = ()
        if cached == (count, stages, IMAGE_PIXELS):
            return name, -1
    url = category_url(SIMPLIFIED_URL, name, ".ndjson")
    records = fetch_records(url, count, start_fraction)
    rng = np.random.default_rng([seed, load_categories().index(name)])
    images = np.empty((count, stages, IMAGE_PIXELS), dtype=np.uint8)
    for row, record in enumerate(records):
        if record["word"] != name:
            raise ValueError(f"{url}: expected {name!r}, found {record['word']!r}")
        images[row] = render_stages(record["drawing"], rng.uniform(MIN_FRACTION, 1.0, size=stages))
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    with open(partial, "wb") as handle:
        np.save(handle, images)
    os.replace(partial, path)
    return name, count


def row_of(name: str, base: str, fraction: float, window: float = 0.08) -> tuple[int, int, float]:
    """Which bitmap row is the first whole record ``fraction`` of the way into a stroke file?

    Returns ``(row, rows in the file, mean pixel difference of the match)``.
    The record is rendered and looked up among the official bitmaps around the
    place it is expected.
    """
    record = fetch_records(category_url(base, name, ".ndjson"), 1, fraction, chunk_bytes=1 << 19)[0]
    target = strokes_to_bitmap(normalize([stroke[:2] for stroke in record["drawing"]])).astype(np.int16).reshape(-1)
    url = category_url(BITMAP_URL, name, ".npy")
    offset, shape, _ = parse_npy_header(fetch_range(url, 0, 511))
    low, high = max(0, int(shape[0] * (fraction - window))), min(shape[0], int(shape[0] * (fraction + window)))
    raw = fetch_range(url, offset + low * IMAGE_PIXELS, offset + high * IMAGE_PIXELS - 1)
    rows = np.frombuffer(raw, dtype=np.uint8).reshape(-1, IMAGE_PIXELS).astype(np.int16)
    difference = np.abs(rows - target).mean(axis=1)
    best = int(difference.argmin())
    return low + best, shape[0], float(difference[best])


def check_regions(names: list[str]) -> None:
    """Exit non-zero unless the stroke files' byte offsets lie beyond the rows the bitmaps come from."""
    failed = False
    for name in names:
        for label, base, fraction in (("simplified", SIMPLIFIED_URL, PARTIAL_START), ("raw", RAW_URL, TIMED_START)):
            row, rows, difference = row_of(name, base, fraction)
            share = row / rows
            # A true match differs by a few grey levels (the raw strokes are not simplified); a miss by 20 or more.
            ok = difference < 8.0 and share > BITMAP_REGION + 0.05
            failed |= not ok
            print(
                f"  {name:<18} {label:<10} {fraction:.0%} of the bytes is row {row:,} of {rows:,} "
                f"({share:.1%} of the rows; match differs by {difference:.1f}/255)  {'ok' if ok else 'NOT OK'}"
            )
    if failed:
        raise SystemExit(f"A stroke file's offset is not safely beyond the first {BITMAP_REGION:.0%} of the rows.")
    print(f"Bitmaps come from the first {BITMAP_REGION:.0%} of the rows; none of the above overlaps them.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--per-class", type=int, default=3000, help="drawings per class")
    parser.add_argument("--stages", type=int, default=2, help="unfinished versions rendered of each drawing")
    parser.add_argument(
        "--start-fraction", type=float, default=PARTIAL_START, help="where in each stroke file to start reading"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument(
        "--check-regions",
        nargs="*",
        metavar="CATEGORY",
        default=None,
        help="instead of rendering, measure which bitmap rows the stroke files' offsets are (default: three classes)",
    )
    args = parser.parse_args()

    categories = load_categories()
    if args.check_regions is not None:
        check_regions(args.check_regions or [categories[0], categories[len(categories) // 2], categories[-1]])
        return

    print(
        f"Rendering {args.stages} unfinished stages of {args.per_class:,} drawings "
        f"for each of {len(categories)} categories -> {args.data_dir}/partial/"
    )
    started = time.perf_counter()
    jobs = [
        (name, args.per_class, args.stages, args.seed, args.start_fraction, str(args.data_dir)) for name in categories
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for name, count in pool.map(render_category, jobs):
            print(f"  {name:<12} {'cached' if count < 0 else f'{count:,} drawings'}", flush=True)
    print(f"Done in {time.perf_counter() - started:.1f} s")


if __name__ == "__main__":
    main()
