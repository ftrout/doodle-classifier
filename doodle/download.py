"""Download a capped number of Quick, Draw! bitmaps per category.

    python -m doodle.download                 # 10,000 per class, about 235 MB, plus the "other" drawings
    python -m doodle.download --per-class 300 # tiny subset for smoke tests

Besides the model's own classes this fetches 1,000 drawings of every other
Quick, Draw! category (about 250 MB). They train and test the model's
"something else" output; ``--other-per-category 0`` skips them.

The rows are not the first ones of each file: they are taken in ``--blocks``
runs spread over the first 40% of it (``doodle.data.block_starts``), at places
fixed by ``--seed``, so a repeated download fetches the same rows.
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .data import (
    DATA_DIR,
    DEFAULT_BLOCKS,
    IMAGE_SIDE,
    OTHER_PER_CATEGORY,
    PER_CLASS,
    bitmap_path,
    download_category,
    load_categories,
    novel_categories,
    other_categories,
    unknown_categories,
)


def save_contact_sheet(categories: list[str], data_dir: Path, out_path: Path, per_row: int = 10) -> None:
    """Grid of the first few drawings of every class, for eyeballing the data."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(categories), 1, figsize=(per_row * 0.55 + 1.4, len(categories) * 0.55))
    for axis, name in zip(axes, categories):
        images = np.load(bitmap_path(name, data_dir), mmap_mode="r")[:per_row]
        strip = np.concatenate([row.reshape(IMAGE_SIDE, IMAGE_SIDE) for row in images], axis=1)
        axis.imshow(strip, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        axis.set_ylabel(name, rotation=0, ha="right", va="center", fontsize=8)
        axis.set_xticks([])
        axis.set_yticks([])
        for spine in axis.spines.values():
            spine.set_visible(False)
    fig.subplots_adjust(left=0.2, right=0.99, top=0.995, bottom=0.005, hspace=0.08)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--per-class", type=int, default=PER_CLASS, help="rows to keep per category")
    parser.add_argument(
        "--other-per-category",
        type=int,
        default=OTHER_PER_CATEGORY,
        help="rows to keep from each category the model has no class for (0 to skip)",
    )
    parser.add_argument(
        "--blocks",
        type=int,
        default=DEFAULT_BLOCKS,
        help="how many separate runs of rows to take from each file (1: the first rows of the file)",
    )
    parser.add_argument("--seed", type=int, default=0, help="fixes where in each file the runs of rows start")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--workers", type=int, default=6, help="parallel downloads")
    parser.add_argument("--contact-sheet", type=Path, default=None, help="optional PNG of sample drawings")
    args = parser.parse_args()

    categories = load_categories()
    if unknown := unknown_categories(categories):
        raise SystemExit(
            f"categories.txt: not a Quick, Draw! category: {', '.join(map(repr, unknown))}. "
            "The names in all_categories.txt are the ones that exist; capitals matter."
        )
    print(f"Downloading up to {args.per_class:,} bitmaps for each of {len(categories)} categories -> {args.data_dir}/")
    started = time.perf_counter()

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(
            pool.map(
                lambda name: download_category(name, args.per_class, args.data_dir, blocks=args.blocks, seed=args.seed),
                categories,
            )
        )

    total_rows = 0
    total_bytes = 0
    for name, (path, rows, available) in zip(categories, results):
        array = np.load(path, mmap_mode="r")
        # An explicit check, not an assert: asserts vanish under `python -O`.
        if array.dtype != np.uint8 or array.ndim != 2 or array.shape[1] != IMAGE_SIDE * IMAGE_SIDE:
            raise SystemExit(f"{name}: unexpected array layout in {path}: {array.shape} {array.dtype}")
        note = "cached" if available < 0 else f"of {available:,} available"
        print(f"  {name:<12} {rows:>7,} rows  ({note})")
        if rows < args.per_class:
            raise SystemExit(f"{name}: only {rows} rows available, fewer than --per-class {args.per_class}")
        total_rows += rows
        total_bytes += path.stat().st_size

    if args.other_per_category > 0:
        others = other_categories(categories) + novel_categories(categories)
        print(f"Downloading {args.other_per_category:,} bitmaps from each of {len(others)} other categories")
        # A category's "other" rows are few, so fewer runs: every run is one more request.
        other_blocks = max(1, min(args.blocks, 4))
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            other_results = list(
                pool.map(
                    lambda name: download_category(
                        name, args.other_per_category, args.data_dir, "other", blocks=other_blocks, seed=args.seed
                    ),
                    others,
                )
            )
        for name, (path, rows, _) in zip(others, other_results):
            if rows < args.other_per_category:
                raise SystemExit(f"{name}: only {rows} rows available, fewer than --other-per-category")
            total_rows += rows
            total_bytes += path.stat().st_size

    elapsed = time.perf_counter() - started
    print(f"Done: {total_rows:,} bitmaps, {total_bytes / 1e6:.1f} MB on disk, {elapsed:.1f} s")

    if args.contact_sheet:
        save_contact_sheet(categories, args.data_dir, args.contact_sheet)
        print(f"Wrote {args.contact_sheet}")


if __name__ == "__main__":
    main()
