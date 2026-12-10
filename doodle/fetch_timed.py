"""Fetch a few drawings per class *with pen timestamps*, for ``tools/probe.mjs``.

    python -m doodle.fetch_timed            # 50 per class, about 5 MB into data/timed/

The bitmaps the model trains on carry no timing. Quick, Draw!'s "raw" files do:
every point has a millisecond timestamp, so a drawing can be replayed at the
speed it was drawn. The raw files are several hundred MB each, so this reads a
slice from deep inside each one with HTTP Range requests. Starting that far into
the file also keeps these drawings apart from the ones used for training (see
the regions described at the top of ``doodle/data.py``).
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .data import DATA_DIR, RAW_URL, TIMED_START, category_url, fetch_records, load_categories


def fetch_timed(name: str, count: int, start_fraction: float) -> list:
    """``count`` drawings as ``[[xs, ys, ts], ...]`` strokes, ts in milliseconds."""
    url = category_url(RAW_URL, name, ".ndjson")
    drawings: list = []
    for record in fetch_records(url, count, start_fraction):
        if record["word"] != name:
            raise ValueError(f"{url}: expected {name!r}, found {record['word']!r}")
        drawings.append(
            [[[round(v, 1) for v in xs], [round(v, 1) for v in ys], ts] for xs, ys, ts in record["drawing"]]
        )
    return drawings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--per-class", type=int, default=50)
    parser.add_argument(
        "--start-fraction", type=float, default=TIMED_START, help="where in each raw file to start reading"
    )
    parser.add_argument("--out", type=Path, default=DATA_DIR / "timed" / "strokes.json")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    names = load_categories()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        drawings = dict(zip(names, pool.map(lambda n: fetch_timed(n, args.per_class, args.start_fraction), names)))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(drawings, separators=(",", ":")), encoding="utf-8")
    total = sum(len(v) for v in drawings.values())
    print(f"Wrote {total:,} timed drawings ({args.out.stat().st_size / 1e6:.1f} MB) to {args.out}")


if __name__ == "__main__":
    main()
