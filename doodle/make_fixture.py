"""Build the small committed fixture of real Quick, Draw! drawings used by the parity tests.

    python -m doodle.make_fixture

For every category this pairs the first few stroke records of the simplified
``.ndjson`` file with the same rows of the 28x28 ``.npy`` file. Row *i* of one
is drawing *i* of the other; the script verifies that by re-rendering the
strokes with the reference rasterizer and refuses to write the fixture if the
result does not match the official bitmap.
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import numpy as np

from .data import DATA_DIR, ROOT, bitmap_path, fetch_simplified_head, load_categories
from .raster import strokes_to_bitmap

FIXTURE_PATH = ROOT / "tests" / "fixtures" / "quickdraw_samples.json"
MAX_MEAN_ABS_DIFF = 4.0  # out of 255; aligned rows measure about 1, misaligned rows about 50


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--per-class", type=int, default=5)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out", type=Path, default=FIXTURE_PATH)
    args = parser.parse_args()

    categories = load_categories()
    samples = []
    worst = 0.0
    for label, name in enumerate(categories):
        records = fetch_simplified_head(name, args.per_class, chunk_bytes=1 << 16)
        bitmaps = np.load(bitmap_path(name, args.data_dir), mmap_mode="r")[: args.per_class]
        for row, (record, bitmap) in enumerate(zip(records, bitmaps)):
            if record["word"] != name:
                raise SystemExit(f"{name}: record {row} is labelled {record['word']!r}")
            official = np.asarray(bitmap, dtype=np.float64).reshape(28, 28)
            rendered = strokes_to_bitmap(record["drawing"]).astype(np.float64)
            diff = float(np.abs(rendered - official).mean())
            worst = max(worst, diff)
            if diff > MAX_MEAN_ABS_DIFF:
                raise SystemExit(
                    f"{name} row {row}: strokes do not match the official bitmap "
                    f"(mean |diff| {diff:.1f}/255). The .ndjson and .npy rows are not aligned."
                )
            samples.append(
                {
                    "category": name,
                    "label": label,
                    "row": row,
                    "key_id": record["key_id"],
                    "recognized": record["recognized"],
                    "strokes": record["drawing"],
                    "bitmap": base64.b64encode(np.asarray(bitmap, dtype=np.uint8).tobytes()).decode("ascii"),
                }
            )
        print(f"  {name:<12} {len(records)} drawings")

    fixture = {
        "description": (
            "Real drawings from the Quick, Draw! dataset: simplified strokes and the matching "
            "official 28x28 bitmap (base64, uint8, row-major, ink = 255)."
        ),
        "source": "https://github.com/googlecreativelab/quickdraw-dataset",
        "license": "CC BY 4.0, data made available by Google, Inc.",
        "samples": samples,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(fixture, separators=(",", ":")) + "\n", encoding="utf-8")
    print(
        f"Wrote {len(samples)} drawings to {args.out} ({args.out.stat().st_size / 1024:.0f} KB). "
        f"Worst reference-render error: {worst:.2f}/255"
    )


if __name__ == "__main__":
    main()
