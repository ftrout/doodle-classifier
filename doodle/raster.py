"""Reference rasterizer: Quick, Draw! simplified strokes -> 28x28 bitmap.

A NumPy port of the snippet Google used to render the dataset's bitmaps
(googlecreativelab/quickdraw-dataset issue #19): each drawing is centered in a
256 box and stroked with a 16-unit round pen on a 304-unit square (24 units of
margin per side), then scaled to 28x28, white ink on black.

``docs/preprocess.js`` implements the same algorithm for the browser. This
module exists so Python can check that port and pair stroke records with their
official bitmaps.
"""

from __future__ import annotations

import numpy as np

SIDE = 28
ORIGINAL_SIDE = 256.0
LINE_DIAMETER = 16.0
PADDING = 16.0
TOTAL_PADDING = PADDING * 2 + LINE_DIAMETER  # 48
CANVAS_UNITS = ORIGINAL_SIDE + TOTAL_PADDING  # 304
SUPERSAMPLE = 4


def strokes_to_bitmap(strokes: list[list[list[float]]]) -> np.ndarray:
    """Render ``[[xs, ys], ...]`` (already top-left aligned, max coordinate 255) to uint8 [28, 28]."""
    xs_max = max(max(stroke[0]) for stroke in strokes)
    ys_max = max(max(stroke[1]) for stroke in strokes)
    offset_x = (ORIGINAL_SIDE - xs_max) / 2 + TOTAL_PADDING / 2
    offset_y = (ORIGINAL_SIDE - ys_max) / 2 + TOTAL_PADDING / 2

    grid = SIDE * SUPERSAMPLE
    unit = CANVAS_UNITS / grid  # canvas units per sub-sample
    centers = (np.arange(grid) + 0.5) * unit
    px, py = np.meshgrid(centers, centers)
    nearest_sq = np.full((grid, grid), np.inf)

    for xs, ys in strokes:
        x = np.asarray(xs, dtype=np.float64) + offset_x
        y = np.asarray(ys, dtype=np.float64) + offset_y
        if len(x) == 1:
            x, y = np.repeat(x, 2), np.repeat(y, 2)
        for ax, ay, bx, by in zip(x[:-1], y[:-1], x[1:], y[1:]):
            dx, dy = bx - ax, by - ay
            length_sq = dx * dx + dy * dy
            # A stroke of a single point has no direction: every sub-sample is nearest to that point.
            t = 0.0 if length_sq == 0 else np.clip(((px - ax) * dx + (py - ay) * dy) / length_sq, 0.0, 1.0)
            dist_sq = (px - (ax + t * dx)) ** 2 + (py - (ay + t * dy)) ** 2
            np.minimum(nearest_sq, dist_sq, out=nearest_sq)

    # Antialiased edge: coverage falls from 1 to 0 over one sub-sample around the pen radius.
    distance = np.sqrt(nearest_sq)
    coverage = np.clip((LINE_DIAMETER / 2 - distance) / unit + 0.5, 0.0, 1.0)
    pooled = coverage.reshape(SIDE, SUPERSAMPLE, SIDE, SUPERSAMPLE).mean(axis=(1, 3))
    return np.round(pooled * 255).astype(np.uint8)
