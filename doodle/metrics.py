"""Numbers computed from model outputs: probabilities, calibration, confusion, intervals.

Plain NumPy, shared by ``doodle.evaluate`` and ``doodle.export`` and testable
without PyTorch.
"""

from __future__ import annotations

import math

import numpy as np

# The demo words a guess by its probability (docs/phrasing.js).
SURE = 0.8
MAYBE = 0.3


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = logits / temperature
    shifted = scaled - scaled.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def expected_calibration_error(confidence: np.ndarray, correct: np.ndarray, bins: int = 15) -> float:
    """Average gap between stated confidence and actual accuracy, weighted by how often each confidence occurs."""
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for low, high in zip(edges[:-1], edges[1:]):
        inside = (confidence > low) & (confidence <= high)
        if inside.any():
            total += inside.mean() * abs(correct[inside].mean() - confidence[inside].mean())
    return float(total)


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """The single divisor for the logits that makes the probabilities best match reality on these samples."""
    candidates = np.linspace(0.4, 3.0, 131)
    rows = np.arange(len(labels))
    losses = [-np.log(softmax(logits, t)[rows, labels] + 1e-12).mean() for t in candidates]
    return float(candidates[int(np.argmin(losses))])


def wilson_interval(successes: int, total: int, z: float = 1.96) -> list[float]:
    """95% confidence interval for a share measured as ``successes`` out of ``total`` (Wilson score)."""
    if total <= 0:
        return [0.0, 1.0]
    share = successes / total
    spread = z * math.sqrt(share * (1 - share) / total + z * z / (4 * total * total))
    centre = share + z * z / (2 * total)
    scale = 1 + z * z / total
    return [max(0.0, (centre - spread) / scale), min(1.0, (centre + spread) / scale)]


def confusion_matrix(labels: np.ndarray, predictions: np.ndarray, num_classes: int, num_outputs: int) -> np.ndarray:
    """Rows are the true class, columns the predicted output (which may include "something else")."""
    matrix = np.zeros((num_classes, num_outputs), dtype=np.int64)
    np.add.at(matrix, (labels, predictions), 1)
    return matrix


def most_confused(matrix: np.ndarray, names: list[str], top: int = 10) -> list[dict]:
    """Unordered pairs ranked by the number of mistakes in either direction."""
    pairs = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            total = int(matrix[i, j] + matrix[j, i])
            if total:
                pairs.append(
                    {
                        "a": names[i],
                        "b": names[j],
                        "errors": total,
                        "a_as_b": int(matrix[i, j]),
                        "b_as_a": int(matrix[j, i]),
                    }
                )
    return sorted(pairs, key=lambda pair: -pair["errors"])[:top]


def unknown_report(probabilities: np.ndarray, other_index: int | None) -> dict:
    """How the page would treat drawings that are none of the model's classes."""
    top = probabilities.argmax(1)
    confidence = probabilities.max(1)
    is_other = top == other_index if other_index is not None else np.zeros(len(top), dtype=bool)
    stated = ~is_other & (confidence >= SURE)
    return {
        "images": int(len(top)),
        "recognized_as_unknown": float(is_other.mean()),
        "recognized_as_unknown_ci95": wilson_interval(int(is_other.sum()), len(top)),
        "stated_as_a_known_class": float(stated.mean()),
        "stated_as_a_known_class_ci95": wilson_interval(int(stated.sum()), len(top)),
    }


def spread(values: list[float]) -> dict:
    """Mean and range of the same measurement over several training runs."""
    array = np.asarray(values, dtype=np.float64)
    return {
        "runs": len(array),
        "mean": float(array.mean()),
        "min": float(array.min()),
        "max": float(array.max()),
        "std": float(array.std(ddof=1)) if len(array) > 1 else None,
    }
