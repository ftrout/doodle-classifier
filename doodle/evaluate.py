"""Evaluate the trained model on the held-out test split.

    python -m doodle.evaluate

Writes ``reports/metrics.json``, ``reports/confusion_matrix.png`` and
``reports/per_class_accuracy.png``.

Besides plain accuracy this reports what a visitor to the demo experiences:
how drawings of things the model has no class for are handled, whether the
percentages it shows can be trusted, and how often each of the page's three
ways of wording a guess is right.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .data import DATA_DIR, ROOT, load_other, load_split
from .model import count_parameters, load_checkpoint, to_input


@torch.no_grad()
def predict_logits(model: torch.nn.Module, images: np.ndarray, batch_size: int = 2048) -> np.ndarray:
    tensor = torch.from_numpy(images)
    chunks = [model(to_input(tensor[i : i + batch_size])) for i in range(0, len(tensor), batch_size)]
    return torch.cat(chunks).numpy()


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


def plot_confusion_matrix(matrix: np.ndarray, names: list[str], outputs: list[str], accuracy: float, path: Path) -> None:
    import matplotlib.pyplot as plt

    rates = matrix / matrix.sum(axis=1, keepdims=True)
    fig, axis = plt.subplots(figsize=(11, 10))
    image = axis.imshow(rates, cmap="Blues", vmin=0, vmax=1)
    axis.set_xticks(range(len(outputs)), outputs, rotation=60, ha="right", fontsize=9)
    axis.set_yticks(range(len(names)), names, fontsize=9)
    axis.set_xlabel("Predicted")
    axis.set_ylabel("True")
    axis.set_title(f"Confusion matrix, test split (row-normalized) — top-1 accuracy {accuracy:.1%}")
    for i in range(len(names)):
        for j in range(len(outputs)):
            if rates[i, j] >= 0.02:
                axis.text(
                    j, i, f"{rates[i, j] * 100:.0f}", ha="center", va="center", fontsize=6.5,
                    color="white" if rates[i, j] > 0.5 else "#1b2a41",
                )
    fig.colorbar(image, ax=axis, fraction=0.046, pad=0.02, label="Share of true class")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_per_class_accuracy(per_class: dict[str, float], overall: float, path: Path) -> None:
    import matplotlib.pyplot as plt

    ordered = sorted(per_class.items(), key=lambda item: item[1])
    names = [name for name, _ in ordered]
    values = [value * 100 for _, value in ordered]
    fig, axis = plt.subplots(figsize=(7.5, 8.5))
    bars = axis.barh(names, values, color="#3b6ea5", height=0.72)
    axis.bar_label(bars, labels=[f"{v:.1f}" for v in values], padding=3, fontsize=8)
    axis.axvline(overall * 100, color="#c8553d", linewidth=1.2, linestyle="--", label=f"overall {overall:.1%}")
    axis.set_xlim(min(50, min(values) - 5), 103)
    axis.set_xlabel("Test accuracy (%)")
    axis.set_title("Per-class accuracy, test split")
    axis.legend(loc="lower right", frameon=False)
    axis.spines[["top", "right"]].set_visible(False)
    axis.margins(y=0.01)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def unknown_report(probabilities: np.ndarray, other_index: int | None) -> dict:
    """How the page would treat drawings that are none of the model's classes."""
    top = probabilities.argmax(1)
    confidence = probabilities.max(1)
    is_other = top == other_index if other_index is not None else np.zeros(len(top), dtype=bool)
    return {
        "images": int(len(top)),
        "recognized_as_unknown": float(is_other.mean()),
        "stated_as_a_known_class": float((~is_other & (confidence >= SURE)).mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints" / "model.pt")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "reports")
    parser.add_argument(
        "--other-per-category", type=int, default=320,
        help="unknown drawings to test with when the checkpoint itself was trained without any",
    )
    args = parser.parse_args()

    import matplotlib

    matplotlib.use("Agg")

    model, checkpoint = load_checkpoint(args.checkpoint)
    names = checkpoint["categories"]
    outputs = checkpoint.get("labels", names)
    other_index = len(names) if len(outputs) > len(names) else None
    split = load_split(checkpoint["per_class"], seed=checkpoint["seed"], data_dir=args.data_dir, categories=names)
    images, labels = split["test"]

    logits = predict_logits(model, images)
    predictions = logits.argmax(1)
    top5 = np.argsort(-logits, axis=1)[:, :5]

    overall = float((predictions == labels).mean())
    top5_accuracy = float((top5 == labels[:, None]).any(axis=1).mean())
    matrix = confusion_matrix(labels, predictions, len(names), len(outputs))
    per_class = {name: float(matrix[i, i] / matrix[i].sum()) for i, name in enumerate(names)}
    pairs = most_confused(matrix, names)

    print(f"Test images: {len(labels):,} ({len(labels) // len(names):,} per class)")
    print(f"Top-1 accuracy: {overall:.4f}")
    print(f"Top-5 accuracy: {top5_accuracy:.4f}")
    if other_index is not None:
        print(f"Known drawings sent to {outputs[other_index]!r}: {(predictions == other_index).mean():.4f}")
    print("\nPer-class accuracy (worst to best):")
    for name, value in sorted(per_class.items(), key=lambda item: item[1]):
        print(f"  {name:<12} {value:.3f}")
    pair_images = 2 * len(labels) // len(names)
    print(f"\nMost-confused pairs (errors in both directions, out of {pair_images:,} images per pair):")
    for pair in pairs:
        print(
            f"  {pair['a']:>12} <-> {pair['b']:<12} {pair['errors']:>4}   "
            f"({pair['a']}→{pair['b']}: {pair['a_as_b']}, {pair['b']}→{pair['a']}: {pair['b_as_a']})"
        )

    # Calibration: fit one temperature on validation data, report its effect on test data.
    val_images, val_labels = split["val"]
    val_logits = predict_logits(model, val_images)
    temperature = fit_temperature(val_logits, val_labels)
    probabilities = softmax(logits)
    calibrated = softmax(logits, temperature)
    correct = predictions == labels
    calibration = {
        "temperature": temperature,
        "mean_confidence": float(probabilities.max(1).mean()),
        "expected_calibration_error": expected_calibration_error(probabilities.max(1), correct),
        "expected_calibration_error_with_temperature": expected_calibration_error(calibrated.max(1), correct),
    }
    print(
        f"\nCalibration: mean confidence {calibration['mean_confidence']:.3f} vs accuracy {overall:.3f}; "
        f"ECE {calibration['expected_calibration_error']:.3f} -> "
        f"{calibration['expected_calibration_error_with_temperature']:.3f} with temperature {temperature:.3f}"
    )

    # What the page says, using the calibrated probabilities it shows.
    confidence = calibrated.max(1)
    named = predictions != other_index if other_index is not None else np.ones(len(predictions), dtype=bool)
    wording = {}
    for key, low, high in (("thats_a", SURE, 1.01), ("maybe", MAYBE, SURE), ("hmm", 0.0, MAYBE)):
        inside = named & (confidence >= low) & (confidence < high)
        wording[key] = {
            "share_of_drawings": float(inside.mean()),
            "share_correct": float(correct[inside].mean()) if inside.any() else None,
        }
    wording["dont_know"] = {"share_of_drawings": float((~named).mean()), "share_correct": None}
    print("How the page words its guess for a finished drawing of a known class:")
    for key, entry in wording.items():
        right = "n/a" if entry["share_correct"] is None else f"{entry['share_correct']:.3f}"
        print(f"  {key:<8} {entry['share_of_drawings']:.3f} of drawings, right {right} of the time")

    # Drawings that are none of the classes.
    unknown = None
    per_category = checkpoint.get("other_per_category") or args.other_per_category
    try:
        other = load_other(per_category, seed=checkpoint["seed"], data_dir=args.data_dir, categories=names)
    except FileNotFoundError as error:
        print(f"\nSkipping the unknown-drawing checks: {error}")
    else:
        unknown = {
            "other_categories": unknown_report(softmax(predict_logits(model, other["test"]), temperature), other_index),
            "never_trained_categories": {
                name: unknown_report(softmax(predict_logits(model, rows), temperature), other_index)
                for name, rows in other["novel"].items()
            },
        }
        novel = unknown["never_trained_categories"]
        # Empty only when categories.txt has made a class of every held-out category.
        unknown["never_trained_overall"] = {
            key: float(np.mean([entry[key] for entry in novel.values()])) if novel else None
            for key in ("recognized_as_unknown", "stated_as_a_known_class")
        }
        print("\nDrawings of things the model has no class for:")
        seen = unknown["other_categories"]
        print(
            f"  categories it saw examples of ({seen['images']:,} held-out drawings): "
            f"{seen['recognized_as_unknown']:.3f} recognized as unknown, "
            f"{seen['stated_as_a_known_class']:.3f} stated as a known class"
        )
        for name, entry in novel.items():
            print(
                f"  never trained on: {name:<18} {entry['recognized_as_unknown']:.3f} recognized as unknown, "
                f"{entry['stated_as_a_known_class']:.3f} stated as a known class"
            )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    plot_confusion_matrix(matrix, names, outputs, overall, args.out_dir / "confusion_matrix.png")
    plot_per_class_accuracy(per_class, overall, args.out_dir / "per_class_accuracy.png")
    metrics = {
        "test_images": int(len(labels)),
        "top1_accuracy": overall,
        "top5_accuracy": top5_accuracy,
        "known_sent_to_other": float((predictions == other_index).mean()) if other_index is not None else None,
        "parameters": count_parameters(model),
        "train_seconds": checkpoint.get("train_seconds"),
        "val_accuracy": (checkpoint.get("final") or (checkpoint.get("history") or [{}])[-1]).get("val_acc"),
        "other_handicap": (checkpoint.get("final") or {}).get("handicap"),
        "calibration": calibration,
        "wording": wording,
        "unknown_drawings": unknown,
        "per_class_accuracy": per_class,
        "most_confused": pairs,
        "confusion_matrix": matrix.tolist(),
        "categories": names,
        "outputs": outputs,
    }
    (args.out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote metrics.json, confusion_matrix.png and per_class_accuracy.png to {args.out_dir}/")


if __name__ == "__main__":
    main()
