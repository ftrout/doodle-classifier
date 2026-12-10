"""Evaluate the shipped model on the held-out test split.

    python -m doodle.evaluate          # after `python -m doodle.export`

Writes ``reports/metrics.json``, ``reports/confusion_matrix.png`` and
``reports/per_class_accuracy.png``.

Everything here is measured on the weight file the page loads
(``docs/model/``, 8-bit weights), run by the NumPy forward pass in
``doodle/runtime.py`` with the temperature from its manifest, because that is
what a visitor gets: the page's own forward pass (``docs/net.js``) is tested to
give the same outputs. The PyTorch checkpoint it was exported from supplies the
data split and, for reference, its own accuracy.

Besides plain accuracy this reports what a visitor to the demo experiences:
how drawings of things the model has no class for are handled, whether the
percentages it shows can be trusted, and how often each of the page's three
ways of wording a guess is right. Shares come with 95% confidence intervals.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .data import DATA_DIR, OTHER_PER_CATEGORY, ROOT, load_other, load_split
from .metrics import (
    MAYBE,
    SURE,
    confusion_matrix,
    expected_calibration_error,
    most_confused,
    softmax,
    unknown_report,
    wilson_interval,
)
from .model import count_parameters, load_checkpoint, predict_logits
from .runtime import Network, load_manifest


def plot_confusion_matrix(
    matrix: np.ndarray, names: list[str], outputs: list[str], accuracy: float, path: Path
) -> None:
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
                    j,
                    i,
                    f"{rates[i, j] * 100:.0f}",
                    ha="center",
                    va="center",
                    fontsize=6.5,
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints" / "model.pt")
    parser.add_argument(
        "--model-dir", type=Path, default=ROOT / "docs" / "model", help="the exported model to evaluate"
    )
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "reports")
    parser.add_argument(
        "--other-per-category",
        type=int,
        default=None,
        help="unknown drawings to test with when the checkpoint itself was trained without any",
    )
    args = parser.parse_args()

    import matplotlib

    matplotlib.use("Agg")

    model, checkpoint = load_checkpoint(args.checkpoint)
    names = checkpoint["categories"]
    outputs = checkpoint.get("labels", names)
    other_index = len(names) if len(outputs) > len(names) else None

    # The exported model must be the export of this checkpoint, or the split and the labels would not be its own.
    manifest = load_manifest(args.model_dir)
    if manifest["checkpoint_sha256"] != hashlib.sha256(args.checkpoint.read_bytes()).hexdigest():
        raise SystemExit(
            f"{args.model_dir} was not exported from {args.checkpoint}. Run `python -m doodle.export` first."
        )
    if manifest["labels"] != outputs:
        raise SystemExit(f"{args.model_dir}: labels differ from the checkpoint's")
    temperature = manifest["temperature"]
    network = Network.load(args.model_dir)

    split = load_split(checkpoint["per_class"], seed=checkpoint["seed"], data_dir=args.data_dir, categories=names)
    images, labels = split["test"]

    logits = network.logits(images)
    predictions = logits.argmax(1)
    top5 = np.argsort(-logits, axis=1)[:, :5]
    pytorch_accuracy = float((predict_logits(model, images).argmax(1) == labels).mean())

    n = len(labels)
    overall = float((predictions == labels).mean())
    overall_ci = wilson_interval(int((predictions == labels).sum()), n)
    top5_accuracy = float((top5 == labels[:, None]).any(axis=1).mean())
    matrix = confusion_matrix(labels, predictions, len(names), len(outputs))
    per_class = {name: float(matrix[i, i] / matrix[i].sum()) for i, name in enumerate(names)}
    per_class_ci = {name: wilson_interval(int(matrix[i, i]), int(matrix[i].sum())) for i, name in enumerate(names)}
    pairs = most_confused(matrix, names)

    print(f"Model: {args.model_dir / manifest['file']} ({manifest['weights']}; sha256 {manifest['sha256'][:12]}…)")
    print(f"Test images: {n:,} ({n // len(names):,} per class)")
    print(
        f"Top-1 accuracy: {overall:.4f}  "
        f"(95% interval {overall_ci[0]:.4f} to {overall_ci[1]:.4f}; PyTorch {pytorch_accuracy:.4f})"
    )
    print(f"Top-5 accuracy: {top5_accuracy:.4f}")
    if other_index is not None:
        print(f"Known drawings sent to {outputs[other_index]!r}: {(predictions == other_index).mean():.4f}")
    print("\nPer-class accuracy (worst to best):")
    for name, value in sorted(per_class.items(), key=lambda item: item[1]):
        print(f"  {name:<12} {value:.3f}")
    pair_images = 2 * n // len(names)
    print(f"\nMost-confused pairs (errors in both directions, out of {pair_images:,} images per pair):")
    for pair in pairs:
        print(
            f"  {pair['a']:>12} <-> {pair['b']:<12} {pair['errors']:>4}   "
            f"({pair['a']}→{pair['b']}: {pair['a_as_b']}, {pair['b']}→{pair['a']}: {pair['b_as_a']})"
        )

    # Calibration: the temperature was fitted on validation data by the export; this is its effect on test data.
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
            "share_correct_ci95": wilson_interval(int(correct[inside].sum()), int(inside.sum()))
            if inside.any()
            else None,
        }
    wording["dont_know"] = {"share_of_drawings": float((~named).mean()), "share_correct": None}
    print("How the page words its guess for a finished drawing of a known class:")
    for key, entry in wording.items():
        right = "n/a" if entry["share_correct"] is None else f"{entry['share_correct']:.3f}"
        print(f"  {key:<8} {entry['share_of_drawings']:.3f} of drawings, right {right} of the time")

    # Drawings that are none of the classes.
    unknown = None
    per_category = checkpoint.get("other_per_category") or args.other_per_category or OTHER_PER_CATEGORY
    try:
        other = load_other(per_category, seed=checkpoint["seed"], data_dir=args.data_dir, categories=names)
    except FileNotFoundError as error:
        print(f"\nSkipping the unknown-drawing checks: {error}")
    else:
        novel_rows = other["novel"]
        unknown = {
            "other_categories": unknown_report(softmax(network.logits(other["test"]), temperature), other_index),
            "never_trained_categories": {
                name: unknown_report(softmax(network.logits(rows), temperature), other_index)
                for name, rows in novel_rows.items()
            },
        }
        # Empty only when categories.txt has made a class of every held-out category.
        unknown["never_trained_overall"] = (
            unknown_report(softmax(network.logits(np.concatenate(list(novel_rows.values()))), temperature), other_index)
            if novel_rows
            else None
        )
        if other_index is not None:
            # The same network with the extra output switched off: what that output buys, and what it costs.
            def stated_without(rows: np.ndarray) -> float:
                known_only = softmax(network.logits(rows)[:, :other_index], temperature)
                return unknown_report(known_only, None)["stated_as_a_known_class"]

            unknown["without_the_extra_output"] = {
                "top1_accuracy": float((logits[:, :other_index].argmax(1) == labels).mean()),
                "other_categories_stated_as_a_known_class": stated_without(other["test"]),
                "never_trained_stated_as_a_known_class": stated_without(np.concatenate(list(novel_rows.values())))
                if novel_rows
                else None,
            }
        print("\nDrawings of things the model has no class for:")
        seen = unknown["other_categories"]
        print(
            f"  categories it saw examples of ({seen['images']:,} held-out drawings): "
            f"{seen['recognized_as_unknown']:.3f} recognized as unknown, "
            f"{seen['stated_as_a_known_class']:.3f} stated as a known class"
        )
        for name, entry in unknown["never_trained_categories"].items():
            print(
                f"  never trained on: {name:<18} {entry['recognized_as_unknown']:.3f} recognized as unknown, "
                f"{entry['stated_as_a_known_class']:.3f} stated as a known class"
            )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    plot_confusion_matrix(matrix, names, outputs, overall, args.out_dir / "confusion_matrix.png")
    plot_per_class_accuracy(per_class, overall, args.out_dir / "per_class_accuracy.png")
    final = checkpoint.get("final") or {}
    metrics = {
        "model": {"file": manifest["file"], "weights": manifest["weights"], "sha256": manifest["sha256"]},
        "test_images": n,
        "top1_accuracy": overall,
        "top1_accuracy_ci95": overall_ci,
        "top5_accuracy": top5_accuracy,
        "pytorch_top1_accuracy": pytorch_accuracy,
        "known_sent_to_other": float((predictions == other_index).mean()) if other_index is not None else None,
        "parameters": count_parameters(model),
        "train_seconds": checkpoint.get("train_seconds"),
        "val_accuracy": (final or (checkpoint.get("history") or [{}])[-1]).get("val_acc"),
        "other_handicap": final.get("handicap"),
        "calibration": calibration,
        "wording": wording,
        "unknown_drawings": unknown,
        "per_class_accuracy": per_class,
        "per_class_accuracy_ci95": per_class_ci,
        "most_confused": pairs,
        "confusion_matrix": matrix.tolist(),
        "categories": names,
        "outputs": outputs,
    }
    (args.out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote metrics.json, confusion_matrix.png and per_class_accuracy.png to {args.out_dir}/")


if __name__ == "__main__":
    main()
