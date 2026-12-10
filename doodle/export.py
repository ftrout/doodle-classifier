"""Export the trained model for the page, and verify that nothing was lost on the way.

    python -m doodle.export

Steps:
  1. Fold each batch normalisation into the convolution before it, which
     leaves plain convolutions and one linear layer: the network that
     ``docs/net.js`` and ``doodle/runtime.py`` compute.
  2. Check that network, run by the NumPy forward pass, against PyTorch on
     held-out test images: the two must match numerically.
  3. Round the weights to 8 bits each (one scale per output channel), which is
     how they are stored, and check again: the rounded network must agree
     with PyTorch on top-1 and keep its accuracy. Any failure exits non-zero
     and writes nothing.
  4. Fit the temperature that makes the shipped model's percentages honest
     (on validation images), for the page to apply.
  5. Write the weight file, its manifest ``model.json`` (layers, labels,
     temperature and the weight file's SHA-256, which the page checks) and
     ``parity_fixture.json`` (expected outputs for the JavaScript tests) to
     the output directory.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

from .data import DATA_DIR, ROOT, load_split
from .make_fixture import FIXTURE_PATH
from .metrics import expected_calibration_error, fit_temperature, softmax, wilson_interval
from .model import DoodleNet, load_checkpoint, predict_logits
from .runtime import CONV, LINEAR, MANIFEST_FORMAT, MANIFEST_NAME, WEIGHTS_NAME, Network


def check_fixture(fixture: dict, names: list[str]) -> None:
    """Stop if the committed fixture was built for a different categories.txt."""
    stale = [
        f"{sample.get('category')!r} (label {sample.get('label')})"
        for sample in fixture["samples"]
        if not (0 <= sample.get("label", -1) < len(names)) or names[sample["label"]] != sample.get("category")
    ]
    missing = sorted(set(names) - {sample.get("category") for sample in fixture["samples"]})
    if stale or missing:
        detail = []
        if stale:
            detail.append(f"{len(stale)} drawings carry a label that is no longer theirs, e.g. {stale[0]}")
        if missing:
            detail.append(f"no drawings of {', '.join(map(repr, missing[:5]))}")
        raise SystemExit(
            f"{FIXTURE_PATH} does not match the model's classes ({'; '.join(detail)}). "
            "Run `python -m doodle.make_fixture` to rebuild it."
        )


@torch.no_grad()
def to_network(model: DoodleNet) -> Network:
    """The trained model as plain convolutions and a linear layer, batch normalisation folded in.

    In evaluation mode a batch norm is a fixed scale and shift of each channel,
    so it becomes part of the convolution's weights and a bias.
    """
    layers, weights, biases = [], [], []
    for block in model.features:
        conv, norm = block[0], block[1]
        gain = norm.weight / torch.sqrt(norm.running_var + norm.eps)
        folded = conv.weight * gain[:, None, None, None]  # [out, in, ky, kx]
        layers.append(
            {
                "kind": CONV,
                "in": conv.in_channels,
                "out": conv.out_channels,
                "pool": any(isinstance(part, torch.nn.MaxPool2d) for part in block),
            }
        )
        weights.append(folded.permute(2, 3, 1, 0).numpy())  # [ky, kx, in, out]
        biases.append((norm.bias - norm.running_mean * gain).numpy())
    linear = model.classifier
    layers.append({"kind": LINEAR, "in": linear.in_features, "out": linear.out_features})
    weights.append(linear.weight.t().numpy())  # [in, out]
    biases.append(linear.bias.numpy())
    return Network(layers, weights, biases)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints" / "model.pt")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "docs" / "model", help="shipped model + metadata")
    parser.add_argument("--parity-samples", type=int, default=1000)
    parser.add_argument(
        "--float-tolerance", type=float, default=1e-3, help="max |logit difference| vs PyTorch before rounding"
    )
    parser.add_argument("--min-agreement", type=float, default=0.98, help="min top-1 agreement vs PyTorch")
    parser.add_argument("--max-accuracy-drop", type=float, default=0.01)
    parser.add_argument("--max-size-kb", type=float, default=1024.0, help="size budget for the weight file")
    args = parser.parse_args()

    model, checkpoint = load_checkpoint(args.checkpoint)
    names = checkpoint["categories"]
    outputs = checkpoint.get("labels", names)  # the classes plus, when trained with it, "something else"
    other_label = outputs[len(names)] if len(outputs) > len(names) else None
    split = load_split(checkpoint["per_class"], seed=checkpoint["seed"], data_dir=args.data_dir, categories=names)
    val_x, val_y = split["val"]
    test_x, test_y = split["test"]
    rng = np.random.default_rng(checkpoint["seed"])
    # Before anything is computed: a fixture built for other classes would make the JS tests meaningless.
    fixture = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    check_fixture(fixture, names)

    # 1. Fold, 3. round -----------------------------------------------------------
    exact = to_network(model)
    shipped = exact.quantized()
    weight_bytes = exact.to_bytes()
    read_back = Network.from_bytes(exact.layers, weight_bytes)
    if read_back.logits(test_x[:8]).tobytes() != shipped.logits(test_x[:8]).tobytes():
        raise SystemExit("the weight file does not read back as the network it was written from")

    # 2. Parity -------------------------------------------------------------------
    # Each network runs once over the whole test split; the parity sample is a subset of it.
    torch_test_logits = predict_logits(model, test_x)
    exact_test_logits = exact.logits(test_x)
    shipped_test_logits = shipped.logits(test_x)

    sample = rng.choice(len(test_x), size=min(args.parity_samples, len(test_x)), replace=False)
    torch_logits, exact_logits, shipped_logits = (
        logits[sample] for logits in (torch_test_logits, exact_test_logits, shipped_test_logits)
    )
    exact_max_diff = float(np.abs(exact_logits - torch_logits).max())
    exact_agreement = float((exact_logits.argmax(1) == torch_logits.argmax(1)).mean())
    agreement = float((shipped_logits.argmax(1) == torch_logits.argmax(1)).mean())
    max_prob_diff = float(np.abs(softmax(shipped_logits) - softmax(torch_logits)).max())

    torch_accuracy = float((torch_test_logits.argmax(1) == test_y).mean())
    exact_accuracy = float((exact_test_logits.argmax(1) == test_y).mean())
    accuracy = float((shipped_test_logits.argmax(1) == test_y).mean())
    size_kb = len(weight_bytes) / 1024

    print(f"Parity on {len(sample)} held-out test images (vs PyTorch):")
    print(f"  folded, float weights: max |logit diff| {exact_max_diff:.2e}, top-1 agreement {exact_agreement:.4f}")
    print(f"  8-bit weights (shipped): top-1 agreement {agreement:.4f}, max |probability diff| {max_prob_diff:.3f}")
    print(f"Test accuracy on all {len(test_x):,} test images:")
    print(f"  PyTorch {torch_accuracy:.4f} | folded {exact_accuracy:.4f} | 8-bit weights {accuracy:.4f}")

    failures = []
    if exact_max_diff > args.float_tolerance:
        failures.append(
            f"the folded network's logits differ from PyTorch by {exact_max_diff:.2e} "
            f"(limit {args.float_tolerance:.0e})"
        )
    if exact_agreement < 1.0:
        failures.append(f"the folded network agrees with PyTorch on only {exact_agreement:.2%} of samples (need 100%)")
    if agreement < args.min_agreement:
        failures.append(
            f"with 8-bit weights, top-1 agrees with PyTorch on only {agreement:.2%} of samples "
            f"(need {args.min_agreement:.0%})"
        )
    if torch_accuracy - accuracy > args.max_accuracy_drop:
        failures.append(
            f"8-bit weights lose {torch_accuracy - accuracy:.2%} test accuracy (limit {args.max_accuracy_drop:.0%})"
        )
    if size_kb > args.max_size_kb:
        failures.append(f"the weight file is {size_kb:.0f} KB (budget {args.max_size_kb:.0f} KB)")
    if failures:
        print("\nPARITY CHECK FAILED", file=sys.stderr)
        for failure in failures:
            print(f"  - {failure}", file=sys.stderr)
        print(f"Nothing was written to {args.out_dir}.", file=sys.stderr)
        raise SystemExit(1)
    print("Parity check passed.")

    # 4. Calibrate ----------------------------------------------------------------
    # One number, fitted on validation images, that the page divides the logits by
    # so that "90%" is right about nine times in ten.
    temperature = fit_temperature(shipped.logits(val_x), val_y)
    correct = shipped_test_logits.argmax(1) == test_y
    ece_before = expected_calibration_error(softmax(shipped_test_logits).max(1), correct)
    ece_after = expected_calibration_error(softmax(shipped_test_logits, temperature).max(1), correct)
    print(f"Temperature {temperature:.3f}: calibration error on test images {ece_before:.3f} -> {ece_after:.3f}")

    # 5. Ship -------------------------------------------------------------------
    args.out_dir.mkdir(parents=True, exist_ok=True)
    weights_path = args.out_dir / WEIGHTS_NAME
    weights_path.write_bytes(weight_bytes)

    bitmaps = np.stack([np.frombuffer(base64.b64decode(s["bitmap"]), dtype=np.uint8) for s in fixture["samples"]])
    expected = shipped.logits(bitmaps)
    for sample_record, logits in zip(fixture["samples"], expected):
        sample_record["expected_logits"] = [round(float(v), 5) for v in logits]
    fixture["model"] = {"file": weights_path.name, "numpy": np.__version__}
    fixture["description"] += (
        " expected_logits are the shipped model's outputs for the official bitmap, computed with NumPy "
        "(doodle/runtime.py)."
    )
    (args.out_dir / "parity_fixture.json").write_text(
        json.dumps(fixture, separators=(",", ":")) + "\n", encoding="utf-8"
    )
    fixture_accuracy = float((expected.argmax(1) == np.array([s["label"] for s in fixture["samples"]])).mean())

    # One file says everything the page needs to know about the model, and which
    # weight file it is talking about: the page checks the hash, so a cached copy
    # of one can never be combined with a newer copy of the other.
    n_test = len(test_y)
    manifest = {
        "format": MANIFEST_FORMAT,
        "file": weights_path.name,
        "sha256": hashlib.sha256(weight_bytes).hexdigest(),
        "size_bytes": len(weight_bytes),
        "weights": "int8, one float32 scale per output; arithmetic in float32",
        "layers": exact.layers,
        "labels": outputs,
        "other_label": other_label,
        "temperature": round(temperature, 3),
        "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "calibration_error": {"raw": ece_before, "with_temperature": ece_after},
        "test_images": n_test,
        "test_accuracy": {"pytorch": torch_accuracy, "folded": exact_accuracy, "shipped": accuracy},
        "test_accuracy_ci95": {
            "pytorch": wilson_interval(round(torch_accuracy * n_test), n_test),
            "shipped": wilson_interval(round(accuracy * n_test), n_test),
        },
        "parity": {
            "samples": int(len(sample)),
            "folded_max_logit_diff": exact_max_diff,
            "folded_top1_agreement": exact_agreement,
            "shipped_top1_agreement": agreement,
        },
        "float32_size_bytes": 4 * sum(weight.size + bias.size for weight, bias in zip(exact.weights, exact.biases)),
    }
    (args.out_dir / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    for old in ("labels.json", "model_info.json", "doodle.onnx"):  # written by earlier versions of this script
        (args.out_dir / old).unlink(missing_ok=True)
    print(
        f"\nShipped: {weights_path} ({size_kb:.1f} KB), {MANIFEST_NAME}, "
        f"parity_fixture.json ({len(fixture['samples'])} drawings, model gets {fixture_accuracy:.1%} of them right)"
    )


if __name__ == "__main__":
    main()
