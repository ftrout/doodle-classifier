"""Export the trained model to ONNX, quantize it to int8, and verify parity.

    python -m doodle.export

Steps:
  1. PyTorch -> fp32 ONNX (single self-contained file).
  2. Static int8 quantization (QDQ, 7-bit weights), calibrated on training images.
  3. Parity check on held-out test images: fp32 ONNX must match PyTorch
     numerically; int8 ONNX must agree on top-1 and keep its accuracy.
     Any failure exits non-zero.
  4. Fit the temperature that makes the shipped model's percentages honest
     (on validation images), for the page to apply.
  5. Write the shipped model, its manifest ``model.json`` (labels, temperature
     and the model file's SHA-256, which the page checks) and
     ``parity_fixture.json`` (expected outputs for the JavaScript tests) to
     the output directory.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process

from .data import DATA_DIR, ROOT, load_other, load_split
from .make_fixture import FIXTURE_PATH
from .metrics import expected_calibration_error, fit_temperature, softmax, wilson_interval
from .model import load_checkpoint, predict_logits
from .runtime import (
    INPUT_NAME,
    MANIFEST_FORMAT,
    MANIFEST_NAME,
    OUTPUT_NAME,
    onnx_session,
    run_onnx,
    sha256_of,
    to_float,
)


class TrainImageReader(CalibrationDataReader):
    """Feeds training images to the quantizer so it can measure activation ranges."""

    def __init__(self, images: np.ndarray, batch_size: int = 100):
        self.batches = iter(
            {INPUT_NAME: to_float(images[i : i + batch_size])} for i in range(0, len(images), batch_size)
        )

    def get_next(self):
        return next(self.batches, None)


def calibration_sample(train: np.ndarray, other_train: np.ndarray | None, size: int, rng: np.random.Generator):
    """Images for the quantizer to measure activation ranges on.

    Mostly drawings of the classes plus, when the model has a "something else"
    output, one unknown drawing for every eight: the model sees those in use.
    Both are random samples, so every unknown category has the same chance.
    """
    if other_train is None or len(other_train) == 0:
        return train[rng.choice(len(train), size=min(size, len(train)), replace=False)]
    n_other = min(size // 9, len(other_train))
    n_known = min(size - n_other, len(train))
    return np.concatenate(
        [
            train[rng.choice(len(train), size=n_known, replace=False)],
            other_train[rng.choice(len(other_train), size=n_other, replace=False)],
        ]
    )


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


def strip_debug_metadata(path: Path) -> None:
    """Remove the exporter's per-node debug metadata.

    The PyTorch exporter records a Python stack trace for every node, which
    embeds absolute paths from the exporting machine and adds bytes. None of it
    is needed to run the model.
    """
    proto = onnx.load(str(path))
    for node in proto.graph.node:
        del node.metadata_props[:]
        node.doc_string = ""
    for value in list(proto.graph.value_info) + list(proto.graph.input) + list(proto.graph.output):
        del value.metadata_props[:]
        value.doc_string = ""
    proto.doc_string = ""
    proto.graph.doc_string = ""
    onnx.save(proto, str(path))


def export_fp32(model: torch.nn.Module, path: Path) -> None:
    example = torch.zeros(2, 1, 28, 28)
    program = torch.onnx.export(
        model,
        (example,),
        dynamo=True,
        input_names=[INPUT_NAME],
        output_names=[OUTPUT_NAME],
        dynamic_shapes=({0: "batch"},),
        external_data=False,
    )
    program.save(str(path), external_data=False)
    strip_debug_metadata(path)
    onnx.checker.check_model(onnx.load(str(path)))
    stray = path.with_name(path.name + ".data")
    if stray.exists():
        raise SystemExit(f"export wrote external weights to {stray}; expected a single self-contained file")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints" / "model.pt")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--build-dir", type=Path, default=ROOT / "build", help="intermediate ONNX files")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "docs" / "model", help="shipped model + metadata")
    parser.add_argument("--ship", choices=["int8", "fp32"], default="int8", help="which model the demo loads")
    parser.add_argument("--parity-samples", type=int, default=1000)
    parser.add_argument("--calibration-samples", type=int, default=1000)
    parser.add_argument("--fp32-tolerance", type=float, default=1e-3, help="max |logit difference| vs PyTorch")
    parser.add_argument("--int8-min-agreement", type=float, default=0.98, help="min top-1 agreement vs PyTorch")
    parser.add_argument("--int8-max-accuracy-drop", type=float, default=0.01)
    parser.add_argument("--max-size-kb", type=float, default=1024.0, help="size budget for the shipped model")
    args = parser.parse_args()

    model, checkpoint = load_checkpoint(args.checkpoint)
    names = checkpoint["categories"]
    outputs = checkpoint.get("labels", names)  # the classes plus, when trained with it, "something else"
    other_label = outputs[len(names)] if len(outputs) > len(names) else None
    split = load_split(checkpoint["per_class"], seed=checkpoint["seed"], data_dir=args.data_dir, categories=names)
    train_x, _ = split["train"]
    val_x, val_y = split["val"]
    test_x, test_y = split["test"]
    rng = np.random.default_rng(checkpoint["seed"])
    other_train = None
    if other_label is not None:
        other = load_other(
            checkpoint["other_per_category"], seed=checkpoint["seed"], data_dir=args.data_dir, categories=names
        )
        other_train = other["train"]
    # Before anything is computed: a fixture built for other classes would make the JS tests meaningless.
    fixture = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    check_fixture(fixture, names)

    args.build_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = args.build_dir / "doodle_fp32.onnx"
    prep_path = args.build_dir / "doodle_fp32_prep.onnx"
    int8_path = args.build_dir / "doodle_int8.onnx"

    # 1. Export -----------------------------------------------------------------
    export_fp32(model, fp32_path)
    opset = onnx.load(str(fp32_path)).opset_import[0].version
    print(f"fp32 ONNX: {fp32_path}  {fp32_path.stat().st_size / 1024:.1f} KB  (opset {opset})")

    # 2. Quantize ---------------------------------------------------------------
    quant_pre_process(str(fp32_path), str(prep_path))
    calibration = calibration_sample(train_x, other_train, args.calibration_samples, rng)
    quantize_static(
        str(prep_path),
        str(int8_path),
        TrainImageReader(calibration),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        # 7-bit weights. With full 8-bit weights, ONNX Runtime's integer kernels
        # on x86 CPUs without VNNI can overflow a 16-bit intermediate sum, so the
        # same model gives different answers on different machines.
        reduce_range=True,
    )
    print(f"int8 ONNX: {int8_path}  {int8_path.stat().st_size / 1024:.1f} KB")

    # 3. Parity -----------------------------------------------------------------
    # Each model runs once over the whole test split; the parity sample is a subset of it.
    fp32_session, int8_session = onnx_session(fp32_path), onnx_session(int8_path)
    torch_test_logits = predict_logits(model, test_x)
    fp32_test_logits = run_onnx(fp32_session, test_x)
    int8_test_logits = run_onnx(int8_session, test_x)

    sample = rng.choice(len(test_x), size=min(args.parity_samples, len(test_x)), replace=False)
    torch_logits, fp32_logits, int8_logits = (
        logits[sample] for logits in (torch_test_logits, fp32_test_logits, int8_test_logits)
    )

    fp32_max_diff = float(np.abs(fp32_logits - torch_logits).max())
    fp32_agreement = float((fp32_logits.argmax(1) == torch_logits.argmax(1)).mean())
    int8_agreement = float((int8_logits.argmax(1) == torch_logits.argmax(1)).mean())
    int8_max_prob_diff = float(np.abs(softmax(int8_logits) - softmax(torch_logits)).max())

    torch_accuracy = float((torch_test_logits.argmax(1) == test_y).mean())
    fp32_accuracy = float((fp32_test_logits.argmax(1) == test_y).mean())
    int8_accuracy = float((int8_test_logits.argmax(1) == test_y).mean())

    print(f"\nParity on {len(sample)} held-out test images (vs PyTorch):")
    print(f"  fp32 ONNX: max |logit diff| {fp32_max_diff:.2e}, top-1 agreement {fp32_agreement:.4f}")
    print(f"  int8 ONNX: top-1 agreement {int8_agreement:.4f}, max |probability diff| {int8_max_prob_diff:.3f}")
    print(f"Test accuracy on all {len(test_x):,} test images:")
    print(f"  PyTorch {torch_accuracy:.4f} | fp32 ONNX {fp32_accuracy:.4f} | int8 ONNX {int8_accuracy:.4f}")

    failures = []
    if fp32_max_diff > args.fp32_tolerance:
        failures.append(
            f"fp32 ONNX logits differ from PyTorch by {fp32_max_diff:.2e} (limit {args.fp32_tolerance:.0e})"
        )
    if fp32_agreement < 1.0:
        failures.append(f"fp32 ONNX top-1 agrees with PyTorch on only {fp32_agreement:.2%} of samples (need 100%)")
    if int8_agreement < args.int8_min_agreement:
        failures.append(
            f"int8 ONNX top-1 agrees with PyTorch on only {int8_agreement:.2%} of samples "
            f"(need {args.int8_min_agreement:.0%})"
        )
    if torch_accuracy - int8_accuracy > args.int8_max_accuracy_drop:
        failures.append(
            f"int8 ONNX loses {torch_accuracy - int8_accuracy:.2%} test accuracy "
            f"(limit {args.int8_max_accuracy_drop:.0%})"
        )

    shipped_source, shipped_session, shipped_test_logits = (
        (int8_path, int8_session, int8_test_logits)
        if args.ship == "int8"
        else (fp32_path, fp32_session, fp32_test_logits)
    )
    shipped_kb = shipped_source.stat().st_size / 1024
    if shipped_kb > args.max_size_kb:
        failures.append(f"shipped model is {shipped_kb:.0f} KB (budget {args.max_size_kb:.0f} KB)")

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
    temperature = fit_temperature(run_onnx(shipped_session, val_x), val_y)
    shipped_correct = shipped_test_logits.argmax(1) == test_y
    ece_before = expected_calibration_error(softmax(shipped_test_logits).max(1), shipped_correct)
    ece_after = expected_calibration_error(softmax(shipped_test_logits, temperature).max(1), shipped_correct)
    print(f"Temperature {temperature:.3f}: calibration error on test images {ece_before:.3f} -> {ece_after:.3f}")

    # 5. Ship -------------------------------------------------------------------
    args.out_dir.mkdir(parents=True, exist_ok=True)
    shipped_path = args.out_dir / "doodle.onnx"
    shutil.copyfile(shipped_source, shipped_path)

    bitmaps = np.stack([np.frombuffer(base64.b64decode(s["bitmap"]), dtype=np.uint8) for s in fixture["samples"]])
    expected = run_onnx(shipped_path, bitmaps)
    for sample_record, logits in zip(fixture["samples"], expected):
        sample_record["expected_logits"] = [round(float(v), 5) for v in logits]
    fixture["model"] = {"file": shipped_path.name, "precision": args.ship, "onnxruntime": ort.__version__}
    fixture["description"] += (
        " expected_logits are the shipped model's outputs for the official bitmap, computed by onnxruntime in Python."
    )
    (args.out_dir / "parity_fixture.json").write_text(
        json.dumps(fixture, separators=(",", ":")) + "\n", encoding="utf-8"
    )
    fixture_accuracy = float((expected.argmax(1) == np.array([s["label"] for s in fixture["samples"]])).mean())

    # One file says everything the page needs to know about the model, and which
    # model file it is talking about: the page checks the hash, so a cached copy
    # of one can never be combined with a newer copy of the other.
    n_test = len(test_y)
    manifest = {
        "format": MANIFEST_FORMAT,
        "file": shipped_path.name,
        "sha256": sha256_of(shipped_path),
        "size_bytes": shipped_path.stat().st_size,
        "precision": args.ship,
        "labels": outputs,
        "other_label": other_label,
        "temperature": round(temperature, 3),
        "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "calibration_error": {"raw": ece_before, "with_temperature": ece_after},
        "opset": opset,
        "test_images": n_test,
        "test_accuracy": {"pytorch": torch_accuracy, "onnx_fp32": fp32_accuracy, "onnx_int8": int8_accuracy},
        "test_accuracy_ci95": {
            "pytorch": wilson_interval(round(torch_accuracy * n_test), n_test),
            "onnx_fp32": wilson_interval(round(fp32_accuracy * n_test), n_test),
            "onnx_int8": wilson_interval(round(int8_accuracy * n_test), n_test),
        },
        "parity": {
            "samples": int(len(sample)),
            "fp32_max_logit_diff": fp32_max_diff,
            "fp32_top1_agreement": fp32_agreement,
            "int8_top1_agreement": int8_agreement,
        },
        "fp32_size_bytes": fp32_path.stat().st_size,
        "int8_size_bytes": int8_path.stat().st_size,
    }
    (args.out_dir / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    for old in ("labels.json", "model_info.json"):  # written by earlier versions of this script
        (args.out_dir / old).unlink(missing_ok=True)
    print(
        f"\nShipped {args.ship} model: {shipped_path} ({shipped_kb:.1f} KB), {MANIFEST_NAME}, "
        f"parity_fixture.json ({len(fixture['samples'])} drawings, model gets {fixture_accuracy:.1%} of them right)"
    )


if __name__ == "__main__":
    main()
