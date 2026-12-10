"""How much the results move from one training run to the next.

    python -m doodle.train --seed 1 --out checkpoints/seed1.pt
    python -m doodle.train --seed 2 --out checkpoints/seed2.pt
    python -m doodle.seeds checkpoints/model.pt checkpoints/seed1.pt checkpoints/seed2.pt

Writes ``reports/seeds.json``. The seed decides the train/validation/test
split, the starting weights, the order of the drawings and the augmentation,
so each run is scored on its own test split. The 95% intervals in
``reports/metrics.json`` say how far one model's score could be from its true
accuracy given the size of its test set; this says how far a re-run of the
whole recipe lands from the last one.

These are the PyTorch checkpoints, not int8 exports: only the shipped run is
exported.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .data import DATA_DIR, ROOT, load_other, load_split
from .metrics import softmax, spread, unknown_report
from .model import load_checkpoint, predict_logits

MEASURES = ("top1_accuracy", "known_sent_to_other", "other_recognized", "never_trained_recognized")


def score(path: Path, data_dir: Path) -> dict:
    """Test-split results of one checkpoint."""
    model, checkpoint = load_checkpoint(path)
    names = checkpoint["categories"]
    if len(checkpoint.get("labels", names)) == len(names):
        raise SystemExit(f"{path} was trained without the extra output; nothing to compare")
    other_index = len(names)
    seed = checkpoint["seed"]
    images, labels = load_split(checkpoint["per_class"], seed=seed, data_dir=data_dir, categories=names)["test"]
    predictions = predict_logits(model, images).argmax(1)
    other = load_other(checkpoint["other_per_category"], seed=seed, data_dir=data_dir, categories=names)

    def recognized(rows: np.ndarray) -> float:
        return unknown_report(softmax(predict_logits(model, rows)), other_index)["recognized_as_unknown"]

    return {
        "seed": seed,
        "train_seconds": checkpoint.get("train_seconds"),
        "top1_accuracy": float((predictions == labels).mean()),
        "known_sent_to_other": float((predictions == other_index).mean()),
        "other_recognized": recognized(other["test"]),
        "never_trained_recognized": recognized(np.concatenate(list(other["novel"].values()))),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoints", type=Path, nargs="+", help="checkpoints of runs that differ only in --seed")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out", type=Path, default=ROOT / "reports" / "seeds.json")
    args = parser.parse_args()

    runs = [score(path, args.data_dir) for path in args.checkpoints]
    if len({run["seed"] for run in runs}) < len(runs):
        raise SystemExit("two of these checkpoints were trained with the same seed")
    summary = {measure: spread([run[measure] for run in runs]) for measure in MEASURES}
    for run in runs:
        print(f"seed {run['seed']}: " + "  ".join(f"{measure} {run[measure]:.4f}" for measure in MEASURES))
    for measure, entry in summary.items():
        print(f"{measure:<26} mean {entry['mean']:.4f}  from {entry['min']:.4f} to {entry['max']:.4f}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"runs": runs, "summary": summary}, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
