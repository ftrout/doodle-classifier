"""Train the doodle CNN on CPU with fixed seeds.

    python -m doodle.train                          # full run
    python -m doodle.train --per-class 300 --epochs 1  # smoke test

Besides the classes in categories.txt the model gets one extra output,
"something else", trained on a little of every other Quick, Draw! category, so
the demo can say when a drawing is none of the things it knows.

The demo runs the model while a drawing is still being made, so every epoch
also includes unfinished drawings of the classes (``python -m doodle.partials``
renders them); ``--partial-per-epoch 0`` trains on finished drawings only.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .data import (
    DATA_DIR,
    OTHER_LABEL,
    OTHER_PER_CATEGORY,
    ROOT,
    load_categories,
    load_other,
    load_partials,
    load_split,
)
from .model import DoodleNet, count_parameters, to_input

SHIFT = 2  # max random translation in pixels


def repo_relative(path: Path) -> str:
    """Path as written to the log: relative to the repo when inside it, so logs carry no home directory."""
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def random_shift(batch: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Translate each image by an independent offset in [-SHIFT, SHIFT] pixels, zero-filled."""
    n, _, height, width = batch.shape
    padded = nn.functional.pad(batch, (SHIFT, SHIFT, SHIFT, SHIFT))
    dy = torch.randint(0, 2 * SHIFT + 1, (n,), generator=generator)
    dx = torch.randint(0, 2 * SHIFT + 1, (n,), generator=generator)
    rows = (dy[:, None] + torch.arange(height))[:, :, None]
    cols = (dx[:, None] + torch.arange(width))[:, None, :]
    return padded[torch.arange(n)[:, None, None], 0, rows, cols].unsqueeze(1)


def random_tilt(batch: torch.Tensor, generator: torch.Generator, degrees: float, squeeze: float) -> torch.Tensor:
    """Tilt and squeeze about two thirds of the batch, as people's drawings are.

    The demo scales every drawing so its longer side fills the box, so a doodle
    drawn wider or taller than usual reaches the model with its *shorter* side
    shrunk, and a tilted one a little smaller overall (its bounding box grew).
    The remaining third is left untouched, pixel for pixel.
    """
    n = len(batch)
    chosen = torch.rand(n, generator=generator) < 2 / 3
    angle = (torch.rand(n, generator=generator) * 2 - 1) * math.radians(degrees) * chosen
    cos, sin = torch.cos(angle), torch.sin(angle)
    # Smaller after tilting: between no change and the worst case of a drawing that fills its box.
    fit = 1 - torch.rand(n, generator=generator) * (1 - 1 / (cos.abs() + sin.abs()))
    shrink = 1 - torch.rand(n, generator=generator) * squeeze * chosen
    wide = torch.rand(n, generator=generator) < 0.5
    scale_x = fit * torch.where(wide, torch.ones(n), shrink)
    scale_y = fit * torch.where(wide, shrink, torch.ones(n))
    # affine_grid maps output pixels back to input pixels, hence the divisions.
    zeros = torch.zeros(n)
    theta = torch.stack(
        [
            torch.stack([cos / scale_x, -sin / scale_y, zeros], dim=1),
            torch.stack([sin / scale_x, cos / scale_y, zeros], dim=1),
        ],
        dim=1,
    )
    grid = nn.functional.affine_grid(theta, list(batch.shape), align_corners=False)
    return nn.functional.grid_sample(batch, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


@torch.no_grad()
def limit_other_cost(model: nn.Module, images: torch.Tensor, labels: torch.Tensor, max_cost: float) -> dict:
    """Handicap the "something else" output until it costs at most ``max_cost`` accuracy on known drawings.

    Every known drawing the extra output claims is one the model can no longer
    get right, so there is a trade: catch more unknown drawings, or keep more
    accuracy on the real classes. This picks the point on that trade by
    subtracting a constant from the extra output's bias, chosen on validation
    images as the smallest handicap that keeps accuracy within ``max_cost`` of
    what the model scores when the extra output is ignored altogether.
    """
    model.eval()
    logits = torch.cat([model(to_input(images[i : i + 2048])) for i in range(0, len(images), 2048)])
    ceiling = (logits[:, :-1].argmax(1) == labels).float().mean().item()
    handicap = pick_handicap(logits, labels, max_cost)
    model.classifier.bias[-1] -= handicap
    return {"handicap": handicap, "val_acc_ignoring_other": ceiling}


def pick_handicap(logits: torch.Tensor, labels: torch.Tensor, max_cost: float) -> float:
    """The smallest handicap, in steps of 0.05, that keeps accuracy within ``max_cost`` of ignoring the last output."""
    # Counted in whole drawings: a share held in 32 bits can fall a hair short of the share it equals.
    needed = (logits[:, :-1].argmax(1) == labels).sum().item() - max_cost * len(labels) - 1e-6
    handicap = 0.0
    for step in range(0, 201):
        handicap = round(step * 0.05, 2)
        adjusted = logits.clone()
        adjusted[:, -1] -= handicap
        if (adjusted.argmax(1) == labels).sum().item() >= needed:
            return handicap
    raise ValueError(f"no handicap up to {handicap} keeps the cost within {max_cost}")


@torch.no_grad()
def accuracy(model: nn.Module, images: torch.Tensor, labels: torch.Tensor, batch_size: int = 2048) -> float:
    model.eval()
    correct = 0
    for start in range(0, len(images), batch_size):
        logits = model(to_input(images[start : start + batch_size]))
        correct += (logits.argmax(1) == labels[start : start + batch_size]).sum().item()
    return correct / len(images)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--per-class", type=int, default=10_000, help="rows per class before the 80/10/10 split")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=4e-3, help="peak learning rate of the one-cycle schedule")
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--widths", type=int, nargs="+", default=[32, 64, 256], help="channels of each conv block")
    parser.add_argument("--tilt", type=float, default=20.0, help="augmentation: max rotation in degrees (0 to disable)")
    parser.add_argument(
        "--squeeze", type=float, default=0.3, help="augmentation: max shrink of one axis (0 to disable)"
    )
    parser.add_argument(
        "--other-per-category",
        type=int,
        default=OTHER_PER_CATEGORY,
        help=f'rows per category for the "{OTHER_LABEL}" output; 0 trains without that output',
    )
    parser.add_argument(
        "--other-per-epoch",
        type=int,
        default=30_000,
        help=f'how many "{OTHER_LABEL}" drawings to use in each epoch (a fresh random subset every epoch)',
    )
    parser.add_argument(
        "--other-max-cost",
        type=float,
        default=0.01,
        help=f'most validation accuracy on the real classes that the "{OTHER_LABEL}" output may cost; '
        "after training, that output is handicapped just enough to stay within this",
    )
    parser.add_argument(
        "--partial-per-epoch",
        type=int,
        default=30_000,
        help="how many unfinished drawings of the classes to add to each epoch "
        "(a fresh random subset every epoch); 0 trains on finished drawings only",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=0, help="CPU threads to use (0: PyTorch's default)")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out", type=Path, default=ROOT / "checkpoints" / "model.pt")
    parser.add_argument("--log", type=Path, default=None, help="optional JSON file for the training history")
    args = parser.parse_args()

    seed_everything(args.seed)
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    categories = load_categories()
    split = load_split(args.per_class, seed=args.seed, data_dir=args.data_dir, categories=categories)
    train_x, train_y = (torch.from_numpy(a) for a in split["train"])
    val_x, val_y = (torch.from_numpy(a) for a in split["val"])

    # Optional extra output for drawings that are none of the classes.
    labels = list(categories)
    other_val_x = None
    n_known = len(train_x)
    other_per_epoch = 0
    if args.other_per_category > 0:
        other = load_other(args.other_per_category, seed=args.seed, data_dir=args.data_dir, categories=categories)
        other_index = len(labels)
        labels.append(OTHER_LABEL)
        other_train = torch.from_numpy(other["train"])
        other_val_x = torch.from_numpy(other["val"])
        other_per_epoch = min(args.other_per_epoch, len(other_train))
        train_x = torch.cat([train_x, other_train])
        train_y = torch.cat([train_y, torch.full((len(other_train),), other_index, dtype=torch.int64)])

    # Unfinished drawings of the classes, labelled as the class they are on the way to.
    n_finished = len(train_x)
    partial_per_epoch = 0
    partial_val = None
    if args.partial_per_epoch > 0:
        partial = load_partials(data_dir=args.data_dir, categories=categories)
        partial_train_x, partial_train_y = (torch.from_numpy(a) for a in partial["train"])
        partial_val = tuple(torch.from_numpy(a) for a in partial["val"])
        partial_per_epoch = min(args.partial_per_epoch, len(partial_train_x))
        train_x = torch.cat([train_x, partial_train_x])
        train_y = torch.cat([train_y, partial_train_y])

    model = DoodleNet(len(labels), widths=tuple(args.widths))
    epoch_size = n_known + other_per_epoch + partial_per_epoch
    steps_per_epoch = (epoch_size + args.batch_size - 1) // args.batch_size
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, total_steps=args.epochs * steps_per_epoch, pct_start=0.25
    )
    loss_fn = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    generator = torch.Generator().manual_seed(args.seed)

    mix = f"train {n_known:,}"
    if other_per_epoch:
        mix += f" + {other_per_epoch:,} of {n_finished - n_known:,} other per epoch"
    if partial_per_epoch:
        mix += f" + {partial_per_epoch:,} of {len(train_x) - n_finished:,} unfinished per epoch"
    print(
        f"{len(categories)} classes{f' + {OTHER_LABEL!r}' if other_val_x is not None else ''} | "
        f"{mix} | val {len(val_x):,} | "
        f"{count_parameters(model):,} parameters | {torch.get_num_threads()} CPU threads | torch {torch.__version__}"
    )

    history = []
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_started = time.perf_counter()
        # Every known drawing, plus fresh random subsets of the "other" and the unfinished drawings.
        pool = torch.arange(n_known)
        if other_per_epoch:
            extra = n_known + torch.randperm(n_finished - n_known, generator=generator)[:other_per_epoch]
            pool = torch.cat([pool, extra])
        if partial_per_epoch:
            extra = n_finished + torch.randperm(len(train_x) - n_finished, generator=generator)[:partial_per_epoch]
            pool = torch.cat([pool, extra])
        order = pool[torch.randperm(len(pool), generator=generator)]
        running_loss = 0.0
        running_correct = 0
        for step in range(steps_per_epoch):
            index = order[step * args.batch_size : (step + 1) * args.batch_size]
            inputs = random_shift(to_input(train_x[index]), generator)
            if args.tilt > 0 or args.squeeze > 0:
                inputs = random_tilt(inputs, generator, args.tilt, args.squeeze)
            targets = train_y[index]
            logits = model(inputs)
            loss = loss_fn(logits, targets)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            running_loss += loss.item() * len(index)
            running_correct += (logits.argmax(1) == targets).sum().item()

        val_acc = accuracy(model, val_x, val_y)
        record = {
            "epoch": epoch,
            "train_loss": running_loss / epoch_size,
            "train_acc": running_correct / epoch_size,
            "val_acc": val_acc,
            "seconds": time.perf_counter() - epoch_started,
        }
        note = ""
        if other_val_x is not None:
            # Share of unknown drawings (categories seen in training) sent to the extra output.
            other_target = torch.full((len(other_val_x),), len(labels) - 1, dtype=torch.int64)
            record["val_other_caught"] = accuracy(model, other_val_x, other_target)
            note = f"  other caught {record['val_other_caught']:.4f}"
        if partial_val is not None:
            record["val_unfinished_acc"] = accuracy(model, *partial_val)
            note += f"  unfinished {record['val_unfinished_acc']:.4f}"
        history.append(record)
        print(
            f"epoch {epoch:>2}/{args.epochs}  loss {record['train_loss']:.4f}  "
            f"train acc {record['train_acc']:.4f}  val acc {val_acc:.4f}{note}  {record['seconds']:.1f} s"
        )

    total_seconds = time.perf_counter() - started
    final = {"val_acc": history[-1]["val_acc"]}
    if other_val_x is not None:
        final.update(limit_other_cost(model, val_x, val_y, args.other_max_cost))
        final["val_acc"] = accuracy(model, val_x, val_y)
        other_target = torch.full((len(other_val_x),), len(labels) - 1, dtype=torch.int64)
        final["val_other_caught"] = accuracy(model, other_val_x, other_target)
        print(
            f"{OTHER_LABEL!r} output handicapped by {final['handicap']:.2f}: val acc {final['val_acc']:.4f} "
            f"({final['val_acc_ignoring_other']:.4f} if it is ignored), other caught {final['val_other_caught']:.4f}"
        )
    print(
        f"Training took {total_seconds:.1f} s ({total_seconds / 60:.1f} min). Final val accuracy {final['val_acc']:.4f}"
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "categories": categories,
            "labels": labels,
            "other_per_category": args.other_per_category,
            "partial_per_epoch": partial_per_epoch,
            "widths": list(args.widths),
            "per_class": args.per_class,
            "seed": args.seed,
            "history": history,
            "final": final,
            "train_seconds": total_seconds,
        },
        args.out,
    )
    print(f"Saved {args.out}")

    if args.log:
        args.log.parent.mkdir(parents=True, exist_ok=True)
        args.log.write_text(
            json.dumps(
                {
                    "parameters": count_parameters(model),
                    "train_seconds": total_seconds,
                    "cpu_threads": torch.get_num_threads(),
                    "torch": torch.__version__,
                    "args": {k: (repo_relative(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
                    "history": history,
                    "final": final,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"Wrote {args.log}")


if __name__ == "__main__":
    main()
