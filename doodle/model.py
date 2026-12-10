"""The doodle CNN: a few conv blocks, global average pooling, one linear layer."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


def conv_block(in_channels: int, out_channels: int, pool: bool) -> nn.Sequential:
    layers: list[nn.Module] = [
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    ]
    if pool:
        layers.append(nn.MaxPool2d(2))
    return nn.Sequential(*layers)


class DoodleNet(nn.Module):
    """Input: float32 [N, 1, 28, 28] in 0..1 with ink = 1. Output: logits [N, num_classes]."""

    def __init__(self, num_classes: int, widths: tuple[int, ...] = (32, 64, 256), dropout: float = 0.2):
        super().__init__()
        if len(widths) < 3:
            raise ValueError("widths needs at least three entries")
        self.widths = tuple(widths)
        # The first two blocks halve the resolution (28 -> 14 -> 7); any further blocks stay at 7x7.
        channels = (1, *self.widths)
        self.features = nn.Sequential(
            *(conv_block(channels[i], channels[i + 1], pool=i < 2) for i in range(len(self.widths)))
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.widths[-1], num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.classifier(self.dropout(x))


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def to_input(images_uint8: torch.Tensor) -> torch.Tensor:
    """uint8 [N, 784] dataset rows -> float32 [N, 1, 28, 28] in 0..1."""
    return images_uint8.reshape(-1, 1, 28, 28).float().div_(255.0)


@torch.no_grad()
def predict_logits(model: nn.Module, images: np.ndarray, batch_size: int = 2048) -> np.ndarray:
    """Logits for uint8 dataset rows [N, 784]."""
    tensor = torch.from_numpy(images)
    chunks = [model(to_input(tensor[i : i + batch_size])) for i in range(0, len(tensor), batch_size)]
    return torch.cat(chunks).numpy()


def load_checkpoint(path) -> tuple[DoodleNet, dict]:
    """Rebuild the model saved by ``doodle.train``. Returns ``(model in eval mode, checkpoint dict)``."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    # "labels" is the class list plus, when trained with one, the "something else" output.
    labels = checkpoint.get("labels", checkpoint["categories"])
    model = DoodleNet(len(labels), widths=tuple(checkpoint["widths"]))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint
