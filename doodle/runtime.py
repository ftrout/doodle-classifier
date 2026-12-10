"""The shipped model: its file format, and a NumPy forward pass that runs it.

The page does not use a machine-learning runtime. ``docs/net.js`` computes the
network's forward pass in plain JavaScript, from a small file of weights that
``python -m doodle.export`` writes. This module is the same thing in Python:
it writes and reads that file and runs the network with NumPy, so that every
number in ``reports/`` is measured on the weights the page really loads, and
the JavaScript has a reference to be tested against.

The network is a stack of 3x3 convolutions (stride 1, zero padding 1, ReLU,
optionally followed by 2x2 max-pooling), a global average, and one linear
layer. Batch normalisation is folded into the convolutions before export.

``model.json`` (the manifest) lists the layers::

    {"kind": "conv3x3", "in": 1, "out": 32, "pool": true}
    {"kind": "linear", "in": 256, "out": 31}

and the weight file holds, little-endian, for every layer in order
``scale`` then ``bias`` (float32, one per output), and after all of those, for
every layer in order, its weights as int8: ``[ky, kx, in, out]`` for a
convolution, ``[in, out]`` for the linear layer. A weight's value is its int8
times the ``scale`` of its output. Only the storage is 8-bit: the arithmetic
is ordinary float32.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

MANIFEST_NAME = "model.json"
MANIFEST_FORMAT = 2
WEIGHTS_NAME = "doodle.bin"
SIDE = 28
CONV, LINEAR = "conv3x3", "linear"


def weight_shape(layer: dict) -> tuple[int, ...]:
    if layer["kind"] == CONV:
        return (3, 3, layer["in"], layer["out"])
    if layer["kind"] == LINEAR:
        return (layer["in"], layer["out"])
    raise ValueError(f"unknown kind of layer {layer.get('kind')!r}")


def check_layers(layers: list[dict]) -> None:
    """The one shape of network this format describes: convolutions that fit together, then one linear layer."""
    if len(layers) < 2 or layers[-1]["kind"] != LINEAR or any(layer["kind"] != CONV for layer in layers[:-1]):
        raise ValueError("a network is one or more conv3x3 layers followed by one linear layer")
    channels, side = 1, SIDE
    for layer in layers:
        if layer["in"] != channels:
            raise ValueError(f"layer takes {layer['in']} channels but is given {channels}")
        if layer.get("pool"):
            if layer["kind"] != CONV or side % 2:
                raise ValueError(f"cannot halve a {side}x{side} image")
            side //= 2
        channels = layer["out"]


def quantize(weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Float weights ``[..., out]`` -> ``(int8 of the same shape, float32 scale per output)``."""
    largest = np.abs(weights).reshape(-1, weights.shape[-1]).max(axis=0)
    scale = np.where(largest > 0, largest / 127.0, 1.0).astype(np.float32)
    return np.clip(np.rint(weights / scale), -127, 127).astype(np.int8), scale


class Network:
    """A network as the page runs it: ``layers`` as in the manifest, float32 ``weights`` and ``biases`` per layer."""

    def __init__(self, layers: list[dict], weights: list[np.ndarray], biases: list[np.ndarray]):
        check_layers(layers)
        for layer, weight, bias in zip(layers, weights, biases, strict=True):
            if weight.shape != weight_shape(layer) or bias.shape != (layer["out"],):
                raise ValueError(f"weights {weight.shape} / bias {bias.shape} do not fit {layer}")
        self.layers = layers
        self.weights = [np.ascontiguousarray(weight, dtype=np.float32) for weight in weights]
        self.biases = [np.ascontiguousarray(bias, dtype=np.float32) for bias in biases]

    @property
    def outputs(self) -> int:
        return self.layers[-1]["out"]

    def quantized(self) -> Network:
        """The same network with its weights rounded to what the weight file can hold."""
        rounded = [values.astype(np.float32) * scale for values, scale in map(quantize, self.weights)]
        return Network(self.layers, rounded, self.biases)

    def to_bytes(self) -> bytes:
        """The weight file. Weights are rounded to int8 here; ``quantized()`` gives the network it describes."""
        pairs = [quantize(weight) for weight in self.weights]
        floats = [(scale, bias) for (_, scale), bias in zip(pairs, self.biases)]
        return b"".join(part.astype("<f4").tobytes() for pair in floats for part in pair) + b"".join(
            values.tobytes() for values, _ in pairs
        )

    @classmethod
    def from_bytes(cls, layers: list[dict], data: bytes) -> Network:
        check_layers(layers)
        expected = sum(8 * layer["out"] + int(np.prod(weight_shape(layer))) for layer in layers)
        if len(data) != expected:
            raise ValueError(f"the weight file is {len(data)} bytes; these layers need {expected}")
        offset = 0
        scales, biases = [], []
        for layer in layers:
            for store in (scales, biases):
                store.append(np.frombuffer(data, dtype="<f4", count=layer["out"], offset=offset).astype(np.float32))
                offset += 4 * layer["out"]
        weights = []
        for layer, scale in zip(layers, scales):
            shape = weight_shape(layer)
            values = np.frombuffer(data, dtype=np.int8, count=int(np.prod(shape)), offset=offset).reshape(shape)
            offset += values.size
            weights.append(values.astype(np.float32) * scale)
        return cls(layers, weights, biases)

    @classmethod
    def load(cls, model_dir: Path) -> Network:
        """The network in ``model_dir``, after checking the weight file against its manifest."""
        manifest = load_manifest(model_dir)
        return cls.from_bytes(manifest["layers"], (model_dir / manifest["file"]).read_bytes())

    def logits(self, images_uint8: np.ndarray, batch_size: int = 500) -> np.ndarray:
        """Logits ``[N, outputs]`` for uint8 dataset rows ``[N, 784]``."""
        chunks = [self._forward(images_uint8[i : i + batch_size]) for i in range(0, len(images_uint8), batch_size)]
        return np.concatenate(chunks) if chunks else np.zeros((0, self.outputs), dtype=np.float32)

    def _forward(self, images_uint8: np.ndarray) -> np.ndarray:
        x = images_uint8.reshape(-1, SIDE, SIDE, 1).astype(np.float32) / np.float32(255.0)  # [n, y, x, channel]
        for layer, weight, bias in zip(self.layers[:-1], self.weights, self.biases):
            n, side, _, channels = x.shape
            padded = np.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)))
            # windows[n, y, x, channel, ky, kx] is the input under each of the nine taps.
            windows = np.lib.stride_tricks.sliding_window_view(padded, (3, 3), axis=(1, 2))
            taps = windows.transpose(0, 1, 2, 4, 5, 3).reshape(n * side * side, 9 * channels)
            x = np.maximum(taps @ weight.reshape(9 * channels, -1) + bias, 0).reshape(n, side, side, -1)
            if layer.get("pool"):
                x = x.reshape(n, side // 2, 2, side // 2, 2, -1).max(axis=(2, 4))
        return x.mean(axis=(1, 2), dtype=np.float32) @ self.weights[-1] + self.biases[-1]


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_manifest(model_dir: Path) -> dict:
    """The shipped model's ``model.json``, after checking that the weight file beside it is the one it describes."""
    path = model_dir / MANIFEST_NAME
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run `python -m doodle.export` first")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("format") != MANIFEST_FORMAT:
        raise ValueError(f"{path}: unsupported manifest format {manifest.get('format')!r}")
    actual = sha256_of(model_dir / manifest["file"])
    if actual != manifest["sha256"]:
        raise ValueError(f"{model_dir / manifest['file']} is not the file {path} describes (sha256 {actual})")
    return manifest
