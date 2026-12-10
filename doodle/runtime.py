"""Running an exported model with ONNX Runtime, and reading the manifest that ships beside it."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

INPUT_NAME = "input"
OUTPUT_NAME = "logits"
MANIFEST_NAME = "model.json"
MANIFEST_FORMAT = 1


def to_float(images_uint8: np.ndarray) -> np.ndarray:
    """uint8 [N, 784] -> float32 [N, 1, 28, 28] in 0..1, the model's input convention."""
    return (images_uint8.reshape(-1, 1, 28, 28).astype(np.float32)) / 255.0


def onnx_session(path: Path) -> ort.InferenceSession:
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def run_onnx(model: Path | ort.InferenceSession, images_uint8: np.ndarray, batch_size: int = 1000) -> np.ndarray:
    """Logits for uint8 dataset rows. ``model`` is a session, or the path of a model file to open."""
    session = model if isinstance(model, ort.InferenceSession) else onnx_session(model)
    chunks = [
        session.run([OUTPUT_NAME], {INPUT_NAME: to_float(images_uint8[i : i + batch_size])})[0]
        for i in range(0, len(images_uint8), batch_size)
    ]
    return np.concatenate(chunks)


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_manifest(model_dir: Path) -> dict:
    """The shipped model's ``model.json``, after checking that the model file beside it is the one it describes."""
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
