"""Quick, Draw! data access: category list, ranged downloads and seeded splits.

The dataset's 28x28 bitmaps live in one ``.npy`` file per category, each around
100 MB. We only need a few thousand rows per class, so instead of downloading
whole files we read the ``.npy`` header and fetch just the rows we want with
HTTP Range requests.

Every category's drawings are in the same order in all of the dataset's files
(bitmaps, simplified strokes, raw strokes). Three things read from them, and
each keeps to its own part of that order so that no drawing can serve two of
them:

  - the bitmaps for training, validation and testing come from the first
    ``BITMAP_REGION`` of the rows, in blocks spread evenly over that range;
  - the timed drawings that ``tools/probe.mjs`` replays start ``TIMED_START``
    of the way into the raw stroke file (``doodle.fetch_timed``);
  - the strokes that training turns into unfinished drawings start
    ``PARTIAL_START`` of the way into the simplified stroke file
    (``doodle.partials``).

The first is a share of the rows and the other two are shares of the bytes;
``python -m doodle.partials --check-regions`` measures which rows those byte
offsets really are.
"""

from __future__ import annotations

import ast
import http.client
import json
import os
import struct
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
CATEGORIES_FILE = ROOT / "categories.txt"
ALL_CATEGORIES_FILE = ROOT / "all_categories.txt"

# The model has one extra output for drawings that are none of its classes. It
# is trained on a little of every other Quick, Draw! category, except these few,
# which are never trained on at all so that evaluation can ask how the model
# treats something it has truly never seen.
OTHER_LABEL = "something else"
NOVEL_CATEGORIES = ("banana", "clock", "dog", "door", "face", "hand", "shoe", "The Eiffel Tower")

BITMAP_URL = "https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/"
SIMPLIFIED_URL = "https://storage.googleapis.com/quickdraw_dataset/full/simplified/"

RAW_URL = "https://storage.googleapis.com/quickdraw_dataset/full/raw/"

IMAGE_SIDE = 28
IMAGE_PIXELS = IMAGE_SIDE * IMAGE_SIDE

# Which part of every category file each use reads from (see the module docstring).
BITMAP_REGION = 0.4
TIMED_START = 0.6
PARTIAL_START = 0.75
DEFAULT_BLOCKS = 20

PER_CLASS = 10_000  # drawings per class, before the 80/10/10 split
OTHER_PER_CATEGORY = 1_000  # drawings from each category the model has no class for


def load_categories(path: Path = CATEGORIES_FILE) -> list[str]:
    """Category names, one per line. Line order is the class index."""
    names = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate category in {path}")
    return names


def unknown_categories(categories: list[str]) -> list[str]:
    """Names that are not Quick, Draw! categories (a typo in categories.txt, or the wrong capitals)."""
    dataset = set(load_categories(ALL_CATEGORIES_FILE))
    return [name for name in categories if name not in dataset]


# A request that failed with one of these may succeed if it is simply sent again.
RETRYABLE_HTTP_STATUS = (408, 429)


def fetch_range(url: str, start: int, end: int, retries: int = 6) -> bytes:
    """Bytes ``start..end`` (inclusive) of ``url``.

    Raises if the server ignores the Range header. A connection that drops
    part-way is resumed from the last byte received rather than restarted.
    An attempt that fails, or that ends without delivering a single byte,
    counts against ``retries``, so a server that keeps hanging up cannot keep
    this looping for ever.
    """
    wanted = end - start + 1
    received = bytearray()
    failures = 0
    while len(received) < wanted:
        before = len(received)
        failure: Exception | None = None
        request = urllib.request.Request(url, headers={"Range": f"bytes={start + len(received)}-{end}"})
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                if response.status != 206:
                    raise RuntimeError(f"expected HTTP 206 for a range request, got {response.status}: {url}")
                while chunk := response.read(1 << 16):
                    received += chunk
        except RuntimeError:
            raise
        except (http.client.HTTPException, OSError) as error:  # URLError and timeouts are OSErrors
            if (
                isinstance(error, urllib.error.HTTPError)
                and 400 <= error.code < 500
                and error.code not in RETRYABLE_HTTP_STATUS
            ):
                if error.code == 416:
                    raise RuntimeError(f"byte {start + before} is past the end of {url}") from error
                raise RuntimeError(f"HTTP {error.code} for {url}") from error
            if isinstance(error, http.client.IncompleteRead):
                received += error.partial
            failure = error
        if failure is None and len(received) > before:
            continue  # progress; if the response was cut short, the next request resumes from here
        failures += 1
        if failures > retries:
            raise RuntimeError(f"download failed after {retries} retries: {url}") from failure
        time.sleep(min(1.0 * failures, 5.0))
    if len(received) != wanted:
        raise RuntimeError(f"wanted {wanted} bytes, got {len(received)}: {url}")
    return bytes(received)


def parse_npy_header(head: bytes) -> tuple[int, tuple[int, ...], str]:
    """Return ``(data_offset, shape, dtype_descr)`` from the first bytes of an .npy file."""
    if head[:6] != b"\x93NUMPY":
        raise ValueError("not an .npy file")
    major = head[6]
    if major == 1:
        (header_len,) = struct.unpack("<H", head[8:10])
        offset = 10 + header_len
        text = head[10:offset]
    elif major in (2, 3):
        (header_len,) = struct.unpack("<I", head[8:12])
        offset = 12 + header_len
        text = head[12:offset]
    else:
        raise ValueError(f"unsupported .npy version {major}")
    if len(head) < offset:
        raise ValueError("need more bytes to read the .npy header")
    # The header is downloaded, so its shape is checked before anything is read from it.
    try:
        meta = ast.literal_eval(text.decode("latin1"))
    except (ValueError, SyntaxError, MemoryError, RecursionError) as error:
        raise ValueError("unreadable .npy header") from error
    if (
        not isinstance(meta, dict)
        or not isinstance(meta.get("descr"), str)
        or not isinstance(meta.get("shape"), tuple)
        or not all(isinstance(n, int) and n >= 0 for n in meta["shape"])
    ):
        raise ValueError(f"malformed .npy header: {text[:80]!r}")
    if meta.get("fortran_order"):
        raise ValueError("fortran-ordered .npy is not supported")
    return offset, meta["shape"], meta["descr"]


def category_url(base: str, name: str, suffix: str) -> str:
    return base + urllib.parse.quote(name) + suffix


def novel_categories(categories: list[str] | None = None) -> list[str]:
    """The held-out categories, less any that categories.txt has turned into a class.

    Without that exception a class would be evaluated as "never trained on".
    """
    known = set(categories or load_categories())
    return [name for name in NOVEL_CATEGORIES if name not in known]


def other_categories(categories: list[str] | None = None) -> list[str]:
    """Dataset categories that are neither one of the model's classes nor held out as novel."""
    known = set(categories or load_categories()) | set(NOVEL_CATEGORIES)
    return [name for name in load_categories(ALL_CATEGORIES_FILE) if name not in known]


def bitmap_path(name: str, data_dir: Path = DATA_DIR, group: str = "bitmaps") -> Path:
    return data_dir / group / f"{name}.npy"


def block_starts(name: str, rows: int, available: int, blocks: int, seed: int = 0) -> list[tuple[int, int]]:
    """Where to read ``rows`` rows from a file of ``available``: ``[(first row, count), ...]``.

    The first ``BITMAP_REGION`` of the file is cut into ``blocks`` equal
    stretches and one run of rows is taken from a seeded random place in each,
    so the sample covers that whole range for the price of ``blocks`` requests.
    The places depend only on the arguments, so a repeated download fetches the
    same rows. ``blocks=1`` takes the first rows of the file.
    """
    rows = min(rows, available)
    region = max(rows, int(available * BITMAP_REGION))
    blocks = max(1, min(blocks, rows))
    if blocks == 1 or rows >= region:
        return [(0, rows)]
    rng = np.random.default_rng([seed, zlib.crc32(name.encode("utf-8"))])
    edges = np.linspace(0, region, blocks + 1).astype(np.int64)
    sizes = np.full(blocks, rows // blocks, dtype=np.int64)
    sizes[: rows % blocks] += 1
    starts = []
    for low, high, size in zip(edges[:-1], edges[1:], sizes):
        slack = int(high - low - size)
        starts.append((int(low) + (int(rng.integers(0, slack + 1)) if slack > 0 else 0), int(size)))
    return starts


def bitmap_file(name: str) -> tuple[str, int, int]:
    """Where a category's bitmaps are: ``(url, byte offset of the first row, number of rows)``."""
    url = category_url(BITMAP_URL, name, ".npy")
    offset, shape, descr = parse_npy_header(fetch_range(url, 0, 511))
    if len(shape) != 2 or shape[1] != IMAGE_PIXELS or descr != "|u1":
        raise ValueError(f"unexpected array layout for {name}: shape={shape} dtype={descr}")
    return url, offset, shape[0]


def fetch_bitmap_head(name: str, rows: int) -> np.ndarray:
    """The first ``rows`` bitmaps of a category, read from the dataset itself.

    Not from the local download, whose rows come from all over the file
    (:func:`block_starts`): row *i* here is drawing *i* of the stroke files.
    """
    url, offset, available = bitmap_file(name)
    rows = min(rows, available)
    raw = fetch_range(url, offset, offset + rows * IMAGE_PIXELS - 1)
    return np.frombuffer(raw, dtype=np.uint8).reshape(rows, IMAGE_PIXELS)


def download_category(
    name: str,
    per_class: int,
    data_dir: Path = DATA_DIR,
    group: str = "bitmaps",
    blocks: int = 1,
    seed: int = 0,
) -> tuple[Path, int, int]:
    """Download ``per_class`` bitmaps of a category.

    Returns ``(path, rows_saved, rows_available)``. Skips the download when a
    local file with at least ``per_class`` rows, taken from the same places,
    already exists; a local file that cannot be read is fetched again.
    ``group`` is the sub-folder of ``data_dir``: "bitmaps" for the model's
    classes, "other" for the categories behind the "something else" output.
    ``blocks`` is how many separate runs of rows to take (:func:`block_starts`);
    1 takes the first rows of the file.
    """
    path = bitmap_path(name, data_dir, group)
    plan_path = path.with_suffix(".rows.json")
    wanted = {"blocks": blocks, "seed": seed}
    if path.exists():
        try:
            cached_rows = np.load(path, mmap_mode="r").shape[0]
            cached_plan = json.loads(plan_path.read_text(encoding="utf-8")) if plan_path.exists() else {"blocks": 1}
        except (ValueError, OSError, EOFError):  # cut short, for instance by a full disk
            cached_rows, cached_plan = 0, {}
        same_places = cached_plan.get("blocks") == blocks and (blocks == 1 or cached_plan.get("seed") == seed)
        # Blocks of a different size start elsewhere, so only the first rows can be reused for a smaller request.
        if same_places and (cached_rows == per_class or (blocks == 1 and cached_rows >= per_class)):
            return path, cached_rows, -1

    url, offset, available = bitmap_file(name)
    plan = block_starts(name, per_class, available, blocks, seed)
    raw = b"".join(
        fetch_range(url, offset + first * IMAGE_PIXELS, offset + (first + count) * IMAGE_PIXELS - 1)
        for first, count in plan
        if count
    )
    rows = sum(count for _, count in plan)
    array = np.frombuffer(raw, dtype=np.uint8).reshape(rows, IMAGE_PIXELS)

    # Write next to the target and rename, so an interrupted run never leaves a
    # half-written file under the final name.
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    with open(partial, "wb") as handle:
        np.save(handle, array)
    os.replace(partial, path)
    if blocks == 1:
        plan_path.unlink(missing_ok=True)
    else:
        plan_path.write_text(json.dumps({**wanted, "available": available, "rows": plan}) + "\n", encoding="utf-8")
    return path, rows, available


def file_size(url: str) -> int:
    with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as response:
        return int(response.headers["Content-Length"])


def fetch_records(url: str, count: int, start_fraction: float = 0.0, chunk_bytes: int = 1 << 20) -> list[dict]:
    """``count`` records of an ``.ndjson`` file, starting ``start_fraction`` of the way into it (in bytes)."""
    start = int(file_size(url) * start_fraction) if start_fraction > 0 else 0
    records: list[dict] = []
    buffer = b""
    first_chunk = start > 0
    while len(records) < count:
        buffer += fetch_range(url, start, start + chunk_bytes - 1)
        start += chunk_bytes
        *lines, buffer = buffer.split(b"\n")
        if first_chunk:
            lines = lines[1:]  # the range almost certainly began mid-record
            first_chunk = False
        for line in lines:
            if line.strip():
                records.append(json.loads(line))
    return records[:count]


def fetch_simplified_head(name: str, max_records: int, chunk_bytes: int = 1 << 20) -> list[dict]:
    """First ``max_records`` records of a category's simplified stroke file (.ndjson)."""
    return fetch_records(category_url(SIMPLIFIED_URL, name, ".ndjson"), max_records, chunk_bytes=chunk_bytes)


def load_split(
    per_class: int,
    seed: int = 0,
    data_dir: Path = DATA_DIR,
    categories: list[str] | None = None,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Seeded 80/10/10 train/val/test split, stratified by class.

    Returns ``{"train" | "val" | "test": (images uint8 [n, 784], labels int64 [n])}``.
    The split for a class depends only on ``(seed, class index, per_class)``, so
    every script that calls this with the same arguments sees the same test set.
    """
    categories = categories or load_categories()
    n_holdout = per_class // 10
    parts: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {"train": [], "val": [], "test": []}

    for label, name in enumerate(categories):
        path = bitmap_path(name, data_dir)
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing; run `python -m doodle.download` first")
        images = np.load(path)
        if images.shape[0] < per_class:
            raise ValueError(f"{name}: have {images.shape[0]} rows, need {per_class}; re-run the download")
        order = np.random.default_rng([seed, label]).permutation(per_class)
        bounds = {
            "test": order[:n_holdout],
            "val": order[n_holdout : 2 * n_holdout],
            "train": order[2 * n_holdout :],
        }
        for split, index in bounds.items():
            parts[split].append((images[index], np.full(len(index), label, dtype=np.int64)))

    return {
        split: (np.concatenate([x for x, _ in chunks]), np.concatenate([y for _, y in chunks]))
        for split, chunks in parts.items()
    }


def load_other(
    per_category: int,
    seed: int = 0,
    data_dir: Path = DATA_DIR,
    categories: list[str] | None = None,
) -> dict:
    """Drawings of things the model has no class for, split like the main data.

    Returns ``{"train" | "val" | "test": uint8 [n, 784], "novel": {name: uint8 [per_category, 784]}}``.
    The first three mix every category from :func:`other_categories` (80/10/10
    per category); "novel" holds the categories that are never trained on
    (:func:`novel_categories`).
    """
    everything = load_categories(ALL_CATEGORIES_FILE)
    n_holdout = per_category // 10
    parts: dict[str, list[np.ndarray]] = {"train": [], "val": [], "test": []}

    def rows(name: str) -> np.ndarray:
        path = bitmap_path(name, data_dir, "other")
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing; run `python -m doodle.download` first")
        images = np.load(path)
        if images.shape[0] < per_category:
            raise ValueError(f"{name}: have {images.shape[0]} rows, need {per_category}; re-run the download")
        return images[:per_category]

    for name in other_categories(categories):
        images = rows(name)
        order = np.random.default_rng([seed, 1000 + everything.index(name)]).permutation(per_category)
        parts["test"].append(images[order[:n_holdout]])
        parts["val"].append(images[order[n_holdout : 2 * n_holdout]])
        parts["train"].append(images[order[2 * n_holdout :]])

    result: dict = {split: np.concatenate(chunks) for split, chunks in parts.items()}
    result["novel"] = {name: rows(name) for name in novel_categories(categories)}
    return result


def partial_path(name: str, data_dir: Path = DATA_DIR) -> Path:
    return data_dir / "partial" / f"{name}.npy"


def load_partials(
    data_dir: Path = DATA_DIR, categories: list[str] | None = None
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Unfinished drawings of the model's classes, rendered by ``python -m doodle.partials``.

    Returns ``{"train" | "val": (images uint8 [n, 784], labels int64 [n])}``.
    Each file holds several stages of every drawing; the last tenth of the
    drawings (all of their stages) is the validation part.
    """
    categories = categories or load_categories()
    parts: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {"train": [], "val": []}
    for label, name in enumerate(categories):
        path = partial_path(name, data_dir)
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing; run `python -m doodle.partials` first")
        stages = np.load(path)  # [drawings, stages per drawing, 784]
        if stages.ndim != 3 or stages.shape[2] != IMAGE_PIXELS or stages.dtype != np.uint8:
            raise ValueError(f"unexpected array layout in {path}: {stages.shape} {stages.dtype}")
        n_val = stages.shape[0] // 10
        for split, chunk in (("train", stages[: stages.shape[0] - n_val]), ("val", stages[stages.shape[0] - n_val :])):
            images = chunk.reshape(-1, IMAGE_PIXELS)
            parts[split].append((images, np.full(len(images), label, dtype=np.int64)))
    return {
        split: (np.concatenate([x for x, _ in chunks]), np.concatenate([y for _, y in chunks]))
        for split, chunks in parts.items()
    }
