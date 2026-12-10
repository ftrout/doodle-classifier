"""Unit tests for doodle/data.py that need no network and no dataset.

    python -m unittest discover -s tests/py -v

The smoke workflow exercises the happy path against the real dataset. These
cover what it cannot: dropped connections, half-written files and unusual
category lists.
"""

from __future__ import annotations

import http.client
import io
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

import numpy as np

from doodle import data


class FakeResponse:
    """Stands in for the object ``urlopen`` returns: a status and a body read in chunks."""

    def __init__(self, body: bytes, status: int = 206, fail_after: Exception | None = None):
        self.status = status
        self._stream = io.BytesIO(body)
        self._fail_after = fail_after

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self, amount: int) -> bytes:
        chunk = self._stream.read(amount)
        if not chunk and self._fail_after is not None:
            failure, self._fail_after = self._fail_after, None
            raise failure
        return chunk


def http_error(code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("https://example.invalid/file", code, "error", {}, None)


class FetchRangeTest(unittest.TestCase):
    """``steps`` is what each successive request gets: a response, or an exception to raise."""

    def fetch(self, steps: list, start: int = 0, end: int = 9, retries: int = 6) -> tuple[bytes, list[str]]:
        requested: list[str] = []
        remaining = iter(steps)

        def urlopen(request, timeout):
            requested.append(request.get_header("Range"))
            step = next(remaining)
            if isinstance(step, Exception):
                raise step
            return step

        with mock.patch.object(data.urllib.request, "urlopen", urlopen), mock.patch.object(data.time, "sleep"):
            return data.fetch_range("https://example.invalid/file", start, end, retries=retries), requested

    def test_returns_the_requested_bytes(self):
        body, requested = self.fetch([FakeResponse(b"0123456789")], start=100, end=109)
        self.assertEqual(body, b"0123456789")
        self.assertEqual(requested, ["bytes=100-109"])

    def test_a_response_cut_short_is_resumed_from_the_last_byte(self):
        body, requested = self.fetch([FakeResponse(b"0123"), FakeResponse(b"456789")], start=100, end=109)
        self.assertEqual(body, b"0123456789")
        self.assertEqual(requested, ["bytes=100-109", "bytes=104-109"])

    def test_a_dropped_connection_keeps_the_bytes_already_read(self):
        dropped = FakeResponse(b"012", fail_after=http.client.IncompleteRead(b"34"))
        body, requested = self.fetch([dropped, FakeResponse(b"56789")])
        self.assertEqual(body, b"0123456789")
        self.assertEqual(requested, ["bytes=0-9", "bytes=5-9"])

    def test_a_refused_range_request_is_an_error(self):
        with self.assertRaisesRegex(RuntimeError, "expected HTTP 206"):
            self.fetch([FakeResponse(b"the whole file", status=200)])

    def test_missing_files_are_not_retried(self):
        with self.assertRaisesRegex(RuntimeError, "HTTP 404"):
            self.fetch([http_error(404), FakeResponse(b"0123456789")])

    def test_a_range_past_the_end_of_the_file_says_so(self):
        with self.assertRaisesRegex(RuntimeError, "byte 4 is past the end"):
            self.fetch([FakeResponse(b"0123"), http_error(416)])

    def test_rate_limits_and_server_errors_are_retried(self):
        for code in (429, 408, 503):
            with self.subTest(code=code):
                body, requested = self.fetch([http_error(code), FakeResponse(b"0123456789")])
                self.assertEqual(body, b"0123456789")
                self.assertEqual(len(requested), 2)

    def test_a_server_that_only_ever_hangs_up_does_not_loop_for_ever(self):
        empty = [FakeResponse(b"") for _ in range(10)]
        with self.assertRaisesRegex(RuntimeError, "failed after 3 retries"):
            self.fetch(empty, retries=3)

    def test_gives_up_after_the_allowed_number_of_failures(self):
        with self.assertRaisesRegex(RuntimeError, "failed after 2 retries"):
            self.fetch([TimeoutError("slow")] * 5, retries=2)


class DownloadCategoryTest(unittest.TestCase):
    ROWS = 7

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.data_dir = Path(directory.name)
        pixels = np.arange(self.ROWS * data.IMAGE_PIXELS, dtype=np.uint8).reshape(self.ROWS, data.IMAGE_PIXELS)
        buffer = io.BytesIO()
        np.save(buffer, pixels)
        self.remote = buffer.getvalue()
        self.pixels = pixels
        self.requests = 0

        def fetch_range(url, start, end, retries=6):
            self.requests += 1
            return self.remote[start : end + 1]

        patcher = mock.patch.object(data, "fetch_range", fetch_range)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_saves_the_first_rows_and_nothing_else(self):
        path, rows, available = data.download_category("cat", 3, self.data_dir)
        self.assertEqual((rows, available), (3, self.ROWS))
        np.testing.assert_array_equal(np.load(path), self.pixels[:3])
        self.assertEqual([p.name for p in path.parent.iterdir()], ["cat.npy"], "no temporary file is left behind")

    def test_a_complete_local_file_is_not_fetched_again(self):
        data.download_category("cat", 3, self.data_dir)
        self.requests = 0
        _, rows, available = data.download_category("cat", 3, self.data_dir)
        self.assertEqual((rows, available, self.requests), (3, -1, 0))

    def test_a_local_file_with_too_few_rows_is_fetched_again(self):
        data.download_category("cat", 3, self.data_dir)
        path, rows, _ = data.download_category("cat", 5, self.data_dir)
        self.assertEqual((rows, np.load(path).shape[0]), (5, 5))

    def test_a_half_written_local_file_is_fetched_again(self):
        path, _, _ = data.download_category("cat", 5, self.data_dir)
        whole = path.read_bytes()
        for damaged in (whole[: len(whole) // 2], b"", b"not an npy file"):
            with self.subTest(size=len(damaged)):
                path.write_bytes(damaged)
                _, rows, available = data.download_category("cat", 5, self.data_dir)
                self.assertEqual((rows, available), (5, self.ROWS))
                np.testing.assert_array_equal(np.load(path), self.pixels[:5])

    def test_an_unexpected_array_layout_is_refused(self):
        buffer = io.BytesIO()
        np.save(buffer, np.zeros((4, 10), dtype=np.uint8))
        self.remote = buffer.getvalue()
        with self.assertRaisesRegex(ValueError, "unexpected array layout"):
            data.download_category("cat", 3, self.data_dir)

    def test_the_head_of_the_dataset_is_its_first_rows_whatever_was_downloaded(self):
        # The local file holds rows from all over the dataset's; the fixture needs rows 0, 1, 2, ...
        data.download_category("cat", 4, self.data_dir, blocks=2, seed=1)
        np.testing.assert_array_equal(data.fetch_bitmap_head("cat", 3), self.pixels[:3])
        self.assertEqual(len(data.fetch_bitmap_head("cat", 100)), self.ROWS, "no more than there are")


class BlockStartsTest(unittest.TestCase):
    def test_one_block_is_the_first_rows(self):
        self.assertEqual(data.block_starts("cat", 300, 10_000, blocks=1), [(0, 300)])

    def test_blocks_are_spread_over_the_region_without_overlap(self):
        plan = data.block_starts("cat", 1000, 100_000, blocks=20)
        self.assertEqual(len(plan), 20)
        self.assertEqual(sum(count for _, count in plan), 1000)
        region = int(100_000 * data.BITMAP_REGION)
        previous_end = 0
        for index, (first, count) in enumerate(plan):
            self.assertGreaterEqual(first, previous_end, "blocks are in order and do not overlap")
            self.assertGreaterEqual(first, index * region // 20, "each block lies in its own stretch of the file")
            self.assertLessEqual(first + count, (index + 1) * region // 20 + 1)
            previous_end = first + count
        self.assertLessEqual(previous_end, region, "nothing is read beyond the region kept for bitmaps")
        self.assertGreater(plan[-1][0], region * 0.9, "and the last block is near its end")

    def test_the_places_depend_only_on_the_arguments(self):
        self.assertEqual(data.block_starts("cat", 1000, 100_000, 20), data.block_starts("cat", 1000, 100_000, 20))
        self.assertNotEqual(data.block_starts("cat", 1000, 100_000, 20), data.block_starts("dog", 1000, 100_000, 20))
        self.assertNotEqual(
            data.block_starts("cat", 1000, 100_000, 20, seed=0), data.block_starts("cat", 1000, 100_000, 20, seed=1)
        )

    def test_rows_that_do_not_divide_evenly_are_all_taken(self):
        plan = data.block_starts("cat", 1003, 100_000, blocks=20)
        self.assertEqual(sum(count for _, count in plan), 1003)

    def test_a_small_file_is_taken_from_the_start(self):
        self.assertEqual(data.block_starts("cat", 500, 600, blocks=20), [(0, 500)])
        self.assertEqual(data.block_starts("cat", 900, 600, blocks=20), [(0, 600)], "no more rows than there are")


class DownloadBlocksTest(unittest.TestCase):
    ROWS = 4000

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.data_dir = Path(directory.name)
        # Every pixel of a row holds (row number mod 251), so a saved row says where it came from.
        numbers = (np.arange(self.ROWS) % 251).astype(np.uint8)
        buffer = io.BytesIO()
        np.save(buffer, np.repeat(numbers, data.IMAGE_PIXELS).reshape(self.ROWS, data.IMAGE_PIXELS))
        self.remote = buffer.getvalue()
        self.requests = 0

        def fetch_range(url, start, end, retries=6):
            self.requests += 1
            return self.remote[start : end + 1]

        patcher = mock.patch.object(data, "fetch_range", fetch_range)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_saves_the_rows_of_the_plan_and_records_it(self):
        path, rows, available = data.download_category("cat", 200, self.data_dir, blocks=4)
        self.assertEqual((rows, available), (200, self.ROWS))
        plan = data.block_starts("cat", 200, self.ROWS, 4)
        expected = np.concatenate([np.arange(first, first + count) for first, count in plan]) % 251
        np.testing.assert_array_equal(np.load(path)[:, 0], expected)
        self.assertEqual(self.requests, 1 + 4, "the header, then one request per block")
        self.assertEqual(sorted(p.name for p in path.parent.iterdir()), ["cat.npy", "cat.rows.json"])

    def test_the_same_request_is_not_fetched_again(self):
        data.download_category("cat", 200, self.data_dir, blocks=4)
        self.requests = 0
        _, rows, available = data.download_category("cat", 200, self.data_dir, blocks=4)
        self.assertEqual((rows, available, self.requests), (200, -1, 0))

    def test_rows_taken_from_other_places_are_fetched_again(self):
        first_rows, _, _ = data.download_category("cat", 200, self.data_dir, blocks=1)
        head = np.load(first_rows)[:, 0].copy()
        for change in ({"blocks": 4}, {"blocks": 4, "seed": 1}, {"blocks": 4, "per_class": 100}):
            with self.subTest(change=change):
                self.requests = 0
                arguments = {"per_class": 200, **change}
                path, _, available = data.download_category("cat", data_dir=self.data_dir, **arguments)
                self.assertGreater(self.requests, 0)
                self.assertNotEqual(available, -1)
                self.assertFalse(np.array_equal(np.load(path)[: len(head), 0], head[: np.load(path).shape[0]]))


class FetchRecordsTest(unittest.TestCase):
    LINES = [b'{"n":%d,"pad":"%s"}' % (i, b"x" * (i % 7)) for i in range(200)]

    def fetch(self, count: int, start_fraction: float, chunk_bytes: int = 256) -> list[dict]:
        body = b"\n".join(self.LINES) + b"\n"

        def fetch_range(url, start, end, retries=6):
            if start >= len(body):
                raise RuntimeError(f"byte {start} is past the end of {url}")
            return body[start : end + 1]

        with (
            mock.patch.object(data, "fetch_range", fetch_range),
            mock.patch.object(data, "file_size", lambda url: len(body)),
        ):
            return data.fetch_records("https://example.invalid/file.ndjson", count, start_fraction, chunk_bytes)

    def test_reads_from_the_start_across_chunks(self):
        self.assertEqual([r["n"] for r in self.fetch(30, 0.0)], list(range(30)))

    def test_starting_inside_the_file_skips_the_record_it_landed_in(self):
        records = self.fetch(10, 0.5)
        numbers = [r["n"] for r in records]
        self.assertEqual(numbers, list(range(numbers[0], numbers[0] + 10)), "whole, consecutive records")
        self.assertTrue(90 < numbers[0] < 110, f"about half-way in, got record {numbers[0]}")

    def test_asking_for_more_than_the_file_holds_is_an_error(self):
        with self.assertRaisesRegex(RuntimeError, "past the end"):
            self.fetch(500, 0.0)


class NpyHeaderTest(unittest.TestCase):
    def test_reads_offset_shape_and_dtype(self):
        buffer = io.BytesIO()
        np.save(buffer, np.zeros((5, 784), dtype=np.uint8))
        raw = buffer.getvalue()
        offset, shape, descr = data.parse_npy_header(raw[:512])
        self.assertEqual((shape, descr), ((5, 784), "|u1"))
        self.assertEqual(len(raw) - offset, 5 * 784)

    def test_rejects_other_files(self):
        with self.assertRaisesRegex(ValueError, "not an .npy file"):
            data.parse_npy_header(b"<html>" + b" " * 506)

    def test_rejects_a_malformed_header(self):
        def npy(header: bytes) -> bytes:
            return b"\x93NUMPY\x01\x00" + len(header).to_bytes(2, "little") + header

        for header in (
            b"[1, 2, 3]",
            b"{'descr': '|u1', 'shape': 'big'}",
            b"{'descr': '|u1', 'shape': (-1, 784)}",
            b"{",
        ):
            with self.subTest(header=header), self.assertRaisesRegex(ValueError, "npy header"):
                data.parse_npy_header(npy(header))


class CategoryListTest(unittest.TestCase):
    def setUp(self):
        self.classes = data.load_categories()
        self.everything = data.load_categories(data.ALL_CATEGORIES_FILE)

    def test_the_shipped_lists_are_consistent(self):
        self.assertEqual(len(self.everything), 345)
        self.assertEqual(data.unknown_categories(self.classes), [])
        self.assertEqual(data.unknown_categories(list(data.NOVEL_CATEGORIES)), [])
        self.assertEqual(data.novel_categories(self.classes), list(data.NOVEL_CATEGORIES))

    def test_a_misspelt_or_miscapitalized_class_is_reported(self):
        self.assertEqual(data.unknown_categories(["cat", "catt", "the eiffel tower"]), ["catt", "the eiffel tower"])

    def test_classes_other_and_novel_split_the_dataset_exactly(self):
        other = data.other_categories(self.classes)
        novel = data.novel_categories(self.classes)
        self.assertEqual(sorted(self.classes + other + novel), sorted(self.everything))

    def test_a_held_out_category_that_becomes_a_class_is_no_longer_held_out(self):
        classes = self.classes[:-1] + ["dog"]
        other = data.other_categories(classes)
        novel = data.novel_categories(classes)
        self.assertNotIn("dog", novel)
        self.assertNotIn("dog", other)
        self.assertEqual(len(novel), len(data.NOVEL_CATEGORIES) - 1)
        self.assertEqual(sorted(classes + other + novel), sorted(self.everything))


if __name__ == "__main__":
    unittest.main()
