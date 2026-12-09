"""Checks on the repository's own files.

    python -m unittest discover -s tests/py -v
"""

from __future__ import annotations

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent


class TorchVersionTest(unittest.TestCase):
    """The CPU-only install takes torch from another index, so its version is needed twice.

    It must be read from requirements.txt both times. A second written copy
    would be missed when requirements.txt is updated (by Dependabot, for one),
    and the install would then quietly fetch the far larger default build.
    """

    def test_requirements_pins_one_exact_torch_version(self):
        lines = (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
        pins = [line for line in lines if line.startswith("torch==")]
        self.assertEqual(len(pins), 1, pins)
        self.assertRegex(pins[0], r"^torch==\d+\.\d+\.\d+$")  # nothing after it: the install greps this line

    def test_no_other_file_writes_the_torch_version(self):
        for path in (ROOT / "README.md", ROOT / ".github" / "workflows" / "smoke.yml"):
            with self.subTest(file=path.name):
                text = path.read_text(encoding="utf-8")
                self.assertNotRegex(text, r"torch==\d")
                self.assertIn("grep -m 1 '^torch==' requirements.txt", text)


if __name__ == "__main__":
    unittest.main()
