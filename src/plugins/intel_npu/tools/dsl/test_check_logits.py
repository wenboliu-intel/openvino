"""Positive and negative controls for full-vector DSL numerical comparisons."""

from pathlib import Path
import tempfile
import unittest

import numpy as np

from check_logits import compare


class LogitsTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.reference = Path(temporary.name) / "reference"
        self.actual = Path(temporary.name) / "actual"
        self.reference.mkdir()
        self.actual.mkdir()
        self.expected = np.array([1, 2, 3, 3.001], dtype=np.float32)
        for name in ("reference_first", "reference_second", "reference_continuation"):
            np.save(self.reference / f"{name}.npy", self.expected.reshape(1, 1, -1))
            self.expected.astype("<f4").tofile(self.actual / f"{name}.f32")

    def replace(self, values):
        np.asarray(values, dtype="<f4").tofile(self.actual / "reference_first.f32")

    def test_identical(self):
        self.assertTrue(all(result["passed"] for result in compare(self.reference, self.actual).values()))

    def test_zeroed(self):
        self.replace(np.zeros_like(self.expected))
        with self.assertRaisesRegex(ValueError, "zero-norm"):
            compare(self.reference, self.actual)

    def test_nonfinite(self):
        for value in (np.nan, np.inf):
            with self.subTest(value=value):
                self.replace([1, value, 3, 4])
                with self.assertRaisesRegex(ValueError, "nonfinite"):
                    compare(self.reference, self.actual)

    def test_truncated(self):
        self.replace([1, 2])
        with self.assertRaisesRegex(ValueError, "shape mismatch"):
            compare(self.reference, self.actual)

    def test_rescaled(self):
        self.replace(self.expected * 2)
        result = compare(self.reference, self.actual)["reference_first"]
        self.assertGreater(result["cosine"], 0.999)
        self.assertTrue(result["top1_equal"])
        self.assertFalse(result["passed"])

    def test_wrong_top1(self):
        self.replace([1, 2, 3.001, 3])
        result = compare(self.reference, self.actual)["reference_first"]
        self.assertGreater(result["cosine"], 0.99)
        self.assertLess(result["relative_l2"], 0.1)
        self.assertFalse(result["passed"])


if __name__ == "__main__":
    unittest.main()