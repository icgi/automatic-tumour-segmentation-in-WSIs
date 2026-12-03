from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1].joinpath("postprocess")))

import prepare_mask


class PruningTests(unittest.TestCase):
    def setUp(self):
        self.raw_probability = np.zeros((7, 9), dtype=np.uint8)
        self.raw_probability[1, 1:4] = [100, 110, 120]
        self.raw_probability[5, 5:8] = [170, 100, 100]
        self.smoothed_probability = np.zeros_like(self.raw_probability)
        self.smoothed_probability[1, 1:4] = [140, 100, 127]
        self.smoothed_probability[5, 5:8] = [100, 150, 100]

    def segment(self, prune):
        with patch.object(
            prepare_mask, "prepare_probability_map", return_value=self.smoothed_probability
        ):
            mask, _ = prepare_mask.prepare_mask(
                self.raw_probability, None, True, "hysteresis-85-127", prune, None
            )
        return mask

    def test_conditional_pruning_keeps_only_seeds_in_weak_regions(self):
        expected = np.zeros_like(self.raw_probability, dtype=bool)
        expected[1, 1] = True
        expected[5, 5:8] = True

        np.testing.assert_array_equal(self.segment("condpercentile-95-127"), expected)

    def test_plain_percentile_pruning_removes_weak_regions(self):
        expected = np.zeros_like(self.raw_probability, dtype=bool)
        expected[5, 5:8] = True

        np.testing.assert_array_equal(self.segment("percentile-95-127"), expected)

    def test_conditional_pruning_requires_hysteresis_seeds(self):
        with self.assertRaisesRegex(ValueError, "requires a hysteresis seed mask"):
            prepare_mask.prepare_mask(
                self.raw_probability, None, False, "argmax", "condpercentile-95-127", None
            )


if __name__ == "__main__":
    unittest.main()