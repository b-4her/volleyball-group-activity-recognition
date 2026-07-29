"""Validate the checked-in official Volleyball dataset split manifest.

The test protects the video-level train, validation, and test boundaries used
by future training and evaluation code. It ensures all 55 source videos appear
exactly once.
"""

from __future__ import annotations

import unittest
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SPLITS_FILE = PROJECT_ROOT / "configs" / "data" / "official_splits.yaml"


class OfficialSplitTests(unittest.TestCase):
    """Verify split sizes, coverage, and mutual exclusivity."""

    def test_official_video_splits_cover_each_video_once(self) -> None:
        with SPLITS_FILE.open("r", encoding="utf-8") as stream:
            document = yaml.safe_load(stream)

        splits = document["splits"]
        expected_sizes = {"train": 24, "val": 15, "test": 16}
        self.assertEqual(
            {split_name: len(video_ids) for split_name, video_ids in splits.items()},
            expected_sizes,
        )

        split_sets = {
            split_name: set(video_ids) for split_name, video_ids in splits.items()
        }
        self.assertTrue(split_sets["train"].isdisjoint(split_sets["val"]))
        self.assertTrue(split_sets["train"].isdisjoint(split_sets["test"]))
        self.assertTrue(split_sets["val"].isdisjoint(split_sets["test"]))

        all_video_ids = set().union(*split_sets.values())
        self.assertEqual(all_video_ids, {str(video_id) for video_id in range(55)})


if __name__ == "__main__":
    unittest.main()
