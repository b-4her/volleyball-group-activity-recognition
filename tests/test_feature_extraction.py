"""Tests for dependency-free feature-extraction geometry helpers."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from volleyball_gar.data.config import DatasetConfig
from volleyball_gar.data.dataset import VolleyballClip
from volleyball_gar.data.feature_extraction import (
    clip_box_to_image,
    default_feature_output_root,
    extract_clip_features,
    feature_cache_matches_window,
)


class FakeCv2:
    """Minimal OpenCV replacement that returns a deterministic source image."""

    @staticmethod
    def imread(_path: str) -> np.ndarray:
        """Return a valid 80x100 BGR image for feature-pipeline testing."""

        return np.zeros((80, 100, 3), dtype=np.uint8)


class FakeBackbone:
    """Feature extractor that records one four-value row per input image."""

    def extract(self, images_bgr, image_level: bool = False) -> np.ndarray:
        """Return deterministic features without requiring PyTorch."""

        fill_value = 1.0 if image_level else 2.0
        return np.full((len(images_bgr), 4), fill_value, dtype=np.float32)


class FeatureGeometryTests(unittest.TestCase):
    """Verify bounding boxes are safely restricted to source images."""

    def test_box_is_clamped_to_image(self) -> None:
        self.assertEqual(
            clip_box_to_image((-5, 10, 120, 110), image_width=100, image_height=80),
            (0, 10, 100, 80),
        )

    def test_zero_area_box_is_rejected(self) -> None:
        self.assertIsNone(
            clip_box_to_image((100, 10, 120, 20), image_width=100, image_height=80)
        )

    def test_random_weight_outputs_are_isolated(self) -> None:
        config = DatasetConfig(
            frames_root=Path("videos"),
            tracking_root=Path("tracking"),
            labels_root=Path("videos"),
            processed_root=Path("processed"),
        )

        pretrained_root = default_feature_output_root(
            config,
            image_level=False,
            pretrained=True,
        )
        random_root = default_feature_output_root(
            config,
            image_level=False,
            pretrained=False,
        )

        self.assertEqual(pretrained_root, Path("processed/features/resnet50_player"))
        self.assertEqual(random_root, Path("processed/features/resnet50_random_player"))

    def test_player_feature_cache_preserves_metadata_alignment(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            frame_dir = root / "videos" / "7" / "38025"
            frame_dir.mkdir(parents=True)

            tracking_file = root / "tracking" / "7" / "38025" / "38025.txt"
            tracking_file.parent.mkdir(parents=True)
            tracking_file.write_text(
                "\n".join(
                    [
                        "0 10 20 30 40 38024 0 1 0 standing",
                        "1 40 20 70 50 38024 0 0 1 moving",
                        "0 11 20 31 40 38025 0 1 1 standing",
                        "1 41 20 71 50 38025 0 0 1 moving",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            config = DatasetConfig(
                frames_root=root / "videos",
                tracking_root=root / "tracking",
                labels_root=root / "videos",
                processed_root=root / "processed",
                frames_before=1,
                frames_after=0,
            )
            clip = VolleyballClip(
                video_id="7",
                clip_id="38025",
                frame_dir=frame_dir,
                tracking_file=tracking_file,
                group_label="r_set",
            )
            output_file = root / "features" / "7" / "38025.npz"

            with patch(
                "volleyball_gar.data.feature_extraction.import_cv2",
                return_value=FakeCv2(),
            ):
                feature_count = extract_clip_features(
                    clip=clip,
                    config=config,
                    backbone=FakeBackbone(),
                    output_file=output_file,
                )

            with np.load(output_file) as cache:
                self.assertEqual(feature_count, 4)
                self.assertEqual(cache["features"].shape, (4, 4))
                self.assertEqual(cache["frame_ids"].tolist(), [38024, 38024, 38025, 38025])
                self.assertEqual(cache["player_ids"].tolist(), [0, 1, 0, 1])
                self.assertEqual(cache["group_label"].item(), "r_set")
                self.assertEqual(cache["extraction_level"].item(), "player")
                self.assertEqual(cache["frames_before"].item(), 1)
                self.assertEqual(cache["frames_after"].item(), 0)

            self.assertTrue(feature_cache_matches_window(output_file, config))

            different_window = DatasetConfig(
                frames_root=root / "videos",
                tracking_root=root / "tracking",
                labels_root=root / "videos",
                processed_root=root / "processed",
                frames_before=0,
                frames_after=0,
            )
            self.assertFalse(feature_cache_matches_window(output_file, different_window))


if __name__ == "__main__":
    unittest.main()
