"""Tests for configuration loading and dataset clip discovery."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from volleyball_gar.data.config import load_dataset_config
from volleyball_gar.data.dataset import (
    VolleyballClip,
    discover_clips,
    find_clip,
    select_clips,
)


class DatasetDiscoveryTests(unittest.TestCase):
    """Verify environment expansion, label joins, and stable clip discovery."""

    def test_config_and_clip_discovery(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            frames_root = root / "videos"
            tracking_root = root / "tracking"
            processed_root = root / "processed"

            frame_dir = frames_root / "7" / "38025"
            frame_dir.mkdir(parents=True)
            (frame_dir / "38025.jpg").touch()
            (frames_root / "7" / "annotations.txt").write_text(
                "38025.jpg r_set\n",
                encoding="utf-8",
            )

            tracking_file = tracking_root / "7" / "38025" / "38025.txt"
            tracking_file.parent.mkdir(parents=True)
            tracking_file.write_text(
                "0 10 20 30 40 38025 0 1 0 standing\n",
                encoding="utf-8",
            )

            config_file = root / "dataset.yaml"
            config_file.write_text(
                "\n".join(
                    [
                        "data:",
                        "  frames_root: ${TEST_VOLLEYBALL_ROOT}/videos",
                        "  tracking_root: ${TEST_VOLLEYBALL_ROOT}/tracking",
                        "  labels_root: ${TEST_VOLLEYBALL_ROOT}/videos",
                        "  processed_root: ${TEST_VOLLEYBALL_ROOT}/processed",
                        "  frames_before: 0",
                        "  frames_after: 0",
                    ]
                ),
                encoding="utf-8",
            )

            with patch.dict(os.environ, {"TEST_VOLLEYBALL_ROOT": str(root)}):
                config = load_dataset_config(config_file)
                clips = discover_clips(config)

        self.assertEqual(len(clips), 1)
        self.assertEqual(clips[0].group_label, "r_set")
        self.assertEqual(find_clip(clips, video_id="7", clip_id="38025"), clips[0])
        self.assertEqual(config.processed_root, processed_root)
        self.assertEqual(config.frames_before, 0)
        self.assertEqual(config.frames_after, 0)

    def test_unset_environment_variable_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            config_file = Path(temporary_directory) / "dataset.yaml"
            config_file.write_text(
                "\n".join(
                    [
                        "data:",
                        "  frames_root: ${DEFINITELY_UNSET_TEST_ROOT}/videos",
                        "  tracking_root: tracking",
                        "  labels_root: videos",
                        "  processed_root: processed",
                    ]
                ),
                encoding="utf-8",
            )

            with patch.dict(os.environ, {}, clear=True):
                with self.assertRaisesRegex(ValueError, "unset environment variable"):
                    load_dataset_config(config_file)

    def test_selecting_video_returns_all_of_its_clips(self) -> None:
        clips = [
            VolleyballClip(
                video_id="7",
                clip_id="100",
                frame_dir=Path("videos/7/100"),
                tracking_file=Path("tracking/7/100/100.txt"),
                group_label="r_set",
            ),
            VolleyballClip(
                video_id="7",
                clip_id="200",
                frame_dir=Path("videos/7/200"),
                tracking_file=Path("tracking/7/200/200.txt"),
                group_label="l_pass",
            ),
            VolleyballClip(
                video_id="10",
                clip_id="300",
                frame_dir=Path("videos/10/300"),
                tracking_file=Path("tracking/10/300/300.txt"),
                group_label="r_spike",
            ),
        ]

        selected_clips = select_clips(clips, video_id="7")

        self.assertEqual(
            [clip.clip_id for clip in selected_clips],
            ["100", "200"],
        )


if __name__ == "__main__":
    unittest.main()
