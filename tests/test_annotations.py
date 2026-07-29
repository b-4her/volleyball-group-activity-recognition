"""Tests for validated Volleyball tracking-annotation parsing."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from volleyball_gar.data.annotations import PlayerAnnotation, load_tracking_annotations


class PlayerAnnotationTests(unittest.TestCase):
    """Verify line validation and temporal regrouping behavior."""

    def test_player_id_twelve_is_preserved(self) -> None:
        annotation = PlayerAnnotation.from_line(
            "12 10 20 30 40 100 0 1 1 standing"
        )

        self.assertEqual(annotation.player_id, 12)
        self.assertEqual(annotation.box, (10, 20, 30, 40))

    def test_invalid_binary_flag_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "must be 0 or 1"):
            PlayerAnnotation.from_line("0 10 20 30 40 100 0 2 1 standing")

    def test_tracks_are_windowed_and_regrouped_by_frame(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            annotation_file = Path(temporary_directory) / "clip.txt"
            lines = []
            for player_id in (0, 12):
                for frame_id in range(100, 105):
                    lines.append(
                        f"{player_id} 10 20 30 40 {frame_id} 0 1 0 standing\n"
                    )
            annotation_file.write_text("".join(lines), encoding="utf-8")

            frame_annotations = load_tracking_annotations(
                annotation_file,
                target_frame_id=102,
                frames_before=1,
                frames_after=1,
            )

        self.assertEqual(list(frame_annotations), [101, 102, 103])
        self.assertEqual(
            [annotation.player_id for annotation in frame_annotations[102]],
            [0, 12],
        )

    def test_default_window_retains_five_before_target_and_four_after(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            annotation_file = Path(temporary_directory) / "clip.txt"
            annotation_file.write_text(
                "".join(
                    f"0 10 20 30 40 {frame_id} 0 1 0 standing\n"
                    for frame_id in range(90, 110)
                ),
                encoding="utf-8",
            )

            frame_annotations = load_tracking_annotations(
                annotation_file,
                target_frame_id=100,
            )

        self.assertEqual(list(frame_annotations), list(range(95, 105)))
        self.assertEqual(len(frame_annotations), 10)


if __name__ == "__main__":
    unittest.main()
