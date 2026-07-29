"""Inspect or visualize a configured Volleyball dataset.

This executable contains only command-line handling; reusable behavior lives in
``volleyball_gar.data``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Keep executable scripts usable without installing this repository as a package.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from volleyball_gar.data import discover_clips, find_clip, load_dataset_config
from volleyball_gar.data.annotations import load_tracking_annotations
from volleyball_gar.data.config import DatasetConfig
from volleyball_gar.data.dataset import VolleyballClip
from volleyball_gar.data.visualization import visualize_clip


def parse_args() -> argparse.Namespace:
    """Parse dataset-inspection command-line arguments."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Dataset YAML configuration.",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    list_parser = subparsers.add_parser("list", help="List discovered clips.")
    list_parser.add_argument("--limit", type=int, help="Maximum clips to print.")

    visualize_parser = subparsers.add_parser(
        "visualize",
        help="Write annotated frames for one clip.",
    )
    visualize_parser.add_argument("--video-id")
    visualize_parser.add_argument("--clip-id")
    visualize_parser.add_argument("--output-dir", type=Path)
    visualize_parser.add_argument("--show", action="store_true")
    visualize_parser.add_argument("--wait-ms", type=int, default=180)

    return parser.parse_args()


def list_clips(
    config: DatasetConfig,
    clips: list[VolleyballClip],
    limit: int | None,
) -> None:
    """Print clip paths, label coverage, and retained temporal sizes."""

    printed_clips = clips if limit is None else clips[:limit]
    for clip in printed_clips:
        frame_annotations = load_tracking_annotations(
            clip.tracking_file,
            target_frame_id=int(clip.clip_id),
            frames_before=config.frames_before,
            frames_after=config.frames_after,
        )
        group_label = clip.group_label or "unknown"
        print(
            f"video={clip.video_id} clip={clip.clip_id} "
            f"group={group_label} retained_frames={len(frame_annotations)} "
            f"frames={clip.frame_dir}"
        )

    labeled_count = sum(clip.group_label is not None for clip in clips)
    print(
        f"Discovered {len(clips)} clips across "
        f"{len({clip.video_id for clip in clips})} videos; "
        f"group labels available for {labeled_count}/{len(clips)} clips."
    )


def main() -> None:
    """Run dataset listing or visualization."""

    args = parse_args()
    config = load_dataset_config(args.config)
    clips = discover_clips(config)

    if args.command == "list":
        list_clips(config, clips, args.limit)
        return

    clip = find_clip(clips, video_id=args.video_id, clip_id=args.clip_id)
    output_dir = args.output_dir
    if output_dir is None:
        output_dir = (
            config.processed_root
            / "visualizations"
            / clip.video_id
            / clip.clip_id
        )

    written_frames = visualize_clip(
        clip,
        config=config,
        output_dir=output_dir,
        show=args.show,
        wait_ms=args.wait_ms,
    )
    print(f"Wrote {written_frames} annotated frames to {output_dir}")


if __name__ == "__main__":
    main()
