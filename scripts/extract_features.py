"""Extract ResNet-50 features from a configured Volleyball dataset.

Use the same command with a local-sample or Grex-full configuration. Only path,
device, and workload arguments differ between environments.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Keep executable scripts usable without installing this repository as a package.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from volleyball_gar.backbones import ResNet50Backbone
from volleyball_gar.data import discover_clips, load_dataset_config, select_clips
from volleyball_gar.data.feature_extraction import (
    default_feature_output_root,
    extract_clip_features,
    feature_cache_matches_window,
)


def parse_args() -> argparse.Namespace:
    """Parse feature-extraction command-line arguments."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--video-id")
    parser.add_argument("--clip-id")
    parser.add_argument("--max-clips", type=int)
    parser.add_argument("--image-level", action="store_true")
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--random-weights",
        action="store_true",
        help="Use an untrained backbone for pipeline smoke tests only.",
    )
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    """Extract features for selected clips and write structured NPZ caches."""

    args = parse_args()
    if args.max_clips is not None and args.max_clips <= 0:
        raise ValueError("--max-clips must be a positive integer.")

    config = load_dataset_config(args.config)
    clips = discover_clips(config)

    if args.video_id is not None or args.clip_id is not None:
        clips = select_clips(
            clips,
            video_id=args.video_id,
            clip_id=args.clip_id,
        )
    if args.max_clips is not None:
        clips = clips[: args.max_clips]

    print(
        f"Selected {len(clips)} clip(s)"
        f" for video_id={args.video_id!r}, clip_id={args.clip_id!r}."
    )

    output_root = args.output_root or default_feature_output_root(
        config,
        image_level=args.image_level,
        pretrained=not args.random_weights,
    )
    pending_clips = []
    for clip in clips:
        output_file = output_root / clip.video_id / f"{clip.clip_id}.npz"
        if output_file.exists() and not args.overwrite:
            if feature_cache_matches_window(output_file, config):
                print(f"Skipping existing feature cache: {output_file}")
                continue
            print(f"Rebuilding feature cache with an outdated frame window: {output_file}")
        pending_clips.append((clip, output_file))

    if not pending_clips:
        print("No feature caches need to be generated.")
        return

    backbone = ResNet50Backbone(
        device=args.device,
        pretrained=not args.random_weights,
    )
    for index, (clip, output_file) in enumerate(pending_clips, start=1):
        feature_count = extract_clip_features(
            clip=clip,
            config=config,
            backbone=backbone,
            output_file=output_file,
            image_level=args.image_level,
        )
        print(
            f"[{index}/{len(pending_clips)}] video={clip.video_id} "
            f"clip={clip.clip_id} features={feature_count} output={output_file}"
        )


if __name__ == "__main__":
    main()
