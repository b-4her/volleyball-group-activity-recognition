"""Discover Volleyball clips using the same layout locally and on Grex.

Frame directories, tracking annotations, and optional group labels are joined
into immutable ``VolleyballClip`` records. This module performs no image
decoding and has no computer-vision dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from volleyball_gar.data.config import DatasetConfig


@dataclass(frozen=True)
class VolleyballClip:
    """Paths and labels required to process one Volleyball clip.

    Attributes:
        video_id: Parent video identifier.
        clip_id: Target-frame/clip identifier.
        frame_dir: Directory containing numbered JPEG frames.
        tracking_file: Per-clip player tracking annotation file.
        group_label: Optional scene-level group activity label.
    """

    video_id: str
    clip_id: str
    frame_dir: Path
    tracking_file: Path
    group_label: str | None


def _path_name_sort_key(path: Path) -> tuple[int, int | str]:
    """Return a stable key that orders numeric names numerically."""

    if path.name.isdigit():
        return 0, int(path.name)
    return 1, path.name


def load_group_labels(annotations_file: Path) -> dict[str, str]:
    """Load clip-level group labels from a video's ``annotations.txt``.

    Args:
        annotations_file: Video-level annotation file. Missing files are
            accepted so unlabeled local samples can still support inspection
            and feature extraction.

    Returns:
        Mapping from clip ID to group activity label.

    Raises:
        ValueError: If a non-empty line has fewer than two fields or repeats a
            clip ID with a conflicting label.
    """

    if not annotations_file.is_file():
        return {}

    group_labels: dict[str, str] = {}
    with annotations_file.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            fields = line.strip().split()
            if not fields:
                continue
            if len(fields) < 2:
                raise ValueError(
                    f"Expected a frame name and group label in {annotations_file} "
                    f"on line {line_number}."
                )

            clip_id = fields[0].removesuffix(".jpg")
            group_label = fields[1]
            previous_label = group_labels.get(clip_id)
            if previous_label is not None and previous_label != group_label:
                raise ValueError(
                    f"Conflicting labels for clip {clip_id} in {annotations_file}: "
                    f"{previous_label!r} and {group_label!r}"
                )
            group_labels[clip_id] = group_label

    return group_labels


def discover_clips(config: DatasetConfig) -> list[VolleyballClip]:
    """Discover frame clips paired with tracking annotations and labels.

    Args:
        config: Dataset locations and preprocessing settings.

    Returns:
        Numerically sorted clip records. Group labels may be ``None`` when the
        local sample does not include ``annotations.txt``.

    Raises:
        FileNotFoundError: If the frame or tracking root is missing.
        RuntimeError: If a frame clip lacks its tracking file or no clips exist.
    """

    if not config.frames_root.is_dir():
        raise FileNotFoundError(f"Frames root does not exist: {config.frames_root}")
    if not config.tracking_root.is_dir():
        raise FileNotFoundError(f"Tracking root does not exist: {config.tracking_root}")

    clips: list[VolleyballClip] = []
    missing_tracking_files: list[Path] = []

    video_dirs = sorted(
        (path for path in config.frames_root.iterdir() if path.is_dir()),
        key=_path_name_sort_key,
    )

    for video_dir in video_dirs:
        video_id = video_dir.name
        labels_file = config.labels_root / video_id / "annotations.txt"
        group_labels = load_group_labels(labels_file)

        clip_dirs = sorted(
            (path for path in video_dir.iterdir() if path.is_dir()),
            key=_path_name_sort_key,
        )
        for clip_dir in clip_dirs:
            if not any(clip_dir.glob("*.jpg")):
                continue

            clip_id = clip_dir.name
            tracking_file = (
                config.tracking_root / video_id / clip_id / f"{clip_id}.txt"
            )
            if not tracking_file.is_file():
                missing_tracking_files.append(tracking_file)
                continue

            clips.append(
                VolleyballClip(
                    video_id=video_id,
                    clip_id=clip_id,
                    frame_dir=clip_dir,
                    tracking_file=tracking_file,
                    group_label=group_labels.get(clip_id),
                )
            )

    if missing_tracking_files:
        examples = ", ".join(str(path) for path in missing_tracking_files[:3])
        raise RuntimeError(
            f"{len(missing_tracking_files)} frame clips are missing tracking files. "
            f"Examples: {examples}"
        )
    if not clips:
        raise RuntimeError(f"No frame clips were discovered under {config.frames_root}")

    return clips


def find_clip(
    clips: list[VolleyballClip],
    video_id: str | None = None,
    clip_id: str | None = None,
) -> VolleyballClip:
    """Select one clip by video and/or clip ID.

    Args:
        clips: Candidate clip records.
        video_id: Optional video identifier.
        clip_id: Optional clip identifier.

    Returns:
        The first clip matching all supplied identifiers, or the first clip
        when neither identifier is supplied.

    Raises:
        ValueError: If ``clips`` is empty or no clip matches.
    """

    if not clips:
        raise ValueError("Cannot select a clip from an empty collection.")
    if video_id is None and clip_id is None:
        return clips[0]

    for clip in clips:
        video_matches = video_id is None or clip.video_id == video_id
        clip_matches = clip_id is None or clip.clip_id == clip_id
        if video_matches and clip_matches:
            return clip

    raise ValueError(f"No clip matched video_id={video_id!r}, clip_id={clip_id!r}.")


def select_clips(
    clips: list[VolleyballClip],
    video_id: str | None = None,
    clip_id: str | None = None,
) -> list[VolleyballClip]:
    """Return every clip matching optional video and clip identifiers.

    Args:
        clips: Candidate clip records.
        video_id: Optional video identifier. When supplied alone, every clip
            from that video is returned.
        clip_id: Optional target-frame/clip identifier.

    Returns:
        Clips matching all supplied identifiers, preserving their input order.

    Raises:
        ValueError: If no clip matches the requested identifiers.
    """

    selected_clips = [
        clip
        for clip in clips
        if (video_id is None or clip.video_id == video_id)
        and (clip_id is None or clip.clip_id == clip_id)
    ]

    if not selected_clips:
        raise ValueError(
            f"No clips matched video_id={video_id!r}, clip_id={clip_id!r}."
        )
    return selected_clips
