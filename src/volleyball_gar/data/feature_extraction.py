"""Generate structured ResNet feature caches for Volleyball clips.

Each output is one compressed NumPy archive containing feature rows and the
metadata needed to reconstruct their frame and player correspondence. The same
function handles local sample clips and full Grex clips.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from zipfile import BadZipFile

import numpy as np

from volleyball_gar.data.annotations import load_tracking_annotations
from volleyball_gar.data.config import DatasetConfig
from volleyball_gar.data.dataset import VolleyballClip
from volleyball_gar.data.visualization import import_cv2


def clip_box_to_image(
    box: tuple[int, int, int, int],
    image_width: int,
    image_height: int,
) -> tuple[int, int, int, int] | None:
    """Clamp a bounding box to valid image coordinates.

    Args:
        box: Source box as ``(xmin, ymin, xmax, ymax)``.
        image_width: Source image width.
        image_height: Source image height.

    Returns:
        A valid clamped box or ``None`` when no positive area remains.
    """

    if image_width <= 0 or image_height <= 0:
        raise ValueError("Image dimensions must be positive.")

    xmin, ymin, xmax, ymax = box
    if xmax <= 0 or ymax <= 0 or xmin >= image_width or ymin >= image_height:
        return None

    xmin = max(0, min(xmin, image_width - 1))
    ymin = max(0, min(ymin, image_height - 1))
    xmax = max(0, min(xmax, image_width))
    ymax = max(0, min(ymax, image_height))

    if xmax <= xmin or ymax <= ymin:
        return None
    return xmin, ymin, xmax, ymax


def default_feature_output_root(
    config: DatasetConfig,
    image_level: bool,
    pretrained: bool = True,
) -> Path:
    """Return the standard cache directory for an extraction level and weights."""

    level_name = "frame" if image_level else "player"
    weights_name = "" if pretrained else "_random"
    return config.processed_root / "features" / f"resnet50{weights_name}_{level_name}"


def feature_cache_matches_window(output_file: Path, config: DatasetConfig) -> bool:
    """Check whether an existing feature cache uses the configured frame window.

    Args:
        output_file: Existing NumPy feature archive to inspect.
        config: Dataset configuration defining the desired temporal window.

    Returns:
        ``True`` when the cache uses the current schema and frame window.
        Missing, older, or unreadable caches return ``False``.
    """

    if not output_file.is_file():
        return False

    try:
        with np.load(output_file, allow_pickle=False) as cache:
            return (
                int(cache["schema_version"]) == 2
                and int(cache["frames_before"]) == config.frames_before
                and int(cache["frames_after"]) == config.frames_after
            )
    except (BadZipFile, EOFError, KeyError, OSError, ValueError):
        return False


def extract_clip_features(
    clip: VolleyballClip,
    config: DatasetConfig,
    backbone: Any,
    output_file: Path,
    image_level: bool = False,
) -> int:
    """Extract and save frame-level or player-level features for one clip.

    Args:
        clip: Source clip paths and optional group label.
        config: Temporal trimming settings.
        backbone: Object exposing ``extract(images_bgr, image_level=...)``.
        output_file: Destination ``.npz`` path.
        image_level: Extract one full-frame row per timestep when true, or one
            row per retained player annotation otherwise.

    Returns:
        Number of feature rows written.

    Raises:
        RuntimeError: If no valid source images/crops are available or backbone
            output does not match the supplied images.
    """

    cv2 = import_cv2()
    frame_annotations = load_tracking_annotations(
        clip.tracking_file,
        target_frame_id=int(clip.clip_id),
        frames_before=config.frames_before,
        frames_after=config.frames_after,
    )

    feature_batches: list[np.ndarray] = []
    frame_ids: list[int] = []
    player_ids: list[int] = []
    boxes: list[tuple[int, int, int, int]] = []
    action_labels: list[str] = []
    lost_values: list[int] = []
    grouping_values: list[int] = []
    generated_values: list[int] = []

    for frame_id, annotations in frame_annotations.items():
        image_path = clip.frame_dir / f"{frame_id}.jpg"
        image = cv2.imread(str(image_path))
        if image is None:
            print(f"Skipping missing or unreadable frame: {image_path}")
            continue

        image_height, image_width = image.shape[:2]
        if image_level:
            features = backbone.extract([image], image_level=True)
            if features.shape[0] != 1:
                raise RuntimeError(
                    f"Backbone returned {features.shape[0]} rows for one frame."
                )

            feature_batches.append(features)
            frame_ids.append(frame_id)
            player_ids.append(-1)
            boxes.append((0, 0, image_width, image_height))
            action_labels.append("frame")
            lost_values.append(0)
            grouping_values.append(0)
            generated_values.append(0)
            continue

        crops: list[Any] = []
        retained_metadata = []
        for annotation in annotations:
            clipped_box = clip_box_to_image(
                annotation.box,
                image_width=image_width,
                image_height=image_height,
            )
            if clipped_box is None:
                print(f"Skipping invalid crop in frame {frame_id}: {annotation.box}")
                continue

            xmin, ymin, xmax, ymax = clipped_box
            crops.append(image[ymin:ymax, xmin:xmax])
            retained_metadata.append((annotation, clipped_box))

        if not crops:
            continue

        features = backbone.extract(crops, image_level=False)
        if features.shape[0] != len(retained_metadata):
            raise RuntimeError(
                f"Backbone returned {features.shape[0]} rows for "
                f"{len(retained_metadata)} player crops."
            )
        feature_batches.append(features)

        for annotation, clipped_box in retained_metadata:
            frame_ids.append(frame_id)
            player_ids.append(annotation.player_id)
            boxes.append(clipped_box)
            action_labels.append(annotation.action_label)
            lost_values.append(annotation.lost)
            grouping_values.append(annotation.grouping)
            generated_values.append(annotation.generated)

    if not feature_batches:
        raise RuntimeError(
            f"No features were extracted for video={clip.video_id}, clip={clip.clip_id}."
        )

    feature_array = np.concatenate(feature_batches, axis=0)
    if feature_array.shape[0] != len(frame_ids):
        raise RuntimeError(
            f"Feature/metadata row mismatch: {feature_array.shape[0]} features and "
            f"{len(frame_ids)} metadata rows."
        )

    output_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_file,
        schema_version=np.int16(2),
        features=feature_array.astype(np.float32, copy=False),
        frame_ids=np.asarray(frame_ids, dtype=np.int32),
        player_ids=np.asarray(player_ids, dtype=np.int32),
        boxes=np.asarray(boxes, dtype=np.int32),
        action_labels=np.asarray(action_labels),
        lost=np.asarray(lost_values, dtype=np.int8),
        grouping=np.asarray(grouping_values, dtype=np.int8),
        generated=np.asarray(generated_values, dtype=np.int8),
        video_id=clip.video_id,
        clip_id=clip.clip_id,
        group_label=clip.group_label or "",
        extraction_level="frame" if image_level else "player",
        backbone=getattr(backbone, "name", backbone.__class__.__name__),
        backbone_weights=getattr(backbone, "weights_name", "unknown"),
        source_frame_dir=str(clip.frame_dir),
        source_tracking_file=str(clip.tracking_file),
        frames_before=np.int16(config.frames_before),
        frames_after=np.int16(config.frames_after),
    )

    return int(feature_array.shape[0])
