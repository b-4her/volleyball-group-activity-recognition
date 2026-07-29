"""Render tracking annotations over Volleyball frames for data verification.

OpenCV is imported only when visualization is requested so annotation parsing
and dataset discovery remain usable in lightweight environments.
"""

from __future__ import annotations

from pathlib import Path
from types import ModuleType
from typing import Any

from volleyball_gar.data.annotations import PlayerAnnotation, load_tracking_annotations
from volleyball_gar.data.config import DatasetConfig
from volleyball_gar.data.dataset import VolleyballClip


def import_cv2() -> ModuleType:
    """Import OpenCV and provide an actionable error when it is unavailable."""

    try:
        import cv2
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "OpenCV is required for image visualization and feature extraction. "
            "Install the vision dependencies with: "
            "python -m pip install -r requirements.txt"
        ) from exc
    return cv2


def draw_player_annotations(
    image: Any,
    annotations: list[PlayerAnnotation],
) -> Any:
    """Draw player boxes, IDs, and action labels on an OpenCV image.

    Args:
        image: OpenCV BGR image array modified in place.
        annotations: Player annotations for this frame.

    Returns:
        The annotated image.
    """

    cv2 = import_cv2()
    font = cv2.FONT_HERSHEY_SIMPLEX

    for annotation in annotations:
        xmin, ymin, xmax, ymax = annotation.box
        color = (0, 200, 0) if annotation.grouping else (255, 170, 0)
        label = f"{annotation.player_id}: {annotation.action_label}"

        cv2.rectangle(image, (xmin, ymin), (xmax, ymax), color, 2)
        cv2.putText(
            image,
            label,
            (xmin, max(ymin - 8, 15)),
            font,
            0.45,
            color,
            2,
            cv2.LINE_AA,
        )

    return image


def visualize_clip(
    clip: VolleyballClip,
    config: DatasetConfig,
    output_dir: Path,
    show: bool = False,
    wait_ms: int = 180,
) -> int:
    """Write annotated preview frames for one clip.

    Args:
        clip: Clip whose frames and tracking annotations will be rendered.
        config: Data configuration providing the target-centered frame window.
        output_dir: Destination for annotated JPEG files.
        show: Whether to also display frames interactively.
        wait_ms: Display duration per frame when ``show`` is enabled.

    Returns:
        Number of frames written.

    Raises:
        RuntimeError: If no retained frame can be decoded or written.
    """

    cv2 = import_cv2()
    frame_annotations = load_tracking_annotations(
        clip.tracking_file,
        target_frame_id=int(clip.clip_id),
        frames_before=config.frames_before,
        frames_after=config.frames_after,
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    written_frames = 0
    for frame_id, annotations in frame_annotations.items():
        image_path = clip.frame_dir / f"{frame_id}.jpg"
        image = cv2.imread(str(image_path))
        if image is None:
            print(f"Skipping missing or unreadable frame: {image_path}")
            continue

        annotated_image = draw_player_annotations(image, annotations)
        output_path = output_dir / f"{frame_id}.jpg"
        if not cv2.imwrite(str(output_path), annotated_image):
            raise RuntimeError(f"OpenCV could not write preview image: {output_path}")

        if show:
            cv2.imshow(
                f"video {clip.video_id}, clip {clip.clip_id}",
                annotated_image,
            )
            cv2.waitKey(wait_ms)

        written_frames += 1

    if show:
        cv2.destroyAllWindows()
    if written_frames == 0:
        raise RuntimeError(f"No preview frames were written for {clip.frame_dir}")

    return written_frames
