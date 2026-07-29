"""Pretrained ResNet-50 feature extraction for frames and player crops.

The vision stack is loaded lazily so dataset inspection can run without a
PyTorch installation. ``ResNet50Backbone`` removes the classification head and
returns one 2,048-dimensional representation per input image.
"""

from __future__ import annotations

from typing import Any


class ResNet50Backbone:
    """ResNet-50 feature extractor with ImageNet preprocessing.

    Args:
        device: ``"auto"``, ``"cpu"``, or a valid PyTorch device string.
        pretrained: Whether to load torchvision's default ImageNet weights.

    Attributes:
        device: Resolved PyTorch device used for inference.
        feature_size: Output feature width, which is 2,048 for ResNet-50.

    Side effects:
        Default weights may be downloaded into the PyTorch cache the first time
        a pretrained model is constructed.
    """

    name = "resnet50"
    feature_size = 2048

    def __init__(self, device: str = "auto", pretrained: bool = True) -> None:
        try:
            import cv2
            import torch
            import torch.nn as nn
            import torchvision.models as models
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "ResNet feature extraction requires NumPy, OpenCV, PyTorch, and "
                "torchvision. Install them with: "
                "python -m pip install -r requirements.txt"
            ) from exc

        self._cv2 = cv2
        self._torch = torch
        self.weights_name = "imagenet_default" if pretrained else "random"

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(f"CUDA device requested but CUDA is unavailable: {device}")
        self.device = torch.device(device)

        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        model = models.resnet50(weights=weights)
        self.model = nn.Sequential(*list(model.children())[:-1])
        self.model.to(self.device)
        self.model.eval()

        self._mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        self._std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    def _preprocess_image(self, image_bgr: Any, image_level: bool) -> Any:
        """Convert one BGR image into a normalized ResNet input tensor."""

        if image_bgr is None or image_bgr.size == 0:
            raise ValueError("Cannot preprocess an empty image.")

        image_rgb = self._cv2.cvtColor(image_bgr, self._cv2.COLOR_BGR2RGB)
        if image_level:
            resized = self._cv2.resize(
                image_rgb,
                (256, 256),
                interpolation=self._cv2.INTER_AREA,
            )
            offset = (256 - 224) // 2
            resized = resized[offset : offset + 224, offset : offset + 224]
        else:
            resized = self._cv2.resize(
                image_rgb,
                (224, 224),
                interpolation=self._cv2.INTER_AREA,
            )

        tensor = self._torch.from_numpy(resized.copy()).permute(2, 0, 1).float() / 255.0
        return (tensor - self._mean) / self._std

    def extract(self, images_bgr: list[Any], image_level: bool = False) -> Any:
        """Extract feature rows for a non-empty image batch.

        Args:
            images_bgr: OpenCV BGR image arrays.
            image_level: Apply whole-frame resize and center cropping when true;
                otherwise resize player crops directly.

        Returns:
            NumPy array shaped ``[len(images_bgr), 2048]``.

        Raises:
            ValueError: If no images are supplied.
        """

        if not images_bgr:
            raise ValueError("At least one image is required for feature extraction.")

        tensors = [
            self._preprocess_image(image, image_level=image_level)
            for image in images_bgr
        ]
        batch = self._torch.stack(tensors).to(self.device)

        with self._torch.no_grad():
            features = self.model(batch).flatten(start_dim=1)

        return features.cpu().numpy()
