from __future__ import annotations

from typing import Any

import supervision as sv

from autodistill.detection import DetectionTargetModel
from autodistill.helpers import load_image

from ._datasets import yolo_dataset_to_coco
from ._deps import require

INSTALL_HINT = '"rfdetr[train]>=1.13"'

# Sizes whose weights are Apache-2.0. The Atto, Femto, Pico, XL and 2XL detection
# sizes need the PML-licensed rfdetr[plus] package, so they are left out here.
MODEL_CLASSES = {
    "nano": "RFDETRNano",
    "small": "RFDETRSmall",
    "medium": "RFDETRMedium",
    "large": "RFDETRLarge",
    "seg-nano": "RFDETRSegNano",
    "seg-small": "RFDETRSegSmall",
    "seg-medium": "RFDETRSegMedium",
    "seg-large": "RFDETRSegLarge",
    "seg-xlarge": "RFDETRSegXLarge",
    "seg-2xlarge": "RFDETRSeg2XLarge",
}


class RFDETR(DetectionTargetModel):
    """
    Roboflow RF-DETR: a real-time detection and segmentation transformer on a
    DINOv2 backbone (rfdetr 1.13, Dec 2026). Roboflow reports higher COCO
    accuracy than YOLO models of similar speed. Code and the sizes listed in
    ``MODEL_CLASSES`` are Apache-2.0.

    Pick a size with ``model_size``: ``"nano"``, ``"small"``, ``"medium"``,
    ``"large"`` for boxes, or ``"seg-nano"`` ... ``"seg-2xlarge"`` for masks.
    A CUDA GPU with 8 GB or more is recommended for training.

    Example:
        >>> from autodistill.models.rfdetr import RFDETR
        >>> target = RFDETR("small")
        >>> target.train("./images_labeled/data.yaml", epochs=50, batch_size=4)
    """

    def __init__(
        self,
        model_size: str = "medium",
        weights: str | None = None,
        **model_kwargs,
    ):
        if model_size not in MODEL_CLASSES:
            raise ValueError(
                f"Unknown RF-DETR size '{model_size}'. "
                f"Choose one of: {', '.join(MODEL_CLASSES)}"
            )

        rfdetr = require("rfdetr", INSTALL_HINT)
        self.model_size = model_size
        self.is_segmentation = model_size.startswith("seg-")

        if weights:
            model_kwargs["pretrain_weights"] = weights
        self.model = getattr(rfdetr, MODEL_CLASSES[model_size])(**model_kwargs)

    def predict(self, input: Any, confidence: float = 0.5) -> sv.Detections:
        image = load_image(input, return_format="PIL").convert("RGB")
        return self.model.predict(image, threshold=confidence)

    def train(
        self,
        dataset_yaml: str,
        epochs: int = 50,
        batch_size: int = 4,
        output_dir: str = "rfdetr_output",
        coco_dir: str | None = None,
        **kwargs,
    ):
        """
        Train on a dataset made by ``label()``. The YOLO-format labels are first
        converted to COCO (with masks for segmentation sizes), which RF-DETR reads.
        """
        dataset_dir = yolo_dataset_to_coco(
            dataset_yaml, output_dir=coco_dir, include_masks=self.is_segmentation
        )
        return self.model.train(
            dataset_dir=dataset_dir,
            epochs=epochs,
            batch_size=batch_size,
            output_dir=output_dir,
            **kwargs,
        )
