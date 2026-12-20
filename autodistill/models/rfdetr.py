from __future__ import annotations

from typing import Any

import supervision as sv

from autodistill.detection import DetectionTargetModel
from autodistill.helpers import load_image

from ._datasets import yolo_dataset_to_coco
from ._deps import require

INSTALL_HINT = '"rfdetr[train]>=1.13"'
PLUS_INSTALL_HINT = '"rfdetr[plus]>=1.13"'

# Sizes whose weights are Apache-2.0.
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

# The Dec 2026 edge sizes (Roboflow, 10 Dec 2026): 7.4-8.4M parameters on a
# PE-Core-T backbone, 1.0-1.7 ms on a T4, built for multi-camera and CPU edge
# deployment — Atto runs about 2.5x Nano's total throughput across 12 streams
# on a Jetson Orin Nano Super. They ship in the rfdetr_plus package under
# Roboflow's Platform Model License (PML 1.0), not Apache-2.0: commercial
# use is included when you deploy on Roboflow, and commercial self-hosting
# needs the Enterprise add-on. They are therefore opt-in only — creating
# one requires accept_pml_license=True, which passes
# accept_platform_model_license=True to the constructor.
# Caution (Roboflow's own warning): Atto loses about 12 mAP50 points on
# small, look-alike objects; for small objects start with Femto or Pico.
PLUS_MODEL_CLASSES = {
    "atto": "RFDETRAtto",
    "femto": "RFDETRFemto",
    "pico": "RFDETRPico",
}


class RFDETR(DetectionTargetModel):
    """
    Roboflow RF-DETR: a real-time detection and segmentation transformer on a
    DINOv2 backbone (rfdetr 1.13, Dec 2026). Roboflow reports higher COCO
    accuracy than YOLO models of similar speed. Code and the sizes listed in
    ``MODEL_CLASSES`` are Apache-2.0.

    Pick a size with ``model_size``: ``"nano"``, ``"small"``, ``"medium"``,
    ``"large"`` for boxes, or ``"seg-nano"`` ... ``"seg-2xlarge"`` for masks.
    The Dec 2026 edge sizes ``"atto"``, ``"femto"`` and ``"pico"`` are also
    available for detection, but they are PML 1.0 licensed (see
    ``PLUS_MODEL_CLASSES``) and need ``accept_pml_license=True``.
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
        accept_pml_license: bool = False,
        **model_kwargs,
    ):
        all_sizes = list(MODEL_CLASSES) + list(PLUS_MODEL_CLASSES)
        if model_size not in all_sizes:
            raise ValueError(
                f"Unknown RF-DETR size '{model_size}'. "
                f"Choose one of: {', '.join(all_sizes)}"
            )

        self.model_size = model_size
        self.is_segmentation = model_size.startswith("seg-")

        if weights:
            model_kwargs["pretrain_weights"] = weights

        if model_size in PLUS_MODEL_CLASSES:
            if not accept_pml_license:
                raise ValueError(
                    f"RF-DETR '{model_size}' is licensed under Roboflow's "
                    "Platform Model License (PML 1.0), not Apache-2.0: "
                    "commercial use is included on Roboflow, commercial "
                    "self-hosting needs the Enterprise add-on. Read the "
                    "license, then pass accept_pml_license=True to use it."
                )
            rfdetr_plus = require("rfdetr_plus", PLUS_INSTALL_HINT)
            model_kwargs.setdefault("accept_platform_model_license", True)
            self.model = getattr(rfdetr_plus, PLUS_MODEL_CLASSES[model_size])(
                **model_kwargs
            )
            return

        rfdetr = require("rfdetr", INSTALL_HINT)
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
