from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import supervision as sv

from autodistill.detection import CaptionOntology, DetectionBaseModel
from autodistill.helpers import load_image

from ._deps import pick_device, require, to_numpy

INSTALL_HINT = '"transformers>=5.0" torch'


@dataclass
class SAM3(DetectionBaseModel):
    """
    Meta's Segment Anything Model 3 (SAM 3, Nov 2025; SAM 3.1, Mar 2026).

    SAM 3 finds and segments every instance of a short text concept such as
    "house" or "survey pin", so each prompt in the ontology gives boxes and masks.
    Runs through Hugging Face Transformers. The weights are gated: accept the
    SAM License on the model page and sign in with ``hf auth login`` once.

    Example:
        >>> from autodistill.detection import CaptionOntology
        >>> from autodistill.models.sam3 import SAM3
        >>> base = SAM3(CaptionOntology({"house outline": "house"}))
        >>> base.label("./images", extension=".jpg")
    """

    ontology: CaptionOntology

    def __init__(
        self,
        ontology: CaptionOntology,
        model_id: str = "facebook/sam3",
        box_threshold: float = 0.5,
        mask_threshold: float = 0.5,
        device: str | None = None,
    ):
        self.ontology = ontology
        self.model_id = model_id
        self.box_threshold = box_threshold
        self.mask_threshold = mask_threshold
        self.device = pick_device(device)

        self._torch = require("torch", INSTALL_HINT)
        transformers = require("transformers", INSTALL_HINT)

        if not hasattr(transformers, "Sam3Model"):
            raise ImportError(
                "Your transformers version has no SAM 3 support. "
                f"Upgrade with: pip install -U {INSTALL_HINT}"
            )

        self.processor = transformers.Sam3Processor.from_pretrained(model_id)
        self.model = transformers.Sam3Model.from_pretrained(model_id).to(self.device)
        self.model.eval()

    def _predict_prompt(self, image: Any, prompt: str) -> dict:
        inputs = self.processor(images=image, text=prompt, return_tensors="pt").to(
            self.device
        )

        with self._torch.no_grad():
            outputs = self.model(**inputs)

        return self.processor.post_process_instance_segmentation(
            outputs,
            threshold=self.box_threshold,
            mask_threshold=self.mask_threshold,
            target_sizes=inputs.get("original_sizes").tolist(),
        )[0]

    def predict(self, input: Any) -> sv.Detections:
        image = load_image(input, return_format="PIL").convert("RGB")

        boxes, masks, scores, class_ids = [], [], [], []

        for class_id, prompt in enumerate(self.ontology.prompts()):
            result = self._predict_prompt(image, prompt)

            result_boxes = to_numpy(result["boxes"]).reshape(-1, 4)
            if len(result_boxes) == 0:
                continue

            boxes.append(result_boxes.astype(np.float32))
            masks.append(to_numpy(result["masks"]).astype(bool))
            scores.append(to_numpy(result["scores"]).reshape(-1).astype(np.float32))
            class_ids.append(np.full(len(result_boxes), class_id, dtype=int))

        if not boxes:
            return sv.Detections.empty()

        return sv.Detections(
            xyxy=np.concatenate(boxes),
            mask=np.concatenate(masks),
            confidence=np.concatenate(scores),
            class_id=np.concatenate(class_ids),
        )
