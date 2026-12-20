from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import supervision as sv

from autodistill.detection import CaptionOntology, DetectionBaseModel
from autodistill.helpers import load_image

from ._deps import pick_device, require, to_numpy

INSTALL_HINT = '"transformers>=4.55" torch'


@dataclass
class MMGroundingDINO(DetectionBaseModel):
    """
    Open-vocabulary box labeling through Hugging Face Transformers'
    zero-shot object detection API. The default is OpenMMLab's MM Grounding
    DINO, an open re-implementation and re-training of Grounding DINO. Any compatible checkpoint works through ``model_id``, for example
    ``"IDEA-Research/grounding-dino-base"`` or an LLMDet checkpoint.

    Unlike the older autodistill-grounding-dino plugin, this needs no compiled
    CUDA extension, so it installs on Windows with pip alone.

    Each prompt is run on its own, so every box maps to exactly one class.
    """

    ontology: CaptionOntology

    def __init__(
        self,
        ontology: CaptionOntology,
        model_id: str = "openmmlab-community/mm_grounding_dino_tiny_o365v1_goldg_v3det",
        box_threshold: float = 0.35,
        text_threshold: float = 0.25,
        device: str | None = None,
    ):
        self.ontology = ontology
        self.model_id = model_id
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold
        self.device = pick_device(device)

        self._torch = require("torch", INSTALL_HINT)
        transformers = require("transformers", INSTALL_HINT)

        self.processor = transformers.AutoProcessor.from_pretrained(model_id)
        self.model = transformers.AutoModelForZeroShotObjectDetection.from_pretrained(
            model_id
        ).to(self.device)
        self.model.eval()

    def predict(self, input: Any) -> sv.Detections:
        image = load_image(input, return_format="PIL").convert("RGB")

        boxes, scores, class_ids = [], [], []

        for class_id, prompt in enumerate(self.ontology.prompts()):
            inputs = self.processor(
                images=image, text=[[prompt]], return_tensors="pt"
            ).to(self.device)

            with self._torch.no_grad():
                outputs = self.model(**inputs)

            result = self.processor.post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                threshold=self.box_threshold,
                text_threshold=self.text_threshold,
                target_sizes=[(image.height, image.width)],
            )[0]

            result_boxes = to_numpy(result["boxes"]).reshape(-1, 4)
            if len(result_boxes) == 0:
                continue

            boxes.append(result_boxes.astype(np.float32))
            scores.append(to_numpy(result["scores"]).reshape(-1).astype(np.float32))
            class_ids.append(np.full(len(result_boxes), class_id, dtype=int))

        if not boxes:
            return sv.Detections.empty()

        return sv.Detections(
            xyxy=np.concatenate(boxes),
            confidence=np.concatenate(scores),
            class_id=np.concatenate(class_ids),
        )
