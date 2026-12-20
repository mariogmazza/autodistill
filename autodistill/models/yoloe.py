from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import supervision as sv

from autodistill.detection import CaptionOntology, DetectionBaseModel
from autodistill.helpers import load_image

from ._deps import require

INSTALL_HINT = '"ultralytics>=8.4.0"'


@dataclass
class YOLOE(DetectionBaseModel):
    """
    Ultralytics YOLOE-26 (Jan 2026): a real-time, open-vocabulary detector and
    segmenter. You give it class names as text and it finds them, much faster
    than SAM 3 or Grounding DINO, so it suits labeling large folders on one GPU.

    The first run downloads the weights and a text encoder (about 254 MB).
    License: AGPL-3.0 (or an Ultralytics Enterprise License).

    Example:
        >>> from autodistill.models.yoloe import YOLOE
        >>> base = YOLOE(CaptionOntology({"tree": "tree"}), model="yoloe-26s-seg.pt")
    """

    ontology: CaptionOntology

    def __init__(
        self,
        ontology: CaptionOntology,
        model: str = "yoloe-26s-seg.pt",
        confidence: float = 0.25,
        device: str | None = None,
    ):
        self.ontology = ontology
        self.confidence = confidence
        self.device = device

        ultralytics = require("ultralytics", INSTALL_HINT)
        self.model = ultralytics.YOLOE(model)
        # class ids follow the order of the prompt list, which is the ontology order
        self.model.set_classes(list(self.ontology.prompts()))

    def predict(self, input: Any, confidence: float | None = None) -> sv.Detections:
        image = load_image(input, return_format="cv2")
        kwargs = {"conf": self.confidence if confidence is None else confidence}
        if self.device:
            kwargs["device"] = self.device

        result = self.model.predict(image, verbose=False, **kwargs)[0]
        return sv.Detections.from_ultralytics(result)
