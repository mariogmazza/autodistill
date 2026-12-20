from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Sequence, Tuple

import numpy as np
import supervision as sv

from autodistill.detection import CaptionOntology, DetectionBaseModel
from autodistill.helpers import load_image

from ._deps import pick_device, require, to_numpy

INSTALL_HINT = '"transformers>=5.26" torch'


def masks_to_boxes(masks: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Turn a stack of boolean masks ``(num_masks, height, width)`` into boxes.

    Returns ``(boxes, kept)``: the ``(num_kept, 4)`` xyxy boxes in pixels and
    the indices of the masks that produced them, so callers can keep masks and
    boxes aligned. Empty masks are dropped.
    """
    masks = np.asarray(masks, dtype=bool)
    if masks.ndim != 3 or len(masks) == 0:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=int)

    boxes, kept = [], []
    for index, mask in enumerate(masks):
        rows = np.where(mask.any(axis=1))[0]
        cols = np.where(mask.any(axis=0))[0]
        if len(rows) == 0 or len(cols) == 0:
            continue
        boxes.append(
            [float(cols[0]), float(rows[0]), float(cols[-1] + 1), float(rows[-1] + 1)]
        )
        kept.append(index)

    if not boxes:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=int)

    return np.array(boxes, dtype=np.float32), np.array(kept, dtype=int)


@dataclass
class Molmo3(DetectionBaseModel):
    """
    Molmo 3 (Ai2, Dec 2026, Apache-2.0) as a segmentation labeler.

    Molmo 3 grounds with dedicated pointing and segmentation heads instead of
    writing coordinates as text, and it follows free-form referring
    expressions that SAM 3's short noun phrases cannot express (\"the second
    house from the left\", \"the pin next to the tree\"). Ai2 reports stronger
    pointing than the open VLMs, including Qwen3-VL, and stronger segmentation
    on PixMoPoints-Eval2 than SAM 3 (68.7 vs 53.5 mIoU), while SAM 3 refuses
    absent concepts better — so check a sample of labels by eye, as with any
    base model.

    Each ontology prompt is asked as \"Segment the {prompt}.\", and the
    returned masks become the detections (boxes are the mask bounds). The
    grounding heads give no score per mask, so every mask gets confidence
    1.0; use :mod:`autodistill.label_quality` to filter or fuse its output
    with another teacher before training on it.

    The 4B model is the default; pass ``model_id="allenai/Molmo3-8B"`` for
    the larger one. Needs Transformers 5.26 or newer and a GPU with room for
    the model (the 4B also runs on CPU, slowly).

    Example:
        >>> from autodistill.detection import CaptionOntology
        >>> from autodistill.models.molmo3 import Molmo3
        >>> base = Molmo3(CaptionOntology({"house outline": "house"}))
        >>> base.label("./images", extension=".jpg")
    """

    ontology: CaptionOntology

    def __init__(
        self,
        ontology: CaptionOntology,
        model_id: str = "allenai/Molmo3-4B",
        max_new_tokens: int = 512,
        device: str | None = None,
    ):
        self.ontology = ontology
        self.model_id = model_id
        self.max_new_tokens = max_new_tokens
        self.device = pick_device(device)

        self._torch = require("torch", INSTALL_HINT)
        transformers = require("transformers", INSTALL_HINT)

        if not hasattr(transformers, "AutoModelForImageTextToText"):
            raise ImportError(
                "Your transformers version has no Molmo 3 support. "
                f"Upgrade with: pip install -U {INSTALL_HINT}"
            )

        self.processor = transformers.AutoProcessor.from_pretrained(model_id)
        dtype = (
            self._torch.bfloat16 if self.device != "cpu" else self._torch.float32
        )
        self.model = transformers.AutoModelForImageTextToText.from_pretrained(
            model_id, dtype=dtype
        ).to(self.device)
        self.model.eval()

    def _generate_elements(self, image: Any, text: str) -> List[dict]:
        """
        Run one chat turn and return its grounding elements (points, masks),
        following the model card's ``generate`` recipe.
        """
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": text},
                ],
            }
        ]

        inputs = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            processor_kwargs={"return_metadata": True},
        )
        video_metadata = inputs.pop("video_metadata", None)
        inputs = inputs.to(self.model.device)

        with self._torch.no_grad():
            out = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                return_dict_in_generate=True,
            )

        ids = out.sequences[:, inputs["input_ids"].shape[1] :]
        sizes = [(image.height, image.width)]

        return self.processor.post_process_grounding(
            ids,
            out.grounding,
            inputs,
            target_sizes=[sizes],
            video_metadata=video_metadata,
        )[0]

    def predict(self, input: Any) -> sv.Detections:
        image = load_image(input, return_format="PIL").convert("RGB")

        boxes, masks, class_ids = [], [], []

        for class_id, prompt in enumerate(self.ontology.prompts()):
            elements = self._generate_elements(image, f"Segment the {prompt}.")

            for element in elements:
                if element.get("type") != "segmentation":
                    continue
                element_masks = to_numpy(element["masks"]).astype(bool)
                element_boxes, kept = masks_to_boxes(element_masks)
                if len(element_boxes) == 0:
                    continue
                boxes.append(element_boxes)
                masks.append(element_masks[kept])
                class_ids.append(np.full(len(element_boxes), class_id, dtype=int))

        if not boxes:
            return sv.Detections.empty()

        all_boxes = np.concatenate(boxes)
        return sv.Detections(
            xyxy=all_boxes,
            mask=np.concatenate(masks),
            confidence=np.ones(len(all_boxes), dtype=np.float32),
            class_id=np.concatenate(class_ids),
        )
