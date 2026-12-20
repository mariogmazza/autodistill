from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, List, Sequence, Tuple

import numpy as np
import supervision as sv

from autodistill.detection import CaptionOntology, DetectionBaseModel
from autodistill.helpers import load_image

from ._deps import pick_device, require

INSTALL_HINT = '"transformers>=4.57" torch accelerate'

DEFAULT_PROMPT = (
    "Locate every instance of these objects in the image: {objects}. "
    'Output a JSON list. Each item must have "bbox_2d": [x1, y1, x2, y2] and '
    '"label" set to exactly one of: {objects}. Output [] if none are visible.'
)

_ITEM_PATTERN = re.compile(
    r'"bbox(?:_2d)?"\s*:\s*\[\s*([-\d.]+)\s*,\s*([-\d.]+)\s*,\s*([-\d.]+)\s*,'
    r'\s*([-\d.]+)\s*\](?:[^{}]*?"label"\s*:\s*"([^"]*)")?'
)


def _normalize(text: str) -> str:
    return " ".join(str(text).lower().replace("_", " ").split())


def match_label(label: str | None, prompts: Sequence[str]) -> int | None:
    """
    Map a label the model wrote back to the index of a prompt.

    Exact matches win, then the longest prompt contained in the label (or the
    label contained in a prompt). With one prompt, an unlabeled box is that prompt.
    """
    normalized_prompts = [_normalize(p) for p in prompts]

    if label is None or _normalize(label) == "":
        return 0 if len(prompts) == 1 else None

    wanted = _normalize(label)
    if wanted in normalized_prompts:
        return normalized_prompts.index(wanted)

    best, best_length = None, 0
    for index, prompt in enumerate(normalized_prompts):
        if prompt in wanted or wanted in prompt:
            if len(prompt) > best_length:
                best, best_length = index, len(prompt)
    return best


def _load_items(text: str) -> List[dict]:
    cleaned = re.sub(r"```(?:json)?", "", text).strip()

    start, end = cleaned.find("["), cleaned.rfind("]")
    candidates = [cleaned]
    if start != -1 and end > start:
        candidates.insert(0, cleaned[start : end + 1])

    for candidate in candidates:
        try:
            data = json.loads(candidate)
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(data, dict):
            data = [data]
        if isinstance(data, list) and all(isinstance(i, dict) for i in data):
            return data

    # the model wrote something close to JSON: pull out each box by pattern
    items = []
    for match in _ITEM_PATTERN.finditer(cleaned):
        items.append(
            {
                "bbox_2d": [float(v) for v in match.groups()[:4]],
                "label": match.group(5),
            }
        )
    return items


def parse_grounding_output(
    text: str,
    prompts: Sequence[str],
    width: int,
    height: int,
    coordinate_scale: float | None = 1000,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Turn a vision-language model's grounding answer into pixel boxes and class ids.

    Args:
        text: The model's answer, for example ``[{"bbox_2d": [10, 20, 300, 400],
            "label": "house"}]``, with or without a ```json fence.
        prompts: The ontology prompts, in class-id order.
        width: Image width in pixels.
        height: Image height in pixels.
        coordinate_scale: 1000 for Qwen3-VL, which writes coordinates relative to
            a 0-1000 grid. Use None for models that write absolute pixels
            (Qwen2.5-VL).

    Returns:
        A ``(xyxy, class_id)`` pair of numpy arrays.
    """
    boxes, class_ids = [], []

    for item in _load_items(text):
        box = item.get("bbox_2d", item.get("bbox"))
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            continue
        try:
            x1, y1, x2, y2 = (float(v) for v in box)
        except (TypeError, ValueError):
            continue

        class_id = match_label(item.get("label"), prompts)
        if class_id is None:
            continue

        if coordinate_scale:
            x1, x2 = x1 * width / coordinate_scale, x2 * width / coordinate_scale
            y1, y2 = y1 * height / coordinate_scale, y2 * height / coordinate_scale

        x1, x2 = sorted((min(max(x1, 0), width), min(max(x2, 0), width)))
        y1, y2 = sorted((min(max(y1, 0), height), min(max(y2, 0), height)))
        if x2 - x1 < 1 or y2 - y1 < 1:
            continue

        boxes.append([x1, y1, x2, y2])
        class_ids.append(class_id)

    if not boxes:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=int)

    return np.array(boxes, dtype=np.float32), np.array(class_ids, dtype=int)


@dataclass
class Qwen3VL(DetectionBaseModel):
    """
    Qwen3-VL (Alibaba, Apache-2.0) as a box labeler. The model is asked to
    point at every object in the ontology and answers with JSON boxes on a
    0-1000 grid, which are turned into pixel boxes.

    The 4B and 8B Instruct models run on one 12 GB GPU. Vision-language models
    give no score per box, so every box gets confidence 1.0; check a sample of
    labels by eye before training on them.

    Example:
        >>> from autodistill.models.qwen3_vl import Qwen3VL
        >>> base = Qwen3VL(CaptionOntology({"handwritten number": "number"}))
    """

    ontology: CaptionOntology

    def __init__(
        self,
        ontology: CaptionOntology,
        model_id: str = "Qwen/Qwen3-VL-4B-Instruct",
        prompt_template: str = DEFAULT_PROMPT,
        coordinate_scale: float | None = 1000,
        max_new_tokens: int = 1024,
        device: str | None = None,
    ):
        self.ontology = ontology
        self.model_id = model_id
        self.prompt_template = prompt_template
        self.coordinate_scale = coordinate_scale
        self.max_new_tokens = max_new_tokens
        self.device = pick_device(device)

        self._torch = require("torch", INSTALL_HINT)
        transformers = require("transformers", INSTALL_HINT)

        model_class = getattr(transformers, "Qwen3VLForConditionalGeneration", None)
        if model_class is None:
            model_class = transformers.AutoModelForImageTextToText

        self.processor = transformers.AutoProcessor.from_pretrained(model_id)
        self.model = model_class.from_pretrained(model_id, dtype="auto").to(self.device)
        self.model.eval()

    def build_prompt(self) -> str:
        objects = ", ".join(f'"{p}"' for p in self.ontology.prompts())
        return self.prompt_template.format(objects=objects)

    def generate(self, image: Any) -> str:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": self.build_prompt()},
                ],
            }
        ]
        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.device)

        with self._torch.no_grad():
            generated = self.model.generate(
                **inputs, max_new_tokens=self.max_new_tokens, do_sample=False
            )

        trimmed = [out[len(inp) :] for inp, out in zip(inputs.input_ids, generated)]
        return self.processor.batch_decode(
            trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]

    def predict(self, input: Any) -> sv.Detections:
        image = load_image(input, return_format="PIL").convert("RGB")
        answer = self.generate(image)

        xyxy, class_id = parse_grounding_output(
            answer,
            self.ontology.prompts(),
            width=image.width,
            height=image.height,
            coordinate_scale=self.coordinate_scale,
        )
        if len(xyxy) == 0:
            return sv.Detections.empty()

        return sv.Detections(
            xyxy=xyxy,
            confidence=np.ones(len(xyxy), dtype=np.float32),
            class_id=class_id,
        )
