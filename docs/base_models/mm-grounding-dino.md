<span class="od-button">Object Detection</span>
<span class="bm-button">Base Model</span>

# What is MM Grounding DINO?

[MM Grounding DINO](https://huggingface.co/docs/transformers/model_doc/mm-grounding-dino) is OpenMMLab's open re-implementation and re-training of Grounding DINO, available in Hugging Face Transformers. This base model uses Transformers' zero-shot object detection API, so it also works with other compatible checkpoints such as `IDEA-Research/grounding-dino-base` or LLMDet.

Unlike the older `autodistill-grounding-dino` plugin, it needs no compiled CUDA extension, so it installs with pip alone, including on Windows.

- **License:** the code is Apache-2.0; check the model card of the checkpoint you use.

## Installation

```bash
pip install "autodistill[mm-grounding-dino] @ git+https://github.com/mariogmazza/autodistill"
```

## Quickstart

```python
from autodistill.detection import CaptionOntology
from autodistill.models.mm_grounding_dino import MMGroundingDINO

base_model = MMGroundingDINO(
    ontology=CaptionOntology({"a house": "house"}),
    box_threshold=0.35,
    text_threshold=0.25,
)
base_model.label("./context_images", extension=".jpg")
```

Each prompt runs on its own, so every box belongs to exactly one class.
