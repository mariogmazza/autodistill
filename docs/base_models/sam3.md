<span class="od-button">Object Detection</span>
<span class="is-button">Instance Segmentation</span>
<span class="bm-button">Base Model</span>

# What is SAM 3?

[SAM 3](https://github.com/facebookresearch/sam3) (Segment Anything Model 3) is Meta's model for finding and segmenting every instance of a short text concept, such as "house" or "survey pin", in an image. It came out in November 2025, and SAM 3.1 followed in March 2026. Each prompt in your ontology gives boxes **and** masks, so SAM 3 replaces the older two-step Grounding DINO + SAM pipeline with one model.

SAM 3 is built into this fork of autodistill (no plugin package). It runs through Hugging Face Transformers.

- **License:** SAM License (custom, royalty-free; read it before commercial use).
- **Weights:** gated. Accept the license on the [facebook/sam3](https://huggingface.co/facebook/sam3) model page, then run `hf auth login` once on the machine.
- **Hardware:** a CUDA GPU is strongly recommended (about 848M parameters).

## Installation

```bash
pip install "autodistill[sam3] @ git+https://github.com/mariogmazza/autodistill"
# or, inside a clone: pip install -e ".[sam3]"
```

## Quickstart

```python
from autodistill.detection import CaptionOntology
from autodistill.models.sam3 import SAM3

base_model = SAM3(
    ontology=CaptionOntology({"house outline": "house", "tree": "tree"}),
    box_threshold=0.5,   # raise to keep only confident instances
    mask_threshold=0.5,
)

detections = base_model.predict("assets/test.jpg")
base_model.label("./context_images", extension=".jpg")
```

Each prompt runs as its own pass, so labeling time grows with the number of classes. Pass `model_id` to use another checkpoint, such as a SAM 3.1 release on the Hub.
