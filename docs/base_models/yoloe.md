<span class="od-button">Object Detection</span>
<span class="is-button">Instance Segmentation</span>
<span class="bm-button">Base Model</span>

# What is YOLOE-26?

[YOLOE](https://docs.ultralytics.com/models/yoloe/) is a real-time, open-vocabulary detector and segmenter. You give it class names as text and it finds them. YOLOE-26 (built on YOLO26, January 2026) is the newest version. It is far faster than SAM 3 or Grounding DINO, so it suits labeling big folders on a single consumer GPU, at some cost in accuracy on unusual objects.

YOLOE is built into this fork of autodistill (no plugin package).

- **License:** AGPL-3.0, or an Ultralytics Enterprise License.
- **Weights:** `yoloe-26{n,s,m,l,x}-seg.pt`, downloaded automatically. The first run also downloads a text encoder (about 254 MB) and installs Ultralytics' CLIP package.

## Installation

```bash
pip install "autodistill[yoloe] @ git+https://github.com/mariogmazza/autodistill"
```

## Quickstart

```python
from autodistill.detection import CaptionOntology
from autodistill.models.yoloe import YOLOE

base_model = YOLOE(
    ontology=CaptionOntology({"person": "person", "bus": "bus"}),
    model="yoloe-26s-seg.pt",
    confidence=0.25,
)
base_model.label("./context_images", extension=".jpg")
```
