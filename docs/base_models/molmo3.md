<span class="od-button">Object Detection</span>
<span class="is-button">Instance Segmentation</span>
<span class="bm-button">Base Model</span>

# What is Molmo 3?

[Molmo 3](https://huggingface.co/allenai/Molmo3-8B) is Ai2's fully open vision-language model family (3 Dec 2026, Apache-2.0), focused on spatial understanding and grounding. Unlike VLMs that write coordinates as text, Molmo 3 has dedicated pointing and segmentation heads, and it follows free-form referring expressions — "the second house from the left" — that SAM 3's short noun phrases cannot express.

Ai2 reports Molmo 3 leading the open VLMs (including Qwen3-VL) on 2D pointing, and 68.7 mIoU segmentation on PixMoPoints-Eval2 against SAM 3's 53.5 — while SAM 3 refuses absent concepts better (92.2 vs 84.0 on SACo/Gold), so review a sample of its labels like any base model's.

Molmo 3 is built into this fork of autodistill (no plugin package). Each ontology prompt is asked as a segmentation request; the returned masks are the detections, with boxes derived from the mask bounds. The heads give no score per mask, so confidence is 1.0 — use the [label quality tools](../beyond-2026-refresh.md) to fuse or filter its output before training.

- **License:** Apache-2.0 (the model card notes some training data is research-only; the weights are Apache-2.0).
- **Hardware:** the 4B (default) and 8B run on one consumer/datacenter GPU; CPU works, slowly. Needs Transformers 5.26+.

## Installation

```bash
pip install "autodistill[molmo3] @ git+https://github.com/mariogmazza/autodistill"
```

## Quickstart

```python
from autodistill.detection import CaptionOntology
from autodistill.models.molmo3 import Molmo3

ontology = CaptionOntology({"house outline": "house"})
base_model = Molmo3(ontology)  # allenai/Molmo3-4B; pass model_id="allenai/Molmo3-8B" for the larger model

base_model.label("./images", extension=".jpg")
```
