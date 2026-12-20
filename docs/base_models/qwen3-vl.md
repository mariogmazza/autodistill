<span class="od-button">Object Detection</span>
<span class="bm-button">Base Model</span>

# What is Qwen3-VL?

[Qwen3-VL](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) is Alibaba's open vision-language model family (Apache-2.0). Besides reading text and describing images, it can point at objects: asked to locate things, it answers with JSON boxes on a 0-1000 grid. This base model asks for every class in your ontology and turns the answer into pixel boxes.

It is a good fit for documents, drawings and handwriting, where detectors trained on everyday photos struggle, and it runs locally: the 4B and 8B Instruct models fit on a 12 GB GPU.

Qwen3-VL is built into this fork of autodistill (no plugin package).

- **License:** Apache-2.0.
- **Scores:** vision-language models give no confidence per box, so every box gets 1.0. Check a sample of the labels by eye before you train on them.

## Installation

```bash
pip install "autodistill[qwen3-vl] @ git+https://github.com/mariogmazza/autodistill"
```

## Quickstart

```python
from autodistill.detection import CaptionOntology
from autodistill.models.qwen3_vl import Qwen3VL

base_model = Qwen3VL(
    ontology=CaptionOntology({"handwritten measurement": "measurement"}),
    model_id="Qwen/Qwen3-VL-4B-Instruct",  # or Qwen/Qwen3-VL-8B-Instruct
)
base_model.label("./scans", extension=".jpg")
```

To use Qwen2.5-VL, which writes absolute pixel coordinates, pass `coordinate_scale=None`. You can also change `prompt_template`; it must contain `{objects}`.

The parser lives in `autodistill.models.qwen3_vl.parse_grounding_output`, so you can reuse it with other grounding-capable models.
