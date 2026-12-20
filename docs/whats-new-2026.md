# 2026 model refresh

This fork adds six models released or updated between late 2025 and December 2026. They are **built in**: they ship inside the `autodistill` package under `autodistill.models`, so there is no separate plugin to install, only the libraries each model needs.

| Model | Role | Output | License | Runs on a 12 GB GPU |
| :-- | :-- | :-- | :-- | :-- |
| [SAM 3](base_models/sam3.md) | Base | boxes + masks | SAM License, gated weights | Yes |
| [YOLOE-26](base_models/yoloe.md) | Base | boxes + masks | AGPL-3.0 | Yes, fastest |
| [Qwen3-VL](base_models/qwen3-vl.md) | Base | boxes | Apache-2.0 | 4B and 8B, yes |
| [MM Grounding DINO](base_models/mm-grounding-dino.md) | Base | boxes | Apache-2.0 code | Yes |
| [YOLO26](target_models/yolo26.md) | Target | boxes or masks | AGPL-3.0 | Yes |
| [RF-DETR](target_models/rfdetr.md) | Target | boxes or masks | Apache-2.0 (sizes offered) | Yes |

## Which to pick

- **Most accurate labels on photos:** SAM 3. It finds every instance of a text concept and gives masks.
- **Thousands of images, quickly:** YOLOE-26.
- **Documents, drawings, handwriting or scanned forms:** Qwen3-VL. A vision-language model understands page layout far better than photo detectors. Check its boxes by eye, since it gives no scores.
- **Pip-only install, no CUDA build step (for example on Windows):** MM Grounding DINO.
- **Student model you can ship commercially without AGPL terms:** RF-DETR.
- **Student model for CPU-only machines or easy ONNX export:** YOLO26 (mind its AGPL license).

## Install

Install only the extras you need, from this fork:

```bash
pip install "autodistill[sam3,rfdetr] @ git+https://github.com/mariogmazza/autodistill"
```

Extras: `sam3`, `qwen3-vl`, `mm-grounding-dino`, `yoloe`, `yolo26`, `rfdetr`.

## End to end

```python
from autodistill.detection import CaptionOntology
from autodistill.models.sam3 import SAM3
from autodistill.models.rfdetr import RFDETR

base_model = SAM3(CaptionOntology({"house outline": "house"}))
base_model.label("./images", extension=".jpg", output_folder="./dataset")

target_model = RFDETR("seg-small")
target_model.train("./dataset/data.yaml", epochs=50)
```

The command line works too, since the new models are in the registry:

```bash
autodistill ./images --base sam3 --target yolo26 --ontology '{"house outline": "house"}' --output ./dataset
```

## What was checked

- Upstream `autodistill/autodistill` has no release newer than 0.1.29 (its last commit is Sep 28 2026), so this fork was already current with it.
- Each model's name, version, license and API were checked on its official page or repository in December 2026.
- Every new model has unit tests that run with no GPU and no downloads. YOLOE-26 labeling, YOLO26 training, and RF-DETR detection and segmentation training were also run for real on CPU.
