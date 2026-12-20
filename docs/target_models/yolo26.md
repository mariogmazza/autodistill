<span class="od-button">Object Detection</span>
<span class="is-button">Instance Segmentation</span>
<span class="tm-button">Target Model</span>

# What is YOLO26?

[YOLO26](https://docs.ultralytics.com/models/yolo26/) is the newest Ultralytics YOLO (January 2026). It drops DFL, adds an optional NMS-free head, and Ultralytics reports YOLO26n is about 37% faster on CPU than YOLO11n, which helps when the trained model runs on office PCs.

YOLO26 is built into this fork of autodistill (no plugin package).

- **License:** AGPL-3.0, and models you train default to AGPL-3.0. Ultralytics sells an Enterprise License for closed use.
- **Weights:** `yolo26{n,s,m,l,x}.pt` for boxes, `yolo26{n,s,m,l,x}-seg.pt` for masks.

## Installation

```bash
pip install "autodistill[yolo26] @ git+https://github.com/mariogmazza/autodistill"
```

## Quickstart

```python
from autodistill.models.yolo26 import YOLO26

target_model = YOLO26("yolo26s.pt")         # "yolo26s-seg.pt" for masks
target_model.train("./context_images_labeled/data.yaml", epochs=100, device=0)

detections = target_model.predict("./test.jpg", confidence=0.5)
```

Any other keyword (`imgsz`, `batch`, `patience`, ...) goes straight to Ultralytics' `train()`.
