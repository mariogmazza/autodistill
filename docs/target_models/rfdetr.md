<span class="od-button">Object Detection</span>
<span class="is-button">Instance Segmentation</span>
<span class="tm-button">Target Model</span>

# What is RF-DETR?

[RF-DETR](https://rfdetr.roboflow.com/) is Roboflow's real-time detection and segmentation transformer on a DINOv2 backbone (rfdetr 1.13, December 2026). Roboflow reports higher COCO accuracy than YOLO models of similar speed, and it fine-tunes well on small datasets.

RF-DETR is built into this fork of autodistill (no plugin package). `train()` first converts the YOLO-format labels that autodistill writes into the COCO layout RF-DETR reads (with masks for segmentation sizes).

- **License:** the code and the sizes offered here (Nano, Small, Medium, Large, and every segmentation size) are Apache-2.0. The Dec 2026 edge sizes Atto, Femto and Pico (and the XL/2XL sizes, not offered here) use Roboflow's Platform Model License (PML 1.0) and are opt-in: pass `accept_pml_license=True` after reading it. Commercial use is included when you deploy on Roboflow; commercial self-hosting needs the Enterprise add-on.
- **Hardware:** a CUDA GPU with 8 GB or more is recommended for training.

## Installation

```bash
pip install "autodistill[rfdetr] @ git+https://github.com/mariogmazza/autodistill"
```

## Quickstart

```python
from autodistill.models.rfdetr import RFDETR

target_model = RFDETR("small")              # "seg-small" for masks
target_model.train(
    "./context_images_labeled/data.yaml",
    epochs=50,
    batch_size=4,
    output_dir="rfdetr_output",
)

detections = target_model.predict("./test.jpg", confidence=0.5)
```

Sizes: `nano`, `small`, `medium`, `large`, `seg-nano`, `seg-small`, `seg-medium`, `seg-large`, `seg-xlarge`, `seg-2xlarge`, plus the PML-licensed edge sizes `atto` (7.4M params, 1.0 ms on a T4), `femto` (7.9M, 1.4 ms) and `pico` (8.4M, 1.7 ms) — built for multi-camera and CPU edge deployment. Roboflow's own caution: Atto loses about 12 mAP50 points on small, look-alike objects, so for small objects start with Femto or Pico. Example: `RFDETR("pico", accept_pml_license=True)` after `pip install "rfdetr[plus]"`. Load your trained checkpoint with `RFDETR("small", weights="rfdetr_output/checkpoint_best_total.pth")`.
