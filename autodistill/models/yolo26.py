from __future__ import annotations

from typing import Any

import supervision as sv

from autodistill.detection import DetectionTargetModel

from ._deps import require

INSTALL_HINT = '"ultralytics>=8.4.0"'


class YOLO26(DetectionTargetModel):
    """
    Ultralytics YOLO26 (Jan 2026), the newest YOLO. It drops DFL, offers an
    optional NMS-free head and, per Ultralytics, runs YOLO26n about 37% faster
    on CPU than YOLO11n, which suits office PCs without a big GPU.

    Use ``yolo26n.pt`` ... ``yolo26x.pt`` for boxes and ``yolo26n-seg.pt`` ...
    ``yolo26x-seg.pt`` for masks. License: AGPL-3.0, and models you train
    default to AGPL-3.0 too (Ultralytics sells an Enterprise License).

    Example:
        >>> from autodistill.models.yolo26 import YOLO26
        >>> target = YOLO26("yolo26s.pt")
        >>> target.train("./images_labeled/data.yaml", epochs=100)
    """

    def __init__(self, model_name: str = "yolo26n.pt"):
        ultralytics = require("ultralytics", INSTALL_HINT)
        self.model_name = model_name
        self.yolo = ultralytics.YOLO(model_name)

    def predict(self, input: Any, confidence: float = 0.5) -> sv.Detections:
        result = self.yolo(input, conf=confidence, verbose=False)[0]
        return sv.Detections.from_ultralytics(result)

    def train(
        self,
        dataset_yaml: str,
        epochs: int = 200,
        device: str | int | None = None,
        **kwargs,
    ):
        if device is not None:
            kwargs["device"] = device
        return self.yolo.train(data=dataset_yaml, epochs=epochs, **kwargs)
