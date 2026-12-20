"""
Built-in base and target models added in this fork (2026 refresh).

Each model lives in its own module and imports its heavy dependencies
(torch, transformers, ultralytics, rfdetr) only when you create it, so
``import autodistill`` stays light. Install only what you use, for example
``pip install "transformers>=5.0" torch`` for SAM 3.
"""

BUILTIN_MODELS = {
    # name: (module, class, default constructor argument or None)
    "sam3": ("autodistill.models.sam3", "SAM3", None),
    "molmo3": ("autodistill.models.molmo3", "Molmo3", None),
    "yoloe": ("autodistill.models.yoloe", "YOLOE", None),
    "qwen3_vl": ("autodistill.models.qwen3_vl", "Qwen3VL", None),
    "mm_grounding_dino": (
        "autodistill.models.mm_grounding_dino",
        "MMGroundingDINO",
        None,
    ),
    "yolo26": ("autodistill.models.yolo26", "YOLO26", "yolo26n.pt"),
    "rfdetr": ("autodistill.models.rfdetr", "RFDETR", "medium"),
}

__all__ = ["BUILTIN_MODELS"]
