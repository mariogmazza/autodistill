import importlib
import os

from autodistill.models import BUILTIN_MODELS

AUTODISTILL_MODULES = [
    ("grounded_sam", "GroundedSAM"),
    ("grounding_dino", "GroundingDINO"),
    ("yolov8", "YOLOv8", "yolov8n.pt"),
    ("yolov5", "YOLOv5", "yolov5n.pt"),
    ("fastsam", "FastSAM"),
    ("owl-vit", "OWLViT"),
    ("albef", "ALBEF"),
    ("detic", "DETIC"),
    ("blipv2", "BLIPv2"),
    ("sam-clip", "SAMCLIP"),
    ("dinov2", "DINOv2"),
    ("yolonas", "YOLONAS"),
    ("blip", "BLIP"),
    ("vit", "ViT"),
    ("detr", "DETR"),
    ("llava", "LLaVA"),
    ("kosmos-2", "Kosmos2"),
    ("fastvit", "FastViT"),
    ("metaclip", "MetaCLIP"),
    ("owlv2", "owlv2"),
    ("azure-vision", "AzureVision"),
    ("rekognition", "Rekognition"),
    ("gcp-vision", "GCPVision"),
    ("roboflow-universe", "RoboflowUniverseModel"),
    ("codet", "CoDet"),
    ("altclip", "AltCLIP"),
    ("vlpart", "VLPart"),
]

PACKAGE_NAMES = [i[0] for i in AUTODISTILL_MODULES] + list(BUILTIN_MODELS)


def is_builtin_model(module_name: str) -> bool:
    """
    Checks whether a model ships inside this package (no plugin install needed).
    """
    return module_name in BUILTIN_MODELS


def import_builtin_model(module_name: str):
    """
    Imports a built-in model. Returns the class for base models, or an instance
    built with its default argument for target models, like plugin entries do.
    """
    module_path, class_name, default_argument = BUILTIN_MODELS[module_name]
    model_class = getattr(importlib.import_module(module_path), class_name)

    if default_argument is not None:
        return model_class(default_argument)

    return model_class


def is_module_installed(module_name: str) -> bool:
    """
    Checks whether a model is installed.

    Args:
        module_name (str): The name of the model to check. Must be one of the models in the `autodistill` registry.

    Returns:
        True if the model is installed, False otherwise.
    """

    try:
        importlib.import_module("autodistill_" + module_name)
    except:
        return False

    return True


def import_requisite_module(module_name: str, noninteractive_install: bool = False):
    """
    Imports a model for use in inference. Installs the model if it is not already installed.

    Args:
        module_name (str): The name of the model to import. Must be one of the models in the `autodistill` registry.
        noninteractive_install (bool): Whether to install the model without asking for user consent. Defaults to False.

    Returns:
        The model class.
    """
    if module_name not in PACKAGE_NAMES:
        print(
            f"Module {module_name} not found. Please choose from the following modules: {PACKAGE_NAMES}"
        )
        exit()

    if is_builtin_model(module_name):
        return import_builtin_model(module_name)

    if not is_module_installed(module_name):
        if noninteractive_install:
            os.system(f"pip install autodistill_{module_name}")
        else:
            consent = input(
                f"Module {module_name} is not installed. Would you like to install it? (y/n): "
            )
            if consent == "y":
                os.system(f"pip install autodistill_{module_name}")
            else:
                print(
                    f"{module_name} is required to run this script with your current configuration. Change your chosen model or run `autodistill` again to install {module_name}."
                )
                exit()

    module = importlib.import_module("autodistill_" + module_name)

    full_module = AUTODISTILL_MODULES[PACKAGE_NAMES.index(module_name)]

    if len(full_module) == 3:
        return getattr(module, full_module[1])(full_module[2])

    return getattr(module, full_module[1])
