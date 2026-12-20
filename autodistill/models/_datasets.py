from __future__ import annotations

import os
import shutil

import supervision as sv
import yaml

SPLITS = ("train", "valid")


def yolo_dataset_to_coco(
    dataset_yaml: str,
    output_dir: str | None = None,
    include_masks: bool = False,
) -> str:
    """
    Convert a dataset written by ``DetectionBaseModel.label`` (YOLO format, with
    ``train/`` and ``valid/`` folders next to ``data.yaml``) into the COCO layout
    that RF-DETR reads::

        output_dir/
          train/_annotations.coco.json + images
          valid/_annotations.coco.json + images
          test/_annotations.coco.json + images   (a copy of valid)

    Args:
        dataset_yaml: Path to the ``data.yaml`` that labeling wrote.
        output_dir: Where to write the COCO dataset. Defaults to a ``coco``
            folder beside ``data.yaml``.
        include_masks: Keep polygon masks (needed to train segmentation models).

    Returns:
        The COCO dataset folder.
    """
    dataset_dir = os.path.dirname(os.path.abspath(dataset_yaml))
    if output_dir is None:
        output_dir = os.path.join(dataset_dir, "coco")

    with open(dataset_yaml, "r") as file:
        names = yaml.safe_load(file).get("names")
    if not names:
        raise ValueError(f"No class names found in {dataset_yaml}")

    for split in SPLITS:
        images_dir = os.path.join(dataset_dir, split, "images")
        labels_dir = os.path.join(dataset_dir, split, "labels")
        if not os.path.isdir(images_dir):
            raise FileNotFoundError(
                f"Expected {images_dir}. Label the images with autodistill first."
            )

        dataset = sv.DetectionDataset.from_yolo(
            images_directory_path=images_dir,
            annotations_directory_path=labels_dir,
            data_yaml_path=dataset_yaml,
            force_masks=include_masks,
        )

        split_dir = os.path.join(output_dir, split)
        os.makedirs(split_dir, exist_ok=True)
        dataset.as_coco(
            images_directory_path=split_dir,
            annotations_path=os.path.join(split_dir, "_annotations.coco.json"),
        )

    test_dir = os.path.join(output_dir, "test")
    if os.path.exists(test_dir):
        shutil.rmtree(test_dir)
    shutil.copytree(os.path.join(output_dir, "valid"), test_dir)

    return output_dir
