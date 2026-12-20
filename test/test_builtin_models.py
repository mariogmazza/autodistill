"""
Tests for the built-in 2026 models. Heavy libraries (torch, transformers,
ultralytics, rfdetr) are replaced by small fakes, so these run on any CPU
with no downloads.
"""

import os
import sys
import types

import numpy as np
import pytest
import supervision as sv
import yaml
from PIL import Image

from autodistill import registry
from autodistill.detection import CaptionOntology, DetectionBaseModel
from autodistill.models import BUILTIN_MODELS
from autodistill.models._datasets import yolo_dataset_to_coco
from autodistill.models.qwen3_vl import match_label, parse_grounding_output

ONTOLOGY = CaptionOntology({"a house": "house", "a tree": "tree"})


class FakeTensor:
    """Enough of a torch tensor for the code under test."""

    def __init__(self, value):
        self.value = np.asarray(value)

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.value

    def tolist(self):
        return self.value.tolist()


class FakeInputs(dict):
    def __init__(self, image, **extra):
        super().__init__(extra)
        self.image = image
        self.input_ids = [[1, 2, 3]]

    def to(self, device):
        return self

    def get(self, key, default=None):
        if key == "original_sizes":
            return FakeTensor([[self.image.height, self.image.width]])
        return super().get(key, default)


class NoGrad:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def fake_torch():
    torch = types.ModuleType("torch")
    torch.no_grad = NoGrad
    torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    torch.backends = types.SimpleNamespace(
        mps=types.SimpleNamespace(is_available=lambda: False)
    )
    return torch


class FakeModel:
    def __init__(self):
        self.calls = []

    def to(self, device):
        self.device = device
        return self

    def eval(self):
        return self

    def __call__(self, **inputs):
        self.calls.append(inputs)
        return {"prompt": inputs.get("text")}


@pytest.fixture
def image():
    return Image.new("RGB", (200, 100), "white")


@pytest.fixture
def fake_transformers(monkeypatch):
    transformers = types.ModuleType("transformers")
    monkeypatch.setitem(sys.modules, "torch", fake_torch())
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    return transformers


def test_every_builtin_is_in_the_registry():
    for name in BUILTIN_MODELS:
        assert name in registry.PACKAGE_NAMES
        assert registry.is_builtin_model(name)


def test_existing_plugin_entries_are_unchanged():
    plugin_names = [entry[0] for entry in registry.AUTODISTILL_MODULES]
    for name in ["grounded_sam", "grounding_dino", "yolov8", "owlv2", "vlpart"]:
        assert name in plugin_names
        assert not registry.is_builtin_model(name)


def test_builtin_base_models_import_without_heavy_dependencies():
    for name in ["sam3", "yoloe", "qwen3_vl", "mm_grounding_dino"]:
        model_class = registry.import_requisite_module(name)
        assert issubclass(model_class, DetectionBaseModel)


def test_missing_dependency_says_what_to_install(monkeypatch):
    from autodistill.models.yolo26 import YOLO26

    monkeypatch.setitem(sys.modules, "ultralytics", None)
    with pytest.raises(ImportError, match="pip install"):
        YOLO26()


def test_sam3_maps_each_prompt_to_its_class(fake_transformers, image):
    class Processor:
        @classmethod
        def from_pretrained(cls, model_id):
            return cls()

        def __call__(self, images, text, return_tensors):
            return FakeInputs(images, text=text)

        def post_process_instance_segmentation(self, outputs, **kwargs):
            assert kwargs["target_sizes"] == [[100, 200]]
            if outputs["prompt"] == "a tree":
                mask = np.zeros((1, 100, 200), dtype=bool)
                mask[0, 10:20, 30:40] = True
                return [
                    {
                        "boxes": FakeTensor([[30, 10, 40, 20]]),
                        "masks": FakeTensor(mask),
                        "scores": FakeTensor([0.9]),
                    }
                ]
            return [
                {
                    "boxes": FakeTensor(np.zeros((0, 4))),
                    "masks": FakeTensor(np.zeros((0, 100, 200), dtype=bool)),
                    "scores": FakeTensor([]),
                }
            ]

    model = FakeModel()
    fake_transformers.Sam3Processor = Processor
    fake_transformers.Sam3Model = types.SimpleNamespace(
        from_pretrained=lambda model_id: model
    )

    from autodistill.models.sam3 import SAM3

    detections = SAM3(ONTOLOGY).predict(image)

    assert [call["text"] for call in model.calls] == ["a house", "a tree"]
    assert len(detections) == 1
    assert detections.class_id.tolist() == [1]
    assert detections.mask.shape == (1, 100, 200)
    assert detections.xyxy.tolist() == [[30, 10, 40, 20]]


def test_sam3_with_nothing_found_returns_empty(fake_transformers, image):
    class Processor:
        @classmethod
        def from_pretrained(cls, model_id):
            return cls()

        def __call__(self, images, text, return_tensors):
            return FakeInputs(images, text=text)

        def post_process_instance_segmentation(self, outputs, **kwargs):
            return [
                {
                    "boxes": FakeTensor(np.zeros((0, 4))),
                    "masks": FakeTensor(np.zeros((0, 100, 200), dtype=bool)),
                    "scores": FakeTensor([]),
                }
            ]

    fake_transformers.Sam3Processor = Processor
    fake_transformers.Sam3Model = types.SimpleNamespace(
        from_pretrained=lambda model_id: FakeModel()
    )

    from autodistill.models.sam3 import SAM3

    assert len(SAM3(ONTOLOGY).predict(image)) == 0


def test_sam3_explains_an_old_transformers(fake_transformers):
    from autodistill.models.sam3 import SAM3

    with pytest.raises(ImportError, match="SAM 3"):
        SAM3(ONTOLOGY)


def test_mm_grounding_dino_runs_one_prompt_at_a_time(fake_transformers, image):
    class Processor:
        def __call__(self, images, text, return_tensors):
            return FakeInputs(images, text=text)

        def post_process_grounded_object_detection(self, outputs, input_ids, **kw):
            assert kw["target_sizes"] == [(100, 200)]
            if outputs["prompt"] == [["a house"]]:
                return [
                    {
                        "boxes": FakeTensor([[1, 2, 50, 60], [60, 2, 90, 40]]),
                        "scores": FakeTensor([0.8, 0.5]),
                    }
                ]
            return [{"boxes": FakeTensor(np.zeros((0, 4))), "scores": FakeTensor([])}]

    fake_transformers.AutoProcessor = types.SimpleNamespace(
        from_pretrained=lambda model_id: Processor()
    )
    fake_transformers.AutoModelForZeroShotObjectDetection = types.SimpleNamespace(
        from_pretrained=lambda model_id: FakeModel()
    )

    from autodistill.models.mm_grounding_dino import MMGroundingDINO

    detections = MMGroundingDINO(ONTOLOGY).predict(image)

    assert detections.class_id.tolist() == [0, 0]
    assert detections.confidence.tolist() == pytest.approx([0.8, 0.5])


def test_qwen3_vl_parses_relative_boxes():
    answer = """```json
[
  {"bbox_2d": [0, 0, 500, 500], "label": "a house"},
  {"bbox_2d": [500, 500, 1000, 1000], "label": "Tree"},
  {"bbox_2d": [10, 10, 20, 20], "label": "car"}
]
```"""
    xyxy, class_id = parse_grounding_output(
        answer, ONTOLOGY.prompts(), width=200, height=100
    )

    assert xyxy.tolist() == [[0, 0, 100, 50], [100, 50, 200, 100]]
    assert class_id.tolist() == [0, 1]


def test_qwen3_vl_parses_absolute_boxes_and_loose_text():
    answer = 'Sure! {"bbox_2d": [10, 20, 30, 40], "label": "a tree"} and more'
    xyxy, class_id = parse_grounding_output(
        answer, ONTOLOGY.prompts(), width=200, height=100, coordinate_scale=None
    )
    assert xyxy.tolist() == [[10, 20, 30, 40]]
    assert class_id.tolist() == [1]


def test_qwen3_vl_drops_bad_boxes_and_clips():
    answer = (
        '[{"bbox_2d": [5, 5, 5, 5], "label": "a house"},'
        ' {"bbox_2d": [900, 900, 1200, 1100], "label": "a house"},'
        ' {"bbox_2d": "nope", "label": "a house"}]'
    )
    xyxy, class_id = parse_grounding_output(
        answer, ONTOLOGY.prompts(), width=200, height=100
    )
    assert xyxy.tolist() == [[180, 90, 200, 100]]


def test_qwen3_vl_empty_answer():
    xyxy, class_id = parse_grounding_output("[]", ONTOLOGY.prompts(), 200, 100)
    assert xyxy.shape == (0, 4) and class_id.shape == (0,)


def test_match_label():
    prompts = ["house", "big house", "tree"]
    assert match_label("Big House", prompts) == 1
    assert match_label("small house roof", prompts) == 0
    assert match_label("car", prompts) is None
    assert match_label(None, prompts) is None
    assert match_label(None, ["house"]) == 0


def test_qwen3_vl_predict(fake_transformers, image):
    class Processor:
        def apply_chat_template(self, messages, **kwargs):
            prompt = messages[0]["content"][1]["text"]
            assert '"a house"' in prompt and '"a tree"' in prompt
            return FakeInputs(messages[0]["content"][0]["image"])

        def batch_decode(self, trimmed, **kwargs):
            return ['[{"bbox_2d": [0, 0, 1000, 1000], "label": "a tree"}]']

    class Model(FakeModel):
        def generate(self, **kwargs):
            return [[1, 2, 3, 9, 9]]

    fake_transformers.AutoProcessor = types.SimpleNamespace(
        from_pretrained=lambda model_id: Processor()
    )
    fake_transformers.Qwen3VLForConditionalGeneration = types.SimpleNamespace(
        from_pretrained=lambda model_id, dtype: Model()
    )

    from autodistill.models.qwen3_vl import Qwen3VL

    detections = Qwen3VL(ONTOLOGY).predict(image)
    assert detections.xyxy.tolist() == [[0, 0, 200, 100]]
    assert detections.class_id.tolist() == [1]
    assert detections.confidence.tolist() == [1.0]


def test_yoloe_sets_ontology_prompts(monkeypatch, image):
    seen = {}

    class FakeYOLOE:
        def __init__(self, weights):
            seen["weights"] = weights

        def set_classes(self, names):
            seen["classes"] = names

        def predict(self, image, verbose, conf):
            seen["conf"] = conf
            return ["result"]

    monkeypatch.setitem(
        sys.modules, "ultralytics", types.SimpleNamespace(YOLOE=FakeYOLOE)
    )
    monkeypatch.setattr(
        sv.Detections, "from_ultralytics", staticmethod(lambda r: sv.Detections.empty())
    )

    from autodistill.models.yoloe import YOLOE

    model = YOLOE(ONTOLOGY)
    model.predict(image, confidence=0.4)
    assert seen == {
        "weights": "yoloe-26s-seg.pt",
        "classes": ["a house", "a tree"],
        "conf": 0.4,
    }


def test_yolo26_trains_with_dataset_yaml(monkeypatch):
    calls = {}

    class FakeYOLO:
        def __init__(self, weights):
            calls["weights"] = weights

        def train(self, **kwargs):
            calls["train"] = kwargs

    monkeypatch.setitem(
        sys.modules, "ultralytics", types.SimpleNamespace(YOLO=FakeYOLO)
    )
    target = registry.import_requisite_module("yolo26")
    target.train(dataset_yaml="data.yaml", epochs=3, device=0)

    assert calls == {
        "weights": "yolo26n.pt",
        "train": {"data": "data.yaml", "epochs": 3, "device": 0},
    }


def write_labeled_dataset(root, with_masks=False):
    """A tiny dataset laid out the way DetectionBaseModel.label() leaves it."""
    names = ["house", "tree"]
    for split, count in [("train", 3), ("valid", 1)]:
        os.makedirs(os.path.join(root, split, "images"))
        os.makedirs(os.path.join(root, split, "labels"))
        for index in range(count):
            stem = f"{split}_{index}"
            Image.new("RGB", (64, 48), "white").save(
                os.path.join(root, split, "images", stem + ".jpg")
            )
            if with_masks:
                line = "1 0.1 0.1 0.5 0.1 0.5 0.6 0.1 0.6"
            else:
                line = "0 0.5 0.5 0.25 0.5"
            with open(os.path.join(root, split, "labels", stem + ".txt"), "w") as f:
                f.write(line + "\n")
    data_yaml = os.path.join(root, "data.yaml")
    with open(data_yaml, "w") as f:
        yaml.dump({"names": names, "nc": 2, "train": "train", "val": "valid"}, f)
    return data_yaml


def test_yolo_dataset_to_coco(tmp_path):
    import json

    data_yaml = write_labeled_dataset(str(tmp_path / "labeled"))
    coco_dir = yolo_dataset_to_coco(data_yaml)

    for split, count in [("train", 3), ("valid", 1), ("test", 1)]:
        with open(os.path.join(coco_dir, split, "_annotations.coco.json")) as f:
            coco = json.load(f)
        assert len(coco["images"]) == count
        assert len(coco["annotations"]) == count
        assert [c["name"] for c in coco["categories"]][-2:] == ["house", "tree"]


def test_yolo_dataset_to_coco_keeps_masks(tmp_path):
    import json

    data_yaml = write_labeled_dataset(str(tmp_path / "labeled"), with_masks=True)
    coco_dir = yolo_dataset_to_coco(data_yaml, include_masks=True)

    with open(os.path.join(coco_dir, "train", "_annotations.coco.json")) as f:
        annotation = json.load(f)["annotations"][0]
    assert annotation["segmentation"]


def test_yolo_dataset_to_coco_needs_labels(tmp_path):
    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text("names: [house]\n")
    with pytest.raises(FileNotFoundError):
        yolo_dataset_to_coco(str(data_yaml))


def test_rfdetr_converts_then_trains(monkeypatch, tmp_path):
    calls = {}

    class FakeRFDETR:
        def __init__(self, **kwargs):
            calls["init"] = kwargs

        def train(self, **kwargs):
            calls["train"] = kwargs

    monkeypatch.setitem(
        sys.modules,
        "rfdetr",
        types.SimpleNamespace(RFDETRSmall=FakeRFDETR, RFDETRSegNano=FakeRFDETR),
    )
    from autodistill.models.rfdetr import RFDETR

    data_yaml = write_labeled_dataset(str(tmp_path / "labeled"))
    RFDETR("small", weights="best.pth").train(data_yaml, epochs=2)

    assert calls["init"] == {"pretrain_weights": "best.pth"}
    assert calls["train"]["epochs"] == 2
    assert os.path.exists(
        os.path.join(calls["train"]["dataset_dir"], "train", "_annotations.coco.json")
    )
    assert RFDETR("seg-nano").is_segmentation


def test_rfdetr_rejects_unknown_size(monkeypatch):
    monkeypatch.setitem(sys.modules, "rfdetr", types.SimpleNamespace())
    from autodistill.models.rfdetr import RFDETR

    with pytest.raises(ValueError, match="Choose one of"):
        RFDETR("xlarge")
