import numpy as np
import supervision as sv

from autodistill.label_quality import (
    agreement_filter,
    fuse_teacher_detections,
    split_by_confidence,
)
from autodistill.models.molmo3 import masks_to_boxes


def _detections(boxes, confidences, class_ids):
    return sv.Detections(
        xyxy=np.array(boxes, dtype=np.float32),
        confidence=np.array(confidences, dtype=np.float32),
        class_id=np.array(class_ids, dtype=int),
    )


def test_split_by_confidence_bands():
    detections = _detections(
        [[0, 0, 10, 10], [20, 20, 30, 30], [40, 40, 50, 50]],
        [0.9, 0.4, 0.1],
        [0, 0, 1],
    )

    accepted, uncertain, rejected = split_by_confidence(detections)

    assert len(accepted) == 1
    assert len(uncertain) == 1
    assert len(rejected) == 1
    assert accepted.xyxy[0].tolist() == [0, 0, 10, 10]


def test_split_by_confidence_without_scores_accepts_all():
    detections = sv.Detections(
        xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
        class_id=np.array([0]),
    )

    accepted, uncertain, rejected = split_by_confidence(detections)

    assert len(accepted) == 1
    assert len(uncertain) == 0
    assert len(rejected) == 0


def test_agreement_filter_drops_single_teacher_boxes():
    teacher_a = _detections(
        [[0, 0, 10, 10], [100, 100, 120, 120]], [0.9, 0.9], [0, 0]
    )
    teacher_b = _detections([[1, 1, 11, 11]], [0.8], [0])

    kept = agreement_filter([teacher_a, teacher_b], min_teachers=2)

    assert len(kept) == 1
    assert kept.xyxy[0].tolist() == [0, 0, 10, 10]


def test_agreement_filter_respects_class():
    teacher_a = _detections([[0, 0, 10, 10]], [0.9], [0])
    teacher_b = _detections([[1, 1, 11, 11]], [0.8], [1])

    kept = agreement_filter([teacher_a, teacher_b], min_teachers=2)

    assert len(kept) == 0


def test_fuse_teacher_detections_merges_agreeing_boxes():
    teacher_a = _detections([[0, 0, 10, 10]], [0.9], [0])
    teacher_b = _detections([[1, 1, 11, 11]], [0.8], [0])

    fused = fuse_teacher_detections([teacher_a, teacher_b])

    assert len(fused) == 1


def test_fuse_teacher_detections_empty():
    fused = fuse_teacher_detections([sv.Detections.empty(), sv.Detections.empty()])

    assert len(fused) == 0


def test_masks_to_boxes_bounds_and_empty_drop():
    masks = np.zeros((3, 10, 12), dtype=bool)
    masks[0, 2:5, 3:7] = True
    masks[2, 0, 0] = True

    boxes, kept = masks_to_boxes(masks)

    assert kept.tolist() == [0, 2]
    assert boxes[0].tolist() == [3, 2, 7, 5]
    assert boxes[1].tolist() == [0, 0, 1, 1]


def test_masks_to_boxes_empty_input():
    boxes, kept = masks_to_boxes(np.zeros((0, 4, 4), dtype=bool))

    assert boxes.shape == (0, 4)
    assert kept.tolist() == []
