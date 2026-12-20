"""
Label-quality tools for pseudo-labeled datasets (Dec 2026 refresh).

Base models write labels no human checked. Three published ideas, all with
code, measurably improve the student trained on those labels, and this
module implements the dataset-level parts of each:

- **Confidence gating** — Adapt-Label-Distill (arXiv:2611.31604, Nov 2026,
  MIT code) fine-tunes the teacher on a small labeled subset, then trains
  the student with a confidence-weighted loss and *zero-gating*: uncertain
  pseudo-labels get loss weight 0 instead of becoming false background.
  :func:`split_by_confidence` is the dataset-level half of that recipe —
  it separates labels into train / review / discard bands.
- **Multi-teacher fusion** — running two or three different teachers and
  fusing their boxes with Weighted Box Fusion (supervision 0.33+,
  :meth:`supervision.Detections.fuse`) beats any single teacher, and the
  fused confidence reflects teacher agreement. See
  :func:`fuse_teacher_detections`.
- **Disagreement filtering** — DisCOD (ACCV 2026) deletes the pseudo-labels
  that prompts/teachers disagree about most, before student training.
  :func:`agreement_filter` keeps only boxes at least ``min_teachers``
  different teachers agree on.

None of these replace looking at a sample of labels yourself. They decide
which labels are worth your time.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np
import supervision as sv


def split_by_confidence(
    detections: sv.Detections,
    accept_threshold: float = 0.5,
    review_threshold: float = 0.25,
) -> Tuple[sv.Detections, sv.Detections, sv.Detections]:
    """
    Split detections into (accepted, uncertain, rejected) by confidence.

    Accepted labels are ready to train on. Uncertain ones are the
    zero-gating band from Adapt-Label-Distill: do not train on them as
    positives and do not let them count as background either — hold them
    out for a human review pass. Rejected labels are discarded.

    Detections without confidence scores are all returned as accepted:
    there is nothing to gate on.
    """
    if len(detections) == 0 or detections.confidence is None:
        return detections, sv.Detections.empty(), sv.Detections.empty()

    confidence = np.asarray(detections.confidence)
    accepted = detections[confidence >= accept_threshold]
    uncertain = detections[
        (confidence >= review_threshold) & (confidence < accept_threshold)
    ]
    rejected = detections[confidence < review_threshold]
    return accepted, uncertain, rejected


def fuse_teacher_detections(
    teacher_detections: Sequence[sv.Detections],
    iou_threshold: float = 0.55,
    source_weights: Sequence[float] | None = None,
) -> sv.Detections:
    """
    Fuse several teachers' detections on the same image into one label set
    with Weighted Box Fusion (needs supervision 0.33 or newer).

    Boxes several teachers agree on merge into one box whose confidence
    reflects the agreement; a box only one teacher saw keeps a low fused
    confidence, so :func:`split_by_confidence` can gate on it afterwards.
    """
    fuse = getattr(sv.Detections, "fuse", None)
    if fuse is None:
        raise ImportError(
            "Detections.fuse needs supervision 0.33 or newer. "
            "Upgrade with: pip install -U supervision"
        )

    non_empty = [d for d in teacher_detections if len(d) > 0]
    if not non_empty:
        return sv.Detections.empty()
    if len(non_empty) == 1:
        return non_empty[0]

    return fuse(
        *non_empty,
        threshold=iou_threshold,
        source_weights=list(source_weights) if source_weights else None,
    )


def agreement_filter(
    teacher_detections: Sequence[sv.Detections],
    min_teachers: int = 2,
    iou_threshold: float = 0.5,
) -> sv.Detections:
    """
    Keep only boxes that at least ``min_teachers`` different teachers
    produced (same class, IoU at or above ``iou_threshold``).

    This is the simple form of DisCOD's disagreement-guided deletion: a box
    a single teacher hallucinated disappears, a box two teachers found
    independently almost certainly is something. The kept boxes are the
    first teacher's copies; fuse first with
    :func:`fuse_teacher_detections` if you want merged boxes instead.
    """
    teachers = [d for d in teacher_detections if len(d) > 0]
    if not teachers or min_teachers <= 1:
        return (
            sv.Detections.merge(teachers) if teachers else sv.Detections.empty()
        )

    keep = np.zeros(len(teachers[0]), dtype=bool)

    for index, box in enumerate(teachers[0].xyxy):
        supporters = 1
        for other in teachers[1:]:
            if len(other) == 0:
                continue
            ious = sv.box_iou_batch(
                np.array([box], dtype=np.float32), other.xyxy.astype(np.float32)
            )[0]
            same_class = (
                other.class_id == teachers[0].class_id[index]
                if other.class_id is not None and teachers[0].class_id is not None
                else np.ones(len(other), dtype=bool)
            )
            if np.any((ious >= iou_threshold) & same_class):
                supporters += 1
        keep[index] = supporters >= min_teachers

    return teachers[0][keep]
