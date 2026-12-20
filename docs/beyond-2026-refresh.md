# Beyond the 2026 Refresh — newest models and techniques (20 Dec 2026)

The 2026 refresh (v0.2.0) brought in SAM 3, YOLOE-26, Qwen3-VL, MM Grounding
DINO, YOLO26 and RF-DETR. This page covers what came after it — researched
20 Dec 2026 across papers, model releases and practitioner forums — what
this update (v0.3.0) integrates, and what it deliberately does not, and why.

## Integrated in v0.3.0

### Molmo 3 — new default-grade base labeler (Apache-2.0)

Ai2's Molmo 3 (weights 3 Dec 2026, fine-tuning code 17 Dec 2026) is the only
late-2026 labeler that is both newer than SAM 3 / Qwen3-VL and permissively
licensed. Dedicated pointing and segmentation heads (not coordinates as
text), native points and masks, and free-form referring expressions SAM 3
cannot follow. HF-reported segmentation 68.7 mIoU on PixMoPoints-Eval2 vs
SAM 3's 53.5; SAM 3 still refuses absent concepts better (92.2 vs 84.0 on
SACo/Gold), so the two complement each other — and fusing them is exactly
what the label-quality tools below are for. See
[Molmo 3](base_models/molmo3.md).

### RF-DETR Atto / Femto / Pico — edge targets, opt-in (PML 1.0)

Roboflow's Dec 2026 sizes below Nano (7.4–8.4M params, 1.0–1.7 ms on a T4;
Atto runs ~357 total FPS across 12 streams on a Jetson Orin Nano Super vs
Nano's 140, with ByteTrack ID switches dropping from 300+ to 7). They ship
in `rfdetr[plus]` under the Platform Model License, so the built-in
`RFDETR` target exposes them only with `accept_pml_license=True`.
Roboflow's own warning: Atto loses ~12 mAP50 on small, look-alike objects —
start with Femto or Pico for small objects.

### Label-quality techniques — `autodistill.label_quality`

- **Adapt-Label-Distill** (arXiv:2611.31604, 23 Nov 2026, MIT code): adapt
  the teacher on a small labeled subset first, then train the student with
  confidence-weighted loss and zero-gating. Reported +15.3 AP over STAC
  self-training; the student ran 188 FPS vs SAM 3's 2.9 FPS on a Jetson
  AGX Orin. `split_by_confidence` implements the gating bands.
- **Multi-teacher fusion**: supervision 0.33+ Weighted Box Fusion
  (`Detections.fuse`) — run SAM 3 + Molmo 3 (+ Grounding DINO), fuse, and
  treat agreement as confidence. `fuse_teacher_detections`.
- **Disagreement filtering** (DisCOD, ACCV 2026): delete the pseudo-labels
  teachers/prompts disagree about most before training.
  `agreement_filter` keeps boxes at least two teachers found.

## Researched, documented, NOT integrated — and why

| Candidate | What it is | Why not integrated |
|---|---|---|
| LocateAnything-3B (NVIDIA, May 2026) | Fastest VLM grounding found — Parallel Box Decoding, up to 2.5x throughput, built for automated dataset labeling; ~10–11 GB VRAM in an independent Dec 2026 bench | **NVIDIA non-commercial research license** — prototyping only |
| Rex-Omni 3B (IDEA, Oct 2025, Jan 2026 pointing update) | Best long-tail/complex-prompt F1 vs Grounding DINO (COCO 72.0 / LVIS 64.3); Rex-Omni+SAM cookbook | IDEA License 1.0, not Apache; slow (MLLM) |
| WeDetect (Tencent, CVPR 2026) | Real-time retrieval-style open-vocab; Tiny 37.4 AP @ 62.5 FPS vs Grounding DINO-T 27.4 @ 6 FPS | GPL-3.0 |
| H2-DETR (Intellindust, 9 Dec 2026) | On paper beats RF-DETR-2X (61.0 AP, 41% of the params, 1.68x faster); strong small-object gains | Headline Objects365 weights **not released** (retraining); non-commercial license |
| EdgeCrafter ECDet (Intellindust, Mar 2026) | 51.7 AP @ 10M params, detect+seg+pose, DINOv3-distilled; in Intel Geti / LightlyTrain | License conflict: original COCO weights Apache-2.0, upstream moved to non-commercial terms Aug 2026 — verify per checkpoint first |
| DEIMv2 / OV-DEIM | Strong small-model numbers (DEIMv2-S 50.9 AP @ 9.71M) | Both moved to non-commercial weights in 2026 |
| Qwen3.5 (Alibaba, Feb 2026) | Apache-2.0 successor generation to Qwen3-VL | No primary-source grounding benchmark verified yet; Molmo 3 is the safer VLM upgrade today |
| Moondream 3.1 | Native detect/point/segment API, fast | Custom license; Moondream Cloud shut down 13 Nov 2026 after acquisition |
| YOLO27 | Ultralytics' next generation | Preview only — no weights, code, or license; expected early 2027 |

Negative results: there is **no Grounding DINO 3 and no Florence-3** in any
source searched. IDEA's successors to Grounding DINO are DINO-X (API-only)
and Rex-Omni.

## Failure modes worth knowing (from the vendors' own docs, Dec 2026)

- **SAM 3 auto-labeling** produces tiny false positives on shadows, glare
  and textures, fragmented masks, and missed instances — Roboflow's own
  guidance: never treat auto-labeling as set-and-forget, and for specific
  variants/defects, hand-label a first batch, train a model, and use that
  model as the labeler.
- **YOLO26 deployment** (Dec 2026 reports): OpenVINO 2026.5 INT8 failures
  for OBB models on Intel GPUs, CoreAI INT8 crashes on depth exports, RKNN
  breakage with NumPy 2.4.
- **RF-DETR Atto** accuracy collapse on small look-alike objects (above).

## The current recommended pipeline

1. Label with **SAM 3 + Molmo 3** (add Grounding DINO where it helps).
2. **Fuse** the teachers and **gate by confidence**; hand-review the
   uncertain band only (`autodistill.label_quality`).
3. Train **RF-DETR** (Apache sizes, or Femto/Pico under PML for edge) or
   **YOLO26** as the student — with the Adapt-Label-Distill recipe:
   adapt the teacher on your hand-labeled subset first.
