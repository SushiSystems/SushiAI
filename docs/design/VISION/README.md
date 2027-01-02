# Vision

**Status:** Open — phases 1-4 to be verified
**About:** How SushiAI trains and runs detection, segmentation and classification models on images, as the first domain.
**Modules:** `modules/vision/blocks`, `modules/vision/detect`, `modules/vision/segment`, `modules/vision/inference`, `modules/vision/training`, `modules/vision/registration`, `modules/vision/c_api`

## Problem

How SushiAI builds, trains and runs a model that reads images: a classifier, a detector with anchor
boxes, a detector without them, and a semantic segmenter. Vision was the first domain and grew one
programme stage at a time, so before this topic its intent sat in five work folders and in the
phase tables of three other topics. The topic answers four needs:

1. One page that says which module of `modules/vision/` holds what, the way
   [LANGUAGE](../LANGUAGE/README.md) does for text.
2. A patch embedding, a transformer block and a ConvNeXt block beside the convolutional blocks of
   the YOLO family, so that a model file composes a ViT or a ConvNeXt backbone.
3. Detection losses past those the imported models train with, which are the anchor delta, the
   distribution focal loss and the IoU terms: a classification loss weighted by box quality, an
   assignment that keeps small targets, and a schedule between the one-to-many and the one-to-one
   head.
4. An evaluation that reads flipped and scaled views of an image and fuses their boxes.

## Solution

Rulings made on 2026-12-20 by the engineer. The owner asked for a vision topic beside the language
one, and for each topic to own the modules its subject lives in:

| Subject | Ruling |
| --- | --- |
| Scope | The domain tier `modules/vision`: its blocks, the host side of detection and segmentation, the detection training steps, inference, the registries and the C interface |
| What other topics keep | Reading images and labels (`vision/datasets`, `vision/codecs`, `vision/imaging`) is [DATASETS](../DATASETS/README.md). Bringing a model in and writing one out (`vision/importers`, `vision/exporters`) is [MODEL_IMPORT](../MODEL_IMPORT/README.md). The layers a block is built from are `modules/layers/nn`, which [ADAPTATION](../ADAPTATION/README.md) owns |
| Phases 1 to 5 | They are stages 4, 6 and 7 of [PROGRAMME](../PROGRAMME/README.md) and the work folders that carry them, placed here in the state they had. Their detail stays in those folders until each closes |
| Phases 6 to 9 | They hold the vision units that [ADAPTATION](../ADAPTATION/README.md) listed among the layers and objectives of every domain |
| No generations | No row, key, value or code path names a model generation; a model is whatever its file composes (ruling of 2026-10-25 in the ultralytics detectors plan in the version history) |
| Tier rule | No module of `vision` includes a header of `modules/language`, nor the reverse ([DOMAIN_MODULES](../DOMAIN_MODULES/README.md)). A unit both domains need goes to `layers/nn` or `layers/train` |
| Backbone model files | `applications/examples/vit_tiny` and `convnext_tiny` ship with a `model.json` and no training file (2026-12-23) |
| Loss-changing roles | A detection run refuses data publishing `soft_labels` or `sample_weight`, since no detection objective reads them (2026-12-22, backlog B-257) |
| YOLOX training | Phase 10, in this document. Its rules in full are in [TRAINING_RULES.md](TRAINING_RULES.md) |
| Code of other projects | The owner ruled on 2026-12-28 that the matching and the loss of YOLOv5 and the units adapted from YOLOX are written anew (phase 11), and that the scripts running Ultralytics carry the AGPL-3.0 |

## Literature review

- **Anchor detectors.** Redmon and Farhadi (2018), YOLOv3; Bochkovskiy et al. (2020), YOLOv4; Wang et
  al. (2022), YOLOv7; Jocher (2020), YOLOv5 release 7.0. Taken: the anchor grid, the box coding and
  the per-head delta, reproduced against Darknet's own tensors
  (the darknet yolo report in the version history).
- **Anchor-free detectors.** Ge et al. (2021), YOLOX; Li et al. (2020), the distribution focal loss;
  Feng et al. (2021), task-aligned assignment; Ultralytics YOLOv8, YOLO11 and YOLO26. Taken: one
  anchor-free unit for the three Ultralytics models, the decoupled head of YOLOX, and the
  one-to-one branch of YOLO26 that needs no suppression. For training YOLOX, its SimOTA
  assignment, a dynamic-count simplification of OTA (Ge et al., 2021).
- **Backbones.** Dosovitskiy et al. (2020), ViT; Darcet et al. (2024), register tokens; Heo et al.
  (2024), rotary positions in two dimensions; Liu et al. (2022), ConvNeXt; Woo et al. (2023),
  global response normalisation; Hu et al. (2018), squeeze and excitation.
- **Quality losses.** Zhang et al. (2021), varifocal loss; Huang et al. (2025), the
  matchability-aware loss of DEIM; Abraham and Khan (2019), the focal Tversky loss.
- **Evaluation.** Solovyev et al. (2021), weighted box fusion. Taken over suppression for merging
  views, since it averages the boxes of a cluster where suppression drops all but one.

No line of a reference implementation's source is to stay in the repository; a reference produces
tensors outside it and the tests compare against them. Seven units do not meet this rule yet, and
phase 11 writes them anew from [TRAINING_RULES.md](TRAINING_RULES.md).

## Design

### The tier

`vision` is a domain tier beside `language`: a library, an umbrella header, a test binary per
module and the C library `sushiai_vision_c`.

| Module of `modules/vision/` | Holds |
| --- | --- |
| `blocks` | The blocks of the YOLO family built from `nn` layers (`Conv`, `Bottleneck`, `C3k`, `C3`, `C3k2`, `C2f`, `SPPF`, `Attention`, `PSABlock`, `C2PSA`, `Focus`), the heads `DetectHead`, `SegmentHead` and the decoupled head, and the Vision Transformer and ConvNeXt blocks of phase 6 |
| `detect` | The host side of detection over plain arrays, in four parts: the root (IoU, suppression, weighted box fusion, top-k, average precision), `anchor/`, `free/` and `yolox/` |
| `segment` | The host side of semantic segmentation: the mask painted from polygon outlines, the confusion matrix and the three numbers read from it |
| `training` | The detection training whose loss the graph cannot state as one expression: the loss root that hands a host-computed delta to autograd, the anchor objective and its two-pass step, the anchor-free objective and its step, and the pixel cross-entropy, dice and focal Tversky objectives. It holds no epoch loop: the programs drive its steps ([TRAINING_ENGINE](../TRAINING_ENGINE/README.md) phase 15) |
| `inference` | `ImagePreprocessor`, `HostReadback`, the three detection decoders with their registry, `DetectionSession` and test-time augmentation |
| `registration` | The functions that fill the node, dataset, objective and task registries with vision rows |
| `c_api` | The C interface over `DetectionSession`, with no SYCL, SushiBLAS or STL type in its header; its options state the precision, and a change of their size raises `SUSHIAI_VISION_ABI_VERSION` |

`datasets`, `codecs` and `imaging` belong to DATASETS; `importers` and `exporters` belong to
MODEL_IMPORT.

### The families

| Family | Models | Unit |
| --- | --- | --- |
| Anchor boxes | YOLOv3-tiny, YOLOv3, YOLOv4-tiny, YOLOv4, YOLOv5 (release 7.0), YOLOv7-tiny, YOLOv7 | `detect/anchor`, the `anchor` objective, the `anchor_detection` task, `AnchorTrainingStep` with its deltas computed on the host |
| Anchor-free | YOLOv8, YOLO11, YOLO26 | `detect/free`, a loss graph on the device; the host computes the assignment only and writes it as leaves |
| YOLOX | YOLOX | `detect/yolox` and the decoupled head ([MODEL_IMPORT](../MODEL_IMPORT/README.md) phase 6); trained by the `yolox` objective of phase 10 |
| Segmentation | A backbone with `SegmentHead` | `segment`, `pixel_cross_entropy`, `dice` and `focal_tversky` ([DATASETS](../DATASETS/README.md) phase 7) |

### Phases 6 to 9

[BACKBONES_AND_QUALITY.md](BACKBONES_AND_QUALITY.md) holds the interfaces: `PatchEmbed`,
`RotaryEmbedding2D`, `ViTBlock`, `ConvNeXtBlock` and `SqueezeExcite` for phase 6; the IoU wiring of
`varifocal`, `MAL`, `STAL` and `ProgLoss` for phase 7; `FocalTverskyObjective` for phase
8; `WeightedBoxFusion` and the evaluators over several views for phase 9. Each depends on a phase
of another topic, in this order:

| Phase | Needs first |
| --- | --- |
| 6 | ADAPTATION phases 4 and 5 (`RMSNorm`, `LayerScale`, `DropPath`, `GatedFeedForward`, `RotaryTurn`) |
| 7 | ADAPTATION phases 8 and 9 (`varifocal`, `ScheduledSumObjective`) |
| 8 | Nothing; it sits beside `dice` |
| 9 | Nothing for `WeightedBoxFusion`; the evaluators need one compiled `EvaluationStep` per scale |

### Phase 10

A `yolox` objective trains what the `yolox_detection` task describes. `anchor_free` cannot: it
refuses that task, has no objectness term and assigns by task alignment.

- **One two-pass step.** `TwoPassDetectionStep` (`training`) runs forward to the ports, host
  assignment, the rest, the loss terms and the update. It knows only the
  `HostAssignment` interface: the ports to read, the leaves to write, `check`, `assign` and
  `write_leaf`. `FreeHostAssignment` and `YoloxHostAssignment` implement it.
- **Shared units.** `Assignment` and the level rows move to `detect` and both assigners fill
  `Assignment`; the level and stride
  derivation moves from the YOLOX decoder to `detect/yolox`; the box intersection and union graph
  moves out of the anchor-free loss.
- **New units.** `SimOTAAssigner` and its target leaves over plain arrays in `detect/yolox`, on the
  boxes of `decode_yolox`; the loss, `YoloxObjective`, its run and validation form; one
  `ObjectiveEntry` and one `RunEntry`.
- **SimOTA.** A candidate lies inside a truth box or within `center_radius` (2.5) strides of its
  centre. Its cost is the class cross entropy of `sqrt(class * objectness)` plus `iou_weight` (3.0)
  times `-log(IoU)`, with a large penalty when it is not in both. A truth takes as many candidates
  as the sum of its `candidate_topk` (10) best IoUs, at least 1; a contested one goes to the
  cheaper truth.
- **Loss.** `box_gain` (5.0) times `1 - IoU^2`, objectness cross entropy over every anchor, class
  cross entropy against one-hot times the match's IoU, and in the last `l1_epochs` (15) an L1 on the
  raw box outputs, each divided by the foreground count.
- **Keys.** The SimOTA settings are an optional `task.assignment`, where the two sibling families
  hold theirs (model format 3; version 2 files read unchanged). `box_gain` and `l1_epochs` belong to
  the objective section.
- **Public names.** `TwoPassDetectionStep` replaces `FreeTrainingStep`, and `Assignment`,
  `LevelPlacement`, `join_level` and `split_level` move from `detect/free` to `detect`, none
  behind a wrapper: a wrapper would keep two names for one unit.
  The changelog line marks the change breaking.
- **Another class count.** A `weights` load refuses any tensor of another shape, so phase 10
  fine-tunes at the checkpoint's class count. [ADAPTATION](../ADAPTATION/README.md) phase 16 loads
  it into a model of more classes.

### Phase 11

[TRAINING_RULES.md](TRAINING_RULES.md) states the shape-ratio matching and loss of YOLOv5, the YOLOX
cells and decoding, SimOTA and the YOLOX loss, with the paper each rule comes from and who may read
what while writing them. No interface changes.

### Phase 12

The host stage of an anchor-free step copies every port to the host and every leaf back, about
180 MB for YOLOv8n at batch 16 and 640 pixels, and ranks the anchors in between. The assignment
runs in kernels instead, where the ports already are.

- **One interface above both.** `TwoPassDetectionStep` drives a `TargetAssignment`: the ports, the
  leaves, `check`, `bind` to the tensors of the step, and `assign`. Where the assignment runs is the
  adapter's matter. A `HostAssignment` reaches it through a private adapter that holds the two
  copies, so `YoloxHostAssignment` is unchanged.
- **Kernels.** `device_kernels` holds them, since they are a detection head's own arithmetic. They
  choose the anchors `TaskAlignedAssigner` chooses, ties included, and one recording serves every
  batch.
- **The host classes stay.** `FreeHostAssignment` is the reference the kernels are tested against.
- **The loss in one node a level.** The box, distribution and class terms of a level were some sixty
  nodes, each with a tensor as large as the ports. `K_FREE_BOX_LOSS` folds the anchors of a level once
  into the box and the distribution sum, and `K_LOGISTIC_LOSS` folds the class logits. Each has one
  gradient node. The graph keeps the weights and the normaliser, so the three published terms are the
  sums they were.
- **Suppressing what the floor lets through.** Suppression read a table of every class of 8400 anchors
  and dropped most of them. It now reads `LabelledBoxes`, the rows above the floor with one class each.
- **An end-to-end head infers from one copy.** The one-to-many copy of yolo26 exists to train the
  features, yet a report ran both copies, read the one-to-many one and suppressed its rows. An
  inference trace now asks nodes to leave out what only training reads, and the decoder takes the
  best rows of the one-to-one copy, as ultralytics does. The ports of the row stay declared, so a model
  file and its training trace are what they were.

### Phase 13

A report of YOLOv4 at 608 pixels spent 4.9 ms of its 21 ms decoding 22743 anchors of 80 classes on the
host, after copying all of them. The step decodes them instead.

- **A hook of the trace.** `Train::OutputStage` traces nodes behind the model and names what the step
  publishes. `train` knows no detection, and a model file and its training trace are what they were.
- **One family, two halves.** Each `DetectionDecoder` makes its own stage and reads what it published,
  so a new family adds a decoder and edits no caller.
- **Three kernels.** `K_FREE_BOX_DECODE` turns bin logits into boxes, `K_ANCHOR_DECODE` one anchor slot
  into boxes, scores and the best score, `K_TOP_ROWS` picks the best anchors of an image. Each is a
  gradient barrier. They compute in float32 under `fp16` too.
- **Suppression stays on the host.** It reads the few rows above the floor, and its greedy order is
  serial.

### Set aside

| Feature | Why it is not planned |
| --- | --- |
| Localisation self-distillation across decoder stages (GO-LSD) | Distils between the refinement stages of a DETR-style decoder, and SushiAI has no such decoder |

## Phases

| Id | Phase | State |
| --- | --- | --- |
| 1 | Convolutional networks: the block library and its model-file rows, a rank-4 input, batch normalisation and multi-input layers (PROGRAMME stage 4, cv close work folder in the version history). Done when: a CNN trains on MNIST from a JSON file | built |
| 2 | Anchor detectors: YOLOv3-tiny, v3, v4-tiny, v4, v5 and v7 through one anchor unit and AnchorTrainingStep (PROGRAMME stage 7, darknet yolo work folder in the version history). Done when: each model's forward pass on imported weights equals its reference and YOLOv3-tiny trains from the command line | built |
| 3 | YOLO26 on the anchor-free unit with its one-to-one branch (PROGRAMME stage 6, yolo26 and one to one loss work folders in the version history). Done when: stages a to e of its map pass: body forward, imported-weight parity, loss parity, overfit, full run. Missing: a recorded full run | building |
| 4 | YOLOv8 and YOLO11 on the anchor-free unit, from the command line (ultralytics detectors work folder in the version history). Done when: each trains on coco128 with a falling loss and prints detections and mAP@0.5 through sushiai inference. Missing: a recorded run of each | building |
| 5 | Inference for a host program: ImagePreprocessor, the decoder registry, DetectionSession and the C interface sushiai_vision_c. Done when: a C program detects on a frame through the library with one compile of the step | verified |
| 6 | Transformer and ConvNeXt backbones in vision/blocks: PatchEmbed with register tokens, RotaryEmbedding2D, ViTBlock, ConvNeXtBlock and SqueezeExcite. Done when: each block passes its gradient check and a ViT-Tiny and a ConvNeXt-Tiny overfit one batch from a model file | verified |
| 7 | Detection quality: the IoU quality target of varifocal, the matchability-aware loss, small-target-aware assignment and the ProgLoss schedule between the two heads of YOLO26. Done when: each term passes its gradient check and a small target below the floor still receives a positive match | verified |
| 8 | FocalTverskyObjective beside dice. Done when: it passes its gradient check and equals dice at alpha = beta = 0.5, gamma = 1 | verified |
| 9 | WeightedBoxFusion in vision/detect and the detection and classification evaluators over flipped and scaled views. Done when: fusing one view returns its boxes unchanged and fusing a view with its flip equals the host reference | verified |
| 10 | YOLOX training: a `yolox` objective with SimOTA assignment, on a two-pass step shared with the anchor-free unit. Done when: its loss terms and port gradients equal a YOLOX reference dump on a fixed input, anchor-free runs report the losses they reported before, and a small YOLOX model file halves its loss on one batch | verified |
| 11 | The shape-ratio assignment and loss of YOLOv5 and the five YOLOX units written anew from the rules of [TRAINING_RULES.md](TRAINING_RULES.md), by an author who has read neither Ultralytics, YOLOX nor the units they replace. Done when: the central difference of the loss equals the delta, the YOLOX terms and gradients equal the reference dump of phase 10, and the comparison of the page leaves no run to write again | verified |
| 12 | The anchor-free assignment in kernels, behind a `TargetAssignment` the two-pass step drives. Done when: its leaves equal those of `FreeHostAssignment` on the device, and the host stages of a YOLOv8n step at batch 16 and 640 pixels take under 77 ms | verified |
| 13 | The boxes of every detection family decoded in the step, behind an `OutputStage` the decoder makes. Done when: yolov8n, yolo26n, yolov4 and yolov4-tiny report the mAP50 they reported from the host decode, and the decode of a YOLOv4 batch of one at 608 pixels takes under 1 ms on the host | verified |

## Open questions

- **Instance segmentation and pose estimation.** No phase holds either; whether they enter the
  roadmap is the owner's decision. [DATASETS](../DATASETS/README.md) already keeps the polygon
  labels, so instance segmentation adds a task and a head, not a reader.
