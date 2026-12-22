# Datasets tasks

| ID | Pri | State | Title | Done when | Blocked by | Source | Origin | Opened |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B-59 | P2 | unmeasured | Run `Batch` with roles and `vision/codecs` | both pass, with `test_learning_curve`, `test_determinism` and `test_compile_once` |  | `docs/design/DATASETS/README.md` |  | 2026-10-25 |
| B-63 | P2 | open | Give the imaging functions a status | they return a status, and `fit_sample` reports each error as what it is |  |  |  | 2026-10-19 |
| B-64 | P2 | open | Average on reduction when resizing | `resize_bilinear` does not alias a large image fitted to a small input |  |  |  | 2026-10-19 |
| B-66 | P2 | open | Give the decoders one exception boundary | the four functions of `vision/codecs` share one unit, and `raw_decoder` leaves `decode_image.cpp` |  |  |  | 2026-10-19 |
| B-67 | P2 | open | Test a 16-bit PNG without a `gAMA` chunk | the case exists |  |  |  | 2026-10-19 |
| B-68 | P2 | open | Let a collator say it reads no mask | a collator that reads no mask stops a mask being decoded |  |  |  | 2026-10-19 |
| B-72 | P2 | open | Test the cluster loop and the trainer run from a start other than zero | a test starts the cluster loop and the `Trainer` fallback run past epoch 0 and past batch 0, as `test_epoch_loop.cpp` does |  |  |  | 2026-10-25 |
| B-76 | P2 | open | Let an objective name its metrics before it measures | a sum of two terms computes mean IoU once |  |  |  | 2026-10-19 |
| B-78 | P2 | open | Upsample bilinearly in the graph | a head can have boundaries finer than its scale (G7 of the graph capabilities plan) |  |  |  | 2026-10-19 |
| B-79 | P2 | open | Take several polygons per object in a label | an outline of more than one part loads |  |  |  | 2026-10-19 |
| B-80 | P2 | open | Give the `default` pipeline keys for its probabilities, gains and mosaic epochs | each is a key |  |  |  | 2026-10-19 |
| B-185 | P2 | open | Train and import models whose input is not square | The training, mask and validation pipelines, the default row and the Ultralytics import take any height and width; their tests pass |  | `docs/design/DATASETS/NON_SQUARE_INPUTS.md` |  | 2026-11-16 |
| B-254 | P2 | open | A distributed replica never states the run length, so closing epochs do not apply | A replica run shuts close_mosaic and close_epochs stages in the same epochs as a single run |  | `applications/programs/source/training_replica_model.cpp` |  | 2026-12-22 |
| B-255 | P2 | open | Train at multiple input sizes through a step compiled per size | A run draws its input size per batch from a stated range and trains one set of weights at every size |  | `docs/design/DATASETS/AUGMENTATION.md` |  | 2026-12-22 |
| B-256 | P3 | open | An audit opens no file of a mixture dataset | sushiai audit names the file faults of every source of a mixture |  | `modules/core/data/source/mixture_dataset.cpp` |  | 2026-12-22 |
| B-257 | P3 | open | Detection runs refuse sample_weight and soft_labels | A detection run scales each image's loss by its sample weight |  | `applications/programs/source/detection_run.cpp` |  | 2026-12-22 |
| B-258 | P3 | open | The reference augmentation sequence is stated in imaging and again in datasets | One unit states the order of the reference stages, and TrainingPipeline and the preset both take it from there |  | `modules/vision/datasets/source/preset_recipe.cpp` |  | 2026-12-22 |
| B-259 | P2 | open | A sample weight file that quotes a file name stops the run | A quoted name in a weight file matches its sample, with a test, through the same record reader the csv reader uses |  | `modules/vision/datasets/source/sample_weights.cpp` |  | 2026-12-22 |
| B-260 | P2 | open | augmix and mixup refuse an unfit sample at the first batch, not when the run starts | augmix in a detection or segmentation pipeline and mixup in a segmentation pipeline are refused before the first batch, with a test |  | `modules/vision/imaging/source/augmix_transform.cpp` |  | 2026-12-22 |
