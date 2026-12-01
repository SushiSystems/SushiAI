# Model import

| ID | Pri | State | Title | Done when | Blocked by | Source | Origin | Opened |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B-51 | P2 | unmeasured | Run the writers and the task section | `write_json`, `write_model`, `AnchorTask` and their tests pass in a recorded run |  | `docs/design/MODEL_IMPORT/README.md` |  | 2026-10-25 |
| B-54 | P2 | open | Let the `idx` reader row name its two files, and a row set the letterbox | both rows exist |  |  |  | 2026-10-19 |
| B-55 | P2 | open | Add subdivisions and options per head | the training file takes `subdivisions`, and each head of the anchor objective takes its own options |  | `docs/design/MODEL_IMPORT/README.md` |  | 2026-10-25 |
| B-58 | P2 | open | Read the imported files in the parity suites | the forward and training parity suites load the `model.json` and `weights.sushi` the import wrote, not the `.cfg` |  |  |  | 2026-10-25 |
| B-139 | P2 | open | Give the tests one scratch directory | the private `ScratchDirectory` classes of `test_imported_model_writer.cpp`, `language/datasets/datasets_test_support.hpp` and… |  |  |  | 2026-10-25 |
| B-186 | P2 | open | Give the importers' row helpers one home and each importer its own namespace | make_attributes, pair_value and append_row are defined once, and Darknet, ONNX and Ultralytics internals sit in their own Detail namespace like Caffe |  | `modules/vision/importers/source/caffe_operator_table.cpp` |  | 2026-11-17 |
| B-194 | P3 | open | Let sushiai inference write its output tensors for an outside comparison | check_exported_files.py compares an exported model's outside run with the tensors of sushiai inference instead of an expected JSON file |  | `applications/programs/source/inference.cpp` |  | 2026-11-24 |
| B-195 | P2 | open | Import an ONNX Flatten that the model publishes in the order ONNX gives | silu_resize.onnx, whose output is a Flatten, imports to a model that exports to ONNX and imports back to the same text and bytes |  | `modules/vision/importers/source/onnx_op_flatten.cpp` |  | 2026-11-24 |
| B-213 | P3 | open | sa inference prints detection boxes past the image edge; Ultralytics clips them | a limitation chosen on purpose; the detail file gives the reason |  | `applications/programs/source/domains_vision.cpp` |  | 2026-11-15 |
| B-215 | P3 | open | ZipWriter's zip64 branches have no test | a limitation chosen on purpose; the detail file gives the reason |  | `docs/agent/2026_11_24_MODEL_EXPORT/SPEC.md` |  | 2026-11-24 |
| B-216 | P3 | open | interchange readers and writers terminate on allocation failure | a limitation chosen on purpose; the detail file gives the reason |  | `docs/agent/2026_11_24_MODEL_EXPORT/SPEC.md` |  | 2026-11-24 |
