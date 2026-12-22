# Datasets tasks

| ID | Pri | State | Title | Done when | Blocked by | Source | Origin | Opened |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B-254 | P1 | open | A distributed replica never states the run length, so closing epochs do not apply | A replica run shuts close_mosaic and close_epochs stages in the same epochs as a single run |  | `applications/programs/source/training_replica_model.cpp` |  | 2026-12-22 |
| B-259 | P2 | open | A sample weight file that quotes a file name stops the run | A quoted name in a weight file matches its sample, with a test, through the same record reader the csv reader uses |  | `modules/vision/datasets/source/sample_weights.cpp` |  | 2026-12-22 |
