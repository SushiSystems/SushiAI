# tests/vision/datasets/test_reader_dataset

The test sources of `ReaderDataset` kept in this folder.

| File | Tests |
| --- | --- |
| `test_batches.cpp` | Tests the dataset that builds each batch of a sample list when it is asked for. |
| `test_worker_determinism.cpp` | Tests that a drawn section gives the same batches under one and four loader workers. |
