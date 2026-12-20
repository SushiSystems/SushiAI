# tests/applications/programs/source/test_run_checkpoint_store.cpp


Suites: `Small_RunCheckpointStore`, `Medium_RunCheckpointStore`.

Tests `Apps::RunCheckpointStore`, the `Train::CheckpointStore` the checkpoint policy of a run
writes through. The medium cases prepare the tiny run with `prepare_run` and read the file back
with `IO::load_run_checkpoint`, the reader a resumed run uses.

## RemovingAnAbsentFileSucceeds

`remove` of a path that does not exist returns success. The policy prunes an epoch file a person
may already have deleted.

## ASaveCreatesItsFolderAndWritesTheProgress

A store bound to the prepared run and given the progress of epoch 2 and step 5 saves to
`nested/epoch.sushi` under a folder that does not exist yet. The save succeeds, and the progress
read back from the file is epoch 2, step 5, batch 0.

## ARemovalDeletesAWrittenFile

A file the store saved exists; after `remove` it does not.
