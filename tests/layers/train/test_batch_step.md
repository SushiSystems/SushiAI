# tests/layers/train/test_batch_step.cpp


Suites: `Small_BatchStep`.

Tests the shape of `Train::BatchStep` of `batch_step.hpp`. Five static assertions hold that the
interface is abstract, has a virtual destructor, is a base of `Train::TrainingStep` and of
`Train::MicroBatchStep`, and that both of those are final. What each member does is tested where
it is implemented: `tests/layers/train/test_training_step.cpp` and
`tests/layers/train/test_micro_batch_step.cpp`.

## TheInterfaceHoldsNoData

`sizeof(Train::BatchStep)` equals the size of one pointer, which is the table pointer of a type
with virtual members and no field.
