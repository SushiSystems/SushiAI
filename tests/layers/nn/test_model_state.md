# tests/layers/nn/test_model_state.cpp


Suites: `Small_ModelState`, `Medium_ModelState`, `Medium_ModelStateDeathTest`.

`NN::ModelState` lists a model's parameters and buffers in walk order, finds them by name or by
identity, refuses two entries with one name, stops on an entry with no identity, and attaches its
storage to a graph and a pool. The cases pin each of those.

The listing, lookup and refusal cases run in `Small_ModelState` on a `HostExecutionBackend`, whose
engine holds the host storage `create` and `from_entries` allocate. The cases that bind storage
to a pool and share it between pools, and the death case, stay in `Medium_ModelState`: the first
two see device memory and a death test starts a child process. `CreateListsBuffersAfterATrainingTrace`
runs small like the other listings and compares the constant starting values with equality.
`HostExecutionBackend` is the in-memory adapter of the engine port, so it is the seam the records
name as the host entry description: no `Detail::describe_parameter` case is added beside it.

## CreateListsParametersInWalkOrder

A traced `Sequential` of Linear, GELU and Linear lists four parameters in order: `0.weight` [8, 6],
`0.bias` [8], `2.weight` [4, 8] and `2.bias` [4].

## CreateListsBuffersAfterATrainingTrace

A `ModelGraph` holding a batch norm named `bn`, traced in training mode, lists `bn.weight` and
`bn.bias` as parameters. It then lists `bn.running_mean`, with constant initial value 0, and
`bn.running_var`, with constant initial value 1, as buffers.

## ListStateEntriesEqualsTheEntriesCreateProduces

A batch-norm `ModelGraph` traced in training mode, listed with `list_state_entries` under the prefix
"net", gives four entries. Their names, shapes, element types, kinds and identities equal, position
by position, those of `ModelState::create` on the same model and prefix. The first is
`net.bn.weight` of shape [3]; the third is the buffer `net.bn.running_mean`.

## AnUntracedModelGivesAnEmptyState

A model that was never traced gives a valid state with no entries.

## APrefixIsJoinedToEveryName

A prefix of "model" passed to `create()` makes the first entry `model.0.weight`.

## TwoEntriesWithOneNameAreRefused

`from_entries` with two entries named "shared" is refused as `InvalidDescription`, and the message
names "shared".

## AnEntryWithNoIdentityIsFatal

`from_entries` with an entry whose identity is 0 stops the process, as the death test expects. The
message contains "'orphan'", the entry's name, and "no identity".

## TensorByNameAndByStateAreTheSameStorage

`tensor()` called with the name and with the identity of one entry returns the same tensor object.

## AnUnknownNameIsRefusedAndNamed

`tensor("missing.weight")` is refused as `InvalidDescription`. The message contains the name and
"4 entries".

## AttachBindsEveryStateLeafToTheStatesStorage

`attach()` records four state leaves on the graph. For each leaf, the pool tensor's data pointer is
the same as the state tensor's.

## AttachRefusesAGraphOfAnotherModel

A graph traced from a second instance of the same architecture is refused by `attach()` as
`Incompatible`.

## TwoPoolsAttachedToOneStateShareStorage

Two pools attached to one state read the same numbers. A value written through a leaf of the first
pool is read back through the second.

## AConvertedStateHoldsTheValuesInTheGraphsTypes

One weight leaf of the graph is set to HALF. `converted_for` gives a state whose tensor of that weight
is HALF and holds the same values, all exact in HALF, and leaves the FLOAT32 tensor of the first state.
