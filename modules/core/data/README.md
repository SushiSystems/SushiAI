# data

## Owns

The training data as a model reads it. `Dataset` is the interface of a dataset: it reports its
batch size, the shape and the element type of one input sample, its batch count and the
roles of its targets, and `read` fills a `Batch` the caller holds with the batch at an index, or returns why it could not. A `Batch` holds the inputs and one `BatchTarget` per role, in the order of
`Dataset::targets()`. An `InputDescription` states the per-sample shape and the element type
of the input, and a `TargetDescription` states the same two for a role and, for a role that
holds indices, how many classes they span. The module names no task: a
role is a string and a tensor, and `roles.hpp` holds the role names more than one module reads.
`SyntheticClassification` and `Rings` are the two synthetic datasets, built by
`SyntheticClassification::make` and `Rings::make`; both publish `labels`, one int32 class index
per sample. `SyntheticClassification::make` takes an `ExecutionBackend&`, because it records and
runs a fill; `Rings::make` fills on the host and takes a `SushiBLAS::Engine&`.
`MaterialisedDataset` holds batches that are already resident on the device.
`DatasetRegistry` maps a configured type name to a factory. `EpochAware` is the interface of a
dataset whose batches depend on the epoch, `EpochPermutation` is the order of one epoch, and
`ThreadedLoader` reads the batches of another dataset ahead on its own threads.

## Depends on

The module declares `config`, `dtype`, `failure` and `shape` as public dependencies and
`allocation`, `execution`, `hash` and `seam` as private ones.

## Public entry points

Each header is named by its include path under `include/`.

| Header | Declares |
| --- | --- |
| `SushiAI/data/batch_allocator.hpp` | `BatchAllocator`, `EngineBatchAllocator`, `InMemoryBatchAllocator` |
| `SushiAI/data/dataset_audit.hpp` | `AuditFaultKind`, `describe_fault_kind`, `AuditFault`, `ClassCounts`, `FileDigest`, `FileAudit`, `DatasetAudit`, `AuditOptions`, `audit_dataset`, `find_shared_files` |
| `SushiAI/data/dataset.hpp` | `Batch`, `Dataset`, `RowRange`, `check_rows`, `describe_input`, `fill_round_robin_labels`, `copy_class_means`, `SyntheticOptions`, `SyntheticClassification`, `RingsOptions`, `Rings`, `read_rings_options`, `make_rings` |
| `SushiAI/data/dataset_registry.hpp` | `DatasetFactory`, `DatasetFileAuditor`, `DatasetSource`, `DatasetSourceLister`, `DatasetEntry`, `DatasetRegistry`, `register_datasets`, `find_dataset_row`, `make_dataset` |
| `SushiAI/data/epoch.hpp` | `EpochAware`, `begin_epoch` |
| `SushiAI/data/in_memory_dataset.hpp` | `InMemoryDataset`, `InMemoryEpochDataset` |
| `SushiAI/data/in_memory_epoch_aware.hpp` | `InMemoryEpochAware` |
| `SushiAI/data/epoch_permutation.hpp` | `EpochPermutation` |
| `SushiAI/data/input.hpp` | `InputDescription` |
| `SushiAI/data/materialised_dataset.hpp` | `MaterialisedDataset`, `allocate_batch`, `share_batch`, `share_rows`, `prepare_batch` |
| `SushiAI/data/roles.hpp` | `K_ROLE_LABELS`, `K_ROLE_BOXES`, `K_ROLE_CLASSES`, `K_ROLE_VALID`, `K_ROLE_MASK`, `K_ROLE_VALUES`, `K_ROLE_FIT`, `K_ROLE_TYPE_MASK`, `K_ROLE_SOFT_LABELS`, `K_ROLE_SAMPLE_WEIGHT`, `K_ROLE_QUALITY_TARGETS`, `K_ROLE_TEACHER_INPUTS`, `K_ROLE_TEACHER_LOGITS` |
| `SushiAI/data/target.hpp` | `BatchTarget`, `TargetDescription`, `find_target` |
| `SushiAI/data/threaded_loader.hpp` | `ReadExecutor`, `LoaderOptions`, `ThreadedLoader` |
| `SushiAI/data/index_sampler.hpp`, `weighted_sampler.hpp`, `repeated_sampler.hpp` | `SampleSlot`, `IndexSampler`, `WeightedSampler`, `RepeatedSampler` |
| `SushiAI/data/sampler_config.hpp` | `K_SAMPLER_KEY`, `SampleCategories`, `make_sampler` |
| `SushiAI/data/batch_transform.hpp`, `batch_gate.hpp` | `BatchDraw`, `BatchTransform`, `BatchGate` |
| `SushiAI/data/mixup_transform.hpp`, `cutmix_transform.hpp`, `switch_transform.hpp` | `MixUpTransform`, `CutMixTransform`, `SwitchTransform` |
| `SushiAI/data/random_erasing_transform.hpp`, `teacher_view_transform.hpp` | `RandomErasingTransform`, `TeacherViewTransform` |
| `SushiAI/data/transformed_dataset.hpp` | `TransformedDataset` |
| `SushiAI/data/batch_transform_config.hpp`, `dataset_wrappers.hpp` | `K_BATCH_TRANSFORMS_KEY`, `make_batch_transform`, `DatasetWrappers`, `read_wrappers`, `apply_wrappers` |
| `SushiAI/data/mixture_dataset.hpp` | `K_MIXTURE_TYPE`, `MixtureDataset`, `list_mixture_sources`, `make_mixture` |

## Sampling, mixing and mixtures

A sampler maps (epoch, position) to a sample and a copy number, a pure function of the seed, so
threads and replicas agree. `WeightedSampler` uses systematic sampling over the cumulative expected
counts, so a sample's count in an epoch differs from its expectation by less than one.

A `BatchTransform` writes a new batch from a source batch, which lets it sit under the threaded
loader: `TransformedDataset` reads the inner batch and applies the transform, and `apply_wrappers`
puts it beneath the loader. MixUp and CutMix pair row i with row n - 1 - i and publish
"soft_labels" beside int32 "labels". A `BatchGate` sets their probability, first epoch and closing
epochs; the last needs the run's length, which `begin_run` states. An objective that reads none of
"soft_labels" or "sample_weight" refuses data that publishes it.

Random erasing zeroes a box of each chosen image and keeps the targets. `teacher_view` applies its
"student" transform to the batch and keeps the batch it received under the role
"teacher_inputs", which a teacher reads in place of the inputs.

A dataset of type "mixture" draws each batch from one of its "sources" (data sections with "weight"
and "sample_weight"), in proportion to weight times batches to the power "alpha".
`list_mixture_sources` gives each source's section as `make_mixture` builds it.

## Auditing

`audit_dataset` reads every batch of a dataset once. It reports the values that are not finite,
the class indices outside a role's classes, a class that never occurs or is
`AuditOptions::skew_ratio` times rarer than the commonest, the count of every class and, for
`float32` inputs, the mean and deviation along the last axis of a sample. A batch that cannot be
read is one fault and the audit goes on. A target with `is_counted` false, such as a sequence of
token ids, is range-checked and not counted, and `valid_role` names the role whose zeros mark the
slots the audit skips, as a detection collator's "valid" does for "classes".
`TargetDescription::ignored_class`
is the value of an index role that names no class, such as a segmentation collator's void pixel,
and the audit leaves it out.

A `DatasetEntry` may carry a `DatasetFileAuditor`, which looks at the files the dataset's
attributes name before any batch is built and returns their faults and one digest for
each image it could read. A row
built of other datasets carries a `DatasetSourceLister` instead, and `sushiai audit` audits each
section it lists. `find_shared_files` compares the digests of two splits.

## Seams for tests without a device

Each seam keeps the default behaviour; the engine paths allocate and read as before.

- `fill_round_robin_labels` and `copy_class_means` are the host half of `SyntheticClassification`
  and `Rings`: the label of each sample, and the copy of a class mean into a row. The device
  fills the class means and the noise.
- `read_rings_options` reads the keys of a "rings" dataset into `RingsOptions` and rejects an
  unknown key; `make_rings` calls it. `find_dataset_row` looks a type up in a registry and
  returns the refusal that names every type; `make_dataset` calls it. Neither takes an engine.
- `BatchAllocator` is the port `allocate_batch` and `prepare_batch` allocate through. The
  overloads that take an `Engine&` pass an `EngineBatchAllocator`. `InMemoryBatchAllocator`
  describes each tensor and gives it no `Storage`, so it shows the layout of a batch and no
  element, and a batch it made is never held alone by `prepare_batch`.
- `InMemoryDataset` serves batches built in memory, records the indices it reads in a journal and
  can be told to fail one index; `InMemoryEpochDataset` is also an `EpochAware` and tells its
  batch maker the epoch last begun.
- `LoaderOptions::executor` names where a `ThreadedLoader` reads. `OwnThreads`, the default,
  starts `workers` threads. `CallingThread` starts none: a batch is read on the thread that
  queues it, `workers` is only checked, and `prefetch` still bounds the reads ahead.

## The input a dataset states

A dataset describes its input with two queries. `sample_shape()` returns the shape of one
sample and `sample_dtype()` returns its element type. `sample_dtype()` returns `Float32`
unless a dataset overrides it: `MaterialisedDataset` returns the type it was built with and
`Language::Datasets::TokenDataset` returns `Int32`. `describe_input(dataset)` returns both as
an `InputDescription`, which has the fields `sample_shape` and `dtype` of a
`TargetDescription`.

`allocate_batch` and `prepare_batch` take an `InputDescription` and allocate the input tensor
in the type it names. `MaterialisedDataset` takes one in its constructor. No overload of the
three takes a bare `Shape`.

## Reading a batch

`Status Dataset::read(std::size_t index, Batch& batch) const` is the one way to a batch. The
caller owns `batch` and passes the same one on every call of a loop.

| Dataset | What `read` does | Cost per call |
| --- | --- | --- |
| Holds its batches: `SyntheticClassification`, `Rings`, `MaterialisedDataset` | `share_batch` copies the tensor handles of the held batch into `batch` | One reference count per tensor and one role name per target; no element is copied, and nothing is allocated once `batch` has held a batch of the dataset |
| Builds its batches: `Vision::Datasets::ReaderDataset`, `Language::Datasets::TokenDataset` | `prepare_batch` keeps or allocates the tensors, then the dataset writes them | The tensors are allocated on the first call and written in place after it |
| Reads another dataset ahead: `ThreadedLoader` | Exchanges `batch` with a batch one of its threads filled | No element is copied; the wait for a batch that is not ready yet |

`Status Dataset::read_rows(std::size_t index, RowRange rows, Batch& batch) const` reads rows
`[rows.first, rows.first + rows.count)` of batch `index`; `batch` then holds those rows and no
other, with inputs and targets of `rows.count` rows on axis 0. Each row holds the bytes `read`
gives at its position, and `read` is `read_rows` over the whole batch. `check_rows(dataset, index,
rows)` returns `InvalidDescription`, naming the index, the range and the batch size, unless
`index` is a batch of the dataset and `rows` a non-empty range inside its batch size; every
implementer returns its refusal first.

| Dataset | What `read_rows` does | Cost per call |
| --- | --- | --- |
| Holds its batches: `SyntheticClassification`, `Rings`, `MaterialisedDataset` | `share_rows` slices every tensor of the held batch on axis 0 | A view per tensor; no element is copied |
| Builds its batches: `Vision::Datasets::ReaderDataset`, `Vision::Datasets::TableDataset`, `Language::Datasets::TokenDataset` | `prepare_batch` for `rows.count` rows, then the dataset writes only those rows | Opens and decodes `rows.count` samples; a sample outside the range is not touched |
| `Language::Datasets::PromptDataset` | Checks the range, then reads its one row | The cost of `read` |
| `ThreadedLoader` | Reads the range from the inner dataset on the caller's thread | The inner dataset's cost; what was read ahead is kept and not used |

A `SushiBLAS::Tensor` is a shape and a counted pointer to its `Storage`, so copying one shares
the elements. After a read from a dataset that holds its batches, `batch` and the dataset
reference the same storage: the caller reads it and does not write it.

`batch` may hold anything on entry. `prepare_batch` writes in place only tensors that have the
dataset's layout, which includes the element type of the input, start at offset 0 of their storage and are the storage's single reference.
Any other batch is replaced by a new allocation. A batch that shares storage with a dataset is
therefore never overwritten, and a caller that copied a tensor of the previous batch keeps its
elements. After a failed read the contents of `batch` are unspecified; it can be passed to the
next read.

An index at or past `batch_count()` is a broken precondition and stops the process through
`SA_FATAL_IF` in every implementer. The other failures are statuses.

`read` is `const` and no implementer in this repository changes state in it, so several threads
may call `read` on one dataset at once, each with its own `Batch`. Two threads must not read
into the same `Batch`. `ThreadedLoader` is the exception: one thread reads it. A dataset that
builds its batches allocates through the engine on the first read into a `Batch`, which any
thread may do; the section "The loader on threads" has the evidence.

## The epoch of a read

`read` takes no epoch. A dataset whose batches depend on the epoch implements `EpochAware`:
`begin_epoch(epoch)`, with epochs counted from 0, makes every read that follows return a batch
of that epoch. The method is `const` because a training loop holds a `const Dataset&`; an
implementer keeps the epoch in a member it may write, and the caller makes sure no read is
running on another thread during the call. `Data::begin_epoch(dataset, epoch)` calls it on a
dataset that implements the interface and does nothing for one that does not, so a loop calls
it once at the top of every epoch without knowing the dataset.

A negative epoch is a broken precondition and stops the process.

## The order of an epoch

`EpochPermutation(seed, epoch, count)` is a permutation of `[0, count)`: `at(position)` returns
the sample read at that position, and every sample comes up once. It is a function of the three
arguments alone. It stores no table, so building one costs four hashes, `at` allocates nothing,
and threads may call `at` at once.

`at` runs a balanced Feistel network of four rounds over the smallest `2^(2h)` that is at least
`count`, then repeats it while the result is `count` or more. The network is a bijection on
`[0, 2^(2h))`, so walking its cycle from a position below `count` returns to a value below
`count`, and the map is a bijection on `[0, count)`. `2^(2h)` is below `4 * count`, so the walk
takes fewer than four steps on average. The round function is the SplitMix64 finaliser of the
right half plus the round key. The round keys are that finaliser of
`base + (round + 1) * 0x9E3779B97F4A7C15`, with `base` the finaliser of the seed xored with the
finaliser of `epoch + 0x9E3779B97F4A7C15`. Every step is 64-bit integer arithmetic, so a seed
gives the same order on every platform.

The orders are not drawn uniformly from all `count!` permutations; no generator with a 64-bit
seed can do that for a `count` above 20.

`Vision::Imaging::Random` holds the same finaliser. `failure`, `dtype`, `shape`, `seam`,
`allocation` cannot include a domain module, so
the constants are written in both.

## The loader on threads

`ThreadedLoader::make(inner, options)` takes a dataset and returns a `Data::Dataset` that
reads the batches of `inner` ahead, on its own threads, and hands them over in index order.

| `LoaderOptions` field | Default | Meaning |
| --- | --- | --- |
| `workers` | `2` | Threads that call `inner.read`; at least 1 |
| `prefetch` | `2` | Batches read ahead of the caller and held; at least 1 |
| `executor` | `OwnThreads` | `CallingThread` reads on the thread that queues a batch and starts no thread |

The loader owns `prefetch` slots, each a `Batch` with a state: idle, queued, running or ready.
A worker sleeps on a condition variable until a slot is queued, takes the queued slot of the
lowest index, reads that index into the slot's batch with the mutex released, marks the slot
ready and wakes the caller. No thread polls.

`read_rows(index, rows, batch)` does not use the slots: it calls `inner.read_rows` on the
caller's thread and leaves what was read ahead as it is.

`read(index, batch)` waits for the slot of `index`, exchanges the slot's batch with `batch` and
queues the next index that no slot holds into that slot. The exchange copies no element. The
batch the caller hands in becomes the batch a worker fills next, so after the first `prefetch`
reads the loader recycles the caller's own batches, and `Data::prepare_batch` in the inner
dataset finds their tensors and allocates nothing. The loader holds `prefetch` batches and the
caller one.

| Behaviour | Rule |
| --- | --- |
| Back-pressure | A worker starts index `j` only when a slot holds it, and the slots hold at most the `prefetch` indices after the last one the caller asked for |
| Start | Nothing is read until the first `read` or `begin_epoch` |
| End of an epoch | No slot is queued past `batch_count() - 1`; the loader idles until `begin_epoch` or a read of index 0 |
| An index out of order | The loader drops what was read ahead, waits for the reads that are running and queues from that index. The dropped work is lost |
| A failed read | Its status is returned by the `read` of that index and by no other. The workers go on; every other index stays readable |
| `begin_epoch` | Drops what was read ahead, waits for the running reads, calls `Data::begin_epoch` on the inner dataset with no read running, then queues from index 0 |
| Shutdown | The destructor sets a flag, wakes every worker and joins. A read that is running finishes first; it cannot be interrupted |
| Exceptions | What `inner.read` throws becomes the status of that index through `Detail::guard` |

One thread at a time calls `read` and `begin_epoch`. `make` returns `InvalidDescription` for a
null dataset or an option below 1, and the status of a thread that could not be started; the
threads already started are joined.

**What a worker may allocate and write.** A worker calls `inner.read`, which for a dataset that
builds its batches calls `prepare_batch` and so `allocate_tensor`, then writes the elements
through the tensor's host pointer. Both are safe from any thread:

- `allocate_tensor` (`modules/core/allocation/source/allocation.cpp`) builds a `SushiBLAS::Storage`
  with `TensorAccess::Host`, which is `Residency::Host`, pinned host USM, and reads
  `Engine::layout()`. It touches no recorder and no
  graph of the engine.
- `Storage` calls `Runtime::buffer` (sushiblas:
  `modules/data/tensor/include/SushiBLAS/tensor/storage.hpp`).
- `Memory::USMAllocator` states "Every method may be called from any thread at any time"
  (sushiruntime: `modules/platform/memory/include/SushiRuntime/memory/usm_allocator.hpp`). Its
  `allocate` calls `sycl::aligned_alloc_host` and records the address in a `USMRegistry`
  under a `std::mutex` (`usm_registry.hpp`).
- The reference count of a `Storage` is a `std::atomic` (sushiruntime:
  `modules/foundation/core/include/SushiRuntime/core/ref_counted.hpp`).
- Pinned host USM is host memory, so a worker writes it as it writes any buffer.

So the loader keeps no host staging buffer and adds no copy. This was read in the sources of
the two sibling checkouts, not run: no test here calls `allocate_tensor` from two threads.

`record_and_run` records on tasks of its own from the `ExecutionBackend` it is given, but it leases
scratch from the engine's pool and draws from the engine's random stream, and this section did not
check either for concurrent use.
A dataset whose `read` calls `record_and_run` is therefore not claimed safe behind a loader; no
dataset of this repository records in `read`.

A batch of 16 float32 images of 640 by 640 by 3 is 79 MB of pinned host USM, so `prefetch` 4 holds
about 315 MB beside the caller's batch.
