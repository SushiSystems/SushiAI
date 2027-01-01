# graph

## Owns

The intermediate representation of a computation and the passes that act on it. `Graph` holds
`Value`s and `Node`s, addressed by `ValueID` and `NodeID`, and `GraphBuilder` emits
shape-checked nodes into one. The module also owns the passes over a graph (cast insertion,
static subtree fusion, the dynamic fusion selector, precision policies and im2col
rematerialisation), the memory plan with its `ArenaSet`, and the `TensorPool` that holds the
tensors behind the values. Lowering turns a graph into SushiBLAS tasks through the tables under
`lowering/`, and `CompiledStep` takes an `ExecutionBackend` in `compile()`, records one step on the `StepTasks` the
backend makes, seals them there and replays them, so `compile_count()` is 1 before the first run. A
`StepRecorder` adds work to a compiled step and follows its replays. It records through one
`StepRecording`, which hands out the SushiBLAS task recorder and, on a backend that has one, the
SushiRuntime recorder of the graph; `StepRecording(tasks, nullptr)` holds the task recorder
alone, for a host backend, and its `graph()` stops the process. `StateID` names model state
across graphs, and `Traced` carries a traced value or the failure that stopped the trace. The
module reads the three values of a training file that configure its passes: `precision`, `fusion`
and `rematerialise`.

## Depends on

The module declares `failure`, `dtype`, `shape`, `ops`, `seam`, `execution`, `allocation` and
`config` as a public dependency; `compiled_step.hpp` and `fusion_selector.hpp` include
`execution_backend.hpp`, and the three section headers include `config/value.hpp`. It names
`profile` privately, for the `compile` zones of `compiled_step.cpp`, and SushiProfiler with it;
no header of the module includes either. `hash` is private too, for the splitmix64 finaliser.

## Public entry points

Each header is named by its include path under `include/`.

| Header | Declares |
| --- | --- |
| `SushiAI/graph/arena.hpp` | `ArenaSet` |
| `SushiAI/graph/batch_norm_fusion.hpp` | `fuse_batch_norms` |
| `SushiAI/graph/builder.hpp` | `ConvGeometry`, `output_extent`, `SpatialExtents`, `PoolResult`, `BatchNormResult`, `BatchNormFold`, `BatchNormGrads`, `LayerNormResult`, `LayerNormGrads`, `DropoutResult`, `K_DROPOUT_RATE_SLOT`, `dropout_seed`, `BroadcastSide`, `broadcast_side`, `GraphBuilder` |
| `SushiAI/graph/cast_insertion.hpp` | `CastOptions`, `InsertedCast`, `CastReport`, `insert_casts`, `DTypeMismatch`, `find_dtype_mismatches`, `describe` |
| `SushiAI/graph/compiled_step.hpp` | `CompiledStep`, with its `compile` and `run`, and `check_compilable` |
| `SushiAI/graph/convolution_fusion.hpp` | `fuse_convolutions` |
| `SushiAI/graph/dropout_mask.hpp` | `splitmix64_at`, `dropout_site_seed` |
| `SushiAI/graph/anchor_slot.hpp` | `AnchorCoding`, `AnchorSlot`, `AnchorDetections`, `anchor_slot_attributes`, `read_anchor_slot` |
| `SushiAI/graph/fake_quant_grid.hpp` | `QuantAxis`, `FakeQuantGrid`, `fake_quant_attributes`, `read_fake_quant_grid` |
| `SushiAI/graph/fusion.hpp` | `FusedForm`, `fused_form_name`, `fused_form_from_name`, `fused_form_op`, `fused_form_of`, `FusionDecline`, `FusionOptions`, `FusedSubtree`, `DeclinedFusion`, `FusionReport`, `fuse` |
| `SushiAI/graph/fusion_section.hpp` | `K_FUSION_SECTION`, `FusionSection`, with its `options`, `read_fusion_section` |
| `SushiAI/graph/fusion_selector.hpp` | `FusionQuery`, `FusionChoice`, `FusionSelector`, `DeviceFusionSelector`, with `for_backend(const ExecutionBackend&)`, `FusionSelection` |
| `SushiAI/graph/host_evaluator.hpp` | `HostEvaluator`, `host_evaluates` |
| `SushiAI/graph/ir.hpp` | `ValueID`, `NodeID`, `Lifetime`, `lifetime_name`, `is_persistent`, `Attributes`, `TensorLayout`, `Value`, `Node`, `Graph` |
| `SushiAI/graph/lowering.hpp` | `Lowering`, with its `record` |
| `SushiAI/graph/node_range.hpp` | `NodeRange`, `check_node_range` |
| `SushiAI/graph/memory_plan.hpp` | `ArenaID`, `K_NO_ARENA`, `Arena`, `Placement`, `PlanOptions`, `MemoryPlan` |
| `SushiAI/graph/norm_folding.hpp` | `NormFold`, `fold_batch_norms` |
| `SushiAI/graph/precision.hpp` | `PrecisionQuery`, `PrecisionChoice`, `PrecisionPolicy`, `UniformPrecisionPolicy`, `MixedPrecisionPolicy`, `narrows_under_mixed_precision` |
| `SushiAI/graph/inference_precision.hpp` | `InferencePrecisionPolicy`, `narrows_for_inference` |
| `SushiAI/graph/parameter_narrowing.hpp` | `narrow_parameters` |
| `SushiAI/graph/precision_section.hpp` | `K_PRECISION_SECTION`, `K_FP32_PRECISION`, `K_FP16_PRECISION`, `PrecisionSection`, `read_precision_section`, `precision_name`, `make_precision_policy` |
| `SushiAI/graph/in_memory_precision_policy.hpp` | `InMemoryPrecisionPolicy` |
| `SushiAI/graph/rematerialise.hpp` | `rematerialise_im2col` |
| `SushiAI/graph/rematerialise_section.hpp` | `K_REMATERIALISE_SECTION`, `K_REMATERIALISE_IM2COL`, `K_REMATERIALISE_OFF`, `read_rematerialise_section` |
| `SushiAI/graph/replay_prelude.hpp` | `ReplayPrelude` |
| `SushiAI/graph/state_id.hpp` | `StateID`, `K_NO_STATE`, `StateIdentity` |
| `SushiAI/graph/step_recorder.hpp` | `StepRecorder`, `StepRecorderList` |
| `SushiAI/graph/buffer_update_recorder.hpp` | `BufferUpdateSlot`, `BufferUpdateRecorder` |
| `SushiAI/graph/in_memory_step_recorder.hpp` | `InMemoryStepRecorder` |
| `SushiAI/graph/in_memory_descent_recorder.hpp` | `InMemoryDescentRecorder` |
| `SushiAI/graph/run_counter.hpp` | `RunCounter` |
| `SushiAI/graph/step_recording.hpp` | `StepRecording` |
| `SushiAI/graph/tensor_pool.hpp` | `TensorPool` |
| `SushiAI/graph/tensor_source.hpp` | `TensorSource`, `InMemoryTensorSource` |
| `SushiAI/graph/traced.hpp` | `Traced` |
| `SushiAI/graph/lowering/activation.hpp` | `K_ACTIVATION_LOWERINGS` |
| `SushiAI/graph/lowering/all.hpp` | `K_LOWERINGS` |
| `SushiAI/graph/lowering/broadcast.hpp` | `K_BROADCAST_LOWERINGS` |
| `SushiAI/graph/lowering/context.hpp` | `LoweringContext` |
| `SushiAI/graph/lowering/convolution.hpp` | `K_CONVOLUTION_LOWERINGS` |
| `SushiAI/graph/lowering/detection_loss.hpp` | `K_DETECTION_LOSS_LOWERINGS` |
| `SushiAI/graph/lowering/detection_decode.hpp` | `K_DETECTION_DECODE_LOWERINGS` |
| `SushiAI/graph/lowering/elementwise.hpp` | `K_ELEMENTWISE_LOWERINGS` |
| `SushiAI/graph/lowering/fused.hpp` | `K_FUSED_LOWERINGS` |
| `SushiAI/graph/lowering/mask.hpp` | `K_MASK_LOWERINGS` |
| `SushiAI/graph/lowering/quantize.hpp` | `lower_fake_quantize`, `K_QUANTIZE_LOWERINGS` |
| `SushiAI/graph/lowering/matmul.hpp` | `K_MATMUL_LOWERINGS` |
| `SushiAI/graph/lowering/loss.hpp` | `K_LOSS_LOWERINGS` |
| `SushiAI/graph/lowering/norm.hpp` | `K_NORM_LOWERINGS` |
| `SushiAI/graph/lowering/random.hpp` | `K_RANDOM_LOWERINGS` |
| `SushiAI/graph/lowering/row_index.hpp` | `K_ROW_INDEX_LOWERINGS` |
| `SushiAI/graph/lowering/rule.hpp` | `LoweringRule`, `LoweringEntry`, `concat_lowerings` |
| `SushiAI/graph/lowering/shape.hpp` | `K_SHAPE_LOWERINGS` |
| `SushiAI/graph/lowering/spatial.hpp` | `K_SPATIAL_LOWERINGS` |
| `SushiAI/graph/lowering/unlowered.hpp` | `K_UNLOWERED` |
| `SushiAI/graph/permuted_copy.hpp` | `PermutedCopy`, `CopyAxis`, `K_COPY_AXES`, `is_axis_permutation`, `inverse_axis_permutation`, `permutation_of`, `plan_permuted_copy` |

## The values of a training file

A training file of version 7 may state `precision`, `fusion` and `rematerialise`.
`Config::parse_train` carries each as the file states it, and the three readers here turn it
into what a pass takes. Each reads a null value, which is what a file without the key holds, as
the default of its pass.

| Key | Accepts | Reads as |
| --- | --- | --- |
| `precision` | `"fp32"`, `"fp16"`, or an object with `type` and, optionally, `loss_scaling` | A `PrecisionSection`: the low type, unset for `fp32` and `DType::Half` for `fp16`, and the `loss_scaling` member as stated |
| `fusion` | A boolean, or an object with `enabled` and `disabled` | A `FusionSection`: whether the pass runs, and the forms it leaves unmatched |
| `rematerialise` | `"im2col"` or `"off"` | Whether `rematerialise_im2col` runs |

`make_precision_policy` returns a null pointer for a section with no low type and a
`MixedPrecisionPolicy` over the low type otherwise. `precision_name` gives the name a file spells
the section's precision with. The `loss_scaling` member is not read here:
`Optim::read_loss_scaling` reads it, and `modules/core/optim/README.md` says what it accepts.

An entry of `disabled` is a name as `fused_form_name` spells it, `gemm+bias+relu` for one. A name
that is no fused form, `none` included, and a form named twice are each `InvalidDescription`
naming the entry by its index. `FusionSection::options` returns `FusionOptions` whose `disabled`
views the section, so the section outlives the pass that reads them.

A value of another kind, a key an object does not have, and a name this build does not know are
each `InvalidDescription`. `"bf16"` and `"fp8"` are such names, `stochastic_rounding` is such a
key, and `"checkpoint"` is such a value of `rematerialise`.

## Seams for tests without a device

Each seam keeps the default behaviour: a `TensorPool` built over an `Engine` allocates as before.

- `TensorSource` is the port a `TensorPool` draws its standalone tensors from, for a value, for
  ones and for scratch. `TensorPool(TensorSource&)` builds a pool over one. `InMemoryTensorSource`
  describes each tensor and gives it no `Storage`, and keeps the requests it received. Such a pool
  holds no engine: `adopt()` and `flush_constants(backend)` with a queued fill return
  `Unsupported`, and `engine()` stops the process.
- `LoweringContext` has a constructor that takes no recorder and no random stream. It answers
  every query about the node, the pool, the fusion selection and the preludes; `recorder()` and
  `stream()` stop the process.
- `InMemoryStepRecorder(member, journal, tasks)` appends each call it receives to a
  `Journal` shared by several members, which shows the order of the calls across them.
  `StepRecording::detached()` is the recording to give such a recorder, which never reads it.
- `InMemoryDescentRecorder(rate)` records parameter -= rate * gradient as one axpy task per
  pair; `InMemoryLateIncrementRecorder(out, count)` records one late-count task that adds one to
  as many leading elements of `out` as the host tensor `count` holds. Both record real tasks on
  whatever engine the recording belongs to.
- `HostEvaluator(graph)` computes a graph on the host with no engine. `write(leaf, elements)`
  fills a leaf, `run()` evaluates the nodes in insertion order and `read(value)` returns a value's
  elements. Every value is held as double, so the result is the host reference of the graph, not
  the rounding of a device run. It has a rule for 67 operations: ZERO, CONSTANT, CAST to float32
  or float64, ADD, SUB, MUL, DIV, MAXIMUM, SQRT, LOG, POW, SCALE, EXP, LESS_EQUAL, SELECT, GELU, SILU, MISH, RELU, LEAKY_RELU, ABS, SOFTPLUS, MATMUL, BIAS_ADD, SUM_ROWS,
  SCATTER_ADD_ROWS, CAUSAL_MASK, TAKE_ALONG, PUT_ALONG, ARGMAX_ROWS, BROADCAST_ADD, BROADCAST_SUB,
  BROADCAST_MUL, BROADCAST_DIV, SUM_ALONG,
  FAKE_QUANTIZE, FAKE_QUANTIZE_MASK, FAKE_QUANTIZE_STEP, RESHAPE, TRANSPOSE, GATHER_ROWS, SLICE_CHANNELS, CONCAT_CHANNELS, CHANNEL_AFFINE, LOG_SOFTMAX, NLL_LOSS, LAYER_NORM,
  BATCHNORM2D and BATCHNORM2D_BACKWARD, alone, with a SiLU, with a Mish and with a leaky ReLU, BATCHNORM_FOLD, IM2COL, COL2IM, the six CONVOLUTION operations, DEPTHWISE_CONV2D, MAXPOOL2D and UPSAMPLE2D. `run()` returns `Unsupported` for any other operation, and
  `host_evaluates(op)` says beforehand whether it has a rule. The rules live under
  `source/host_evaluation/`, one file per family, in one table in `host_evaluator.cpp`.
- `RunCounter` holds the count of runs of a `CompiledStep` and the rule that a restore comes before
  the first run. `check_node_range` holds the rule of a node range and `check_compilable` the
  refusal of a graph with a dropped refusal. Both are decided on values, without a step.

## Memory plan

`MemoryPlan::build` packs the Activation and the Scratch values into one arena each and decides
which buffers of an arena may share bytes. It returns `Result<MemoryPlan>`: a zero
`PlanOptions::alignment` is `InvalidDescription`. A graph out of topological order, a pinned
value or a scratch request the graph does not hold stops the process, as does
`MemoryPlan::placement` for a value the plan does not cover.

Two Activation buffers share bytes only when every use of one reaches the first write of the
other in the graph. Two branches nothing orders therefore never share, and the runtime can run
them at the same time.

Two Scratch buffers share bytes when the last use of one comes before the first write of the
other in the order of the nodes. SushiRuntime orders two accesses whose byte ranges overlap in
the order they were recorded, and a step records its nodes in graph order, so the plan is
correct; the nodes that share scratch bytes run one after the other. Scratch holds what a
node needs for a short time, such as a column matrix `rematerialise_im2col` recomputes, and
nothing in the graph orders one such buffer after another, so the rule of the Activation class
would give each its own bytes.

A `RESHAPE` result is a view of its operand: the planner puts the two in one buffer, the pool
hands the result the operand's bytes under its own extents, and the row records no copy. Two
cases keep the copy. A row that writes an operand in place (`ACCUMULATE`, `EXP_SUB_SCALE`)
would change what the other side of the view reads, so a reshape whose operand or result such
a row touches is left alone; `LoweringContext::mutable_input` stops the process if a row
writes a viewed value all the same. A pinned result must keep bytes of its own.

A lowering row that writes a buffer on every run before it reads it states the buffer in a
scratch rule beside its row (`lowering/rule.hpp`, `ScratchRule`). `scratch_of` collects the
requests of a graph, `MemoryPlan::build` places them in the Scratch arena with their node as
the one user, and `TensorPool::scratch` hands the row a view of the arena. A buffer no rule
states keeps a `Storage` of its own, which is what a buffer the host fills once needs. The
pool stops the process when a row asks for other bytes than its rule stated.

A pool may borrow the arenas of another pool (`TensorPool::adopt`, `lender`). The two then
write the same bytes, so no step of one may run while a step of the other runs, and neither
may read a packed value after the other has run. The anchor training step does this: its
forward-only pass has finished, and the host has read its pinned outputs, before the replay
starts.

## Emitting and refusing

`input`, `parameter`, `buffer`, `zeros`, `like` and `declare_like` declare a value and return
its `ValueID`. Every other emitter takes its operands as `const Traced&`, so a `ValueID` or
another emitter's result can be passed, and returns a `Traced`. An emitter that writes more than
one value returns a `Result` of its struct (`maxpool2d`, `batchnorm2d`, `batchnorm2d_backward`,
`batchnorm_fold`, `layer_norm`, `layer_norm_backward`, `dropout`), and `cast_into` returns a
`Status`. `window_extents` and `upsampled_extents` return a `Result<SpatialExtents>`.

An emitter handed a failed operand returns that failure and appends nothing. An emitter that
refuses its operands appends nothing, calls `GraphBuilder::refuse` through `SA_REFUSE_IF`, and
returns `InvalidDescription` with the message. `refuse` and `observe` set the graph's
`has_refusal()` flag, which `CompiledStep::compile` reads: a graph with the flag set does not
compile, even when the failed result was dropped. `activation_backward` given an operation that
is not an activation gradient stops the process.

No emitter compares the layouts of its operands. `Graph::prove_layout_uniformity` does, and
returns `InvalidDescription` for a node other than `LAYOUT_CONVERT` whose operands sit in two
layouts; a node whose result differs in layout from its operands stops the process.
`Graph::finalise`, `insert_casts` and `Lowering::record` return that failure. `fuse` requires a
proven graph and stops the process on one that is not.

## Row gathers and integer leaves

`GraphBuilder::gather_rows` and `scatter_add_rows` refuse as every emitter does (see
"Emitting and refusing"). Both lower to `SushiBLAS::RowIndexOps`: the gather is `take_rows` and
the scatter-add is `add_rows` with a `beta` of zero, which writes every element of the result and
adds the rows in index order, so a repeated index gives the same bytes on every run. An index of
any rank is read as a list of one entry per row, through a view over the same storage; neither
operation needs a scratch value.

The index of the two row operations and of `take_along` and `put_along` is INT32 or INT64. An
index outside its range selects nothing, on both SushiBLAS paths and in every build type: the
gather reads a row of zeros for it, the scatter-add skips its row, `take_along` reads a zero and
`put_along` leaves its row zero. Nothing is reported, because the content of an index is not known
when the step is recorded. A negative index is out of range, and so is the table's row count, or a
row's column count for the two along operations.

A leaf may be INT32 or INT64: `GraphBuilder::input` takes the element type. The cast pass leaves a
leaf and any operand that is not a real float as declared, and `Graph::finalise` gives an input no
gradient, so an index needs no special case in either. None of the four index operations narrows
under `MixedPrecisionPolicy`.

`GraphBuilder::take_along` picks `values[r, index[r]]` from an `[R, C]` value into an `[R]` result,
and `put_along` writes `picked[r]` at column `index[r]` of a zeroed `[R, columns]` result, the
column count in attribute slot 0. Each is the other's gradient: the rule of one emits the other.
`GraphBuilder::argmax_rows` is `K_ARGMAX_ROWS`, a gradient barrier: it gives the lowest column of
each row's largest element as an INT64 `[R]` value, through `ReductionOps::argmax_along` with
axis 1, and does not narrow under `MixedPrecisionPolicy`.

## The decode of a detection head

Three gradient barriers turn what a head publishes into what a caller keeps. `free_box_decode` gives
the boxes of one level of an anchor-free head, from distances or from bins. `anchor_decode` gives the
boxes, the scores and the best score of one anchor slot, read as its `AnchorSlot` says. Both write one
row per cell, a box as centre x, centre y, width and height in pixels. `top_rows` gives the flat
positions of the `kept` largest values of each row in ascending order, an index `gather_rows` reads.
They take float32 operands and stay float32 under both precision policies.

## Square root, logarithm, power and the bilinear upsample

`sqrt`, `log` and `pow` emit `K_SQRT`, `K_LOG` and `K_POW`, shaped like `exp`; the exponent of the
power is attribute slot 0 and must be finite. `sqrt` and `log` lower as `exp` does, through a copy
and an in-place kernel, and `pow` records the copy and `ElementwiseOps::pow`. The graph adds no
domain check: an element outside a function's domain gives what the kernel gives, a NaN or an
infinity. A reciprocal root is `pow(x, -0.5)`.

`upsample2d_bilinear` and `upsample2d_bilinear_backward` are two operations beside the nearest
pair, not a mode of it, so no existing row carries a mode switch. They lower to
`SpatialOps::upsample_bilinear` and `upsample_bilinear_backward`, which interpolate from the four
pixels around a half-pixel centre. Both read NHWC and refuse a scale below one.

## Convolutions and batch normalisations fused after the trace

The builder emits a convolution as IM2COL, MATMUL, BIAS_ADD and RESHAPE, and the backward pass writes
its two gradients as products over the same matrix of windows. A step runs two passes over the finished
graph: the first before the casts, so a fused convolution takes one type, the second after them.

`fuse_convolutions` replaces a product over gathered windows by a node that reads the image:
`K_CONVOLUTION`, `K_CONVOLUTION_SILU`, `K_CONVOLUTION_MISH` or `K_CONVOLUTION_LEAKY_RELU` with the bias
and the activation that follow it, `K_CONVOLUTION_BACKWARD_INPUT` for a product scattered by COL2IM, and
`K_CONVOLUTION_BACKWARD_WEIGHT`. IM2COL and COL2IM go once nothing reads them, and their matrices leave
the arena with them. The rows call `SushiBLAS::SpatialOps::convolution` and its two gradients. The window
sits in slots 0 to 7 as IM2COL holds it, and slot 8 of the leaky form holds the slope.

`fuse_batch_norms` then gives a BATCHNORM2D the SiLU, the Mish or the leaky ReLU that alone reads its image, and
the gradient of the two becomes one node over the input, the scales, the shifts and the saved
statistics. Epsilon is slot 0 and the slope slot 1. A batch normalisation records two tasks in each
direction, with or without its activation.

Both passes take the values read from outside the graph, and leave a node whose result is one of them or
has a second reader.

The backward pass pads the gradient of a channel slice with zeros and adds the padded values. `fuse`
first replaces such a sum by one CONCAT_CHANNELS of the slices when they fill the channels once each, so
the gradient of a C2f block's split costs two copies in place of two fills, four copies and an addition.

## Transposing the per-sample axes

`GraphBuilder::transpose` emits `K_TRANSPOSE`: a copy of a half, float32 or float64 value with its
non-batch axes in the order of a permutation, which sits in attribute slots 0 to 4 and leaves the
batch axis first. Its gradient is the same node with the inverse permutation.
`source/lowering/shape.cpp` records it as one `SpatialOps::layout_convert`, SushiBLAS's copy by
logical position over two stride sets, with the result's extents on both views. The operand is
viewed with the strides of the axes in result order, and `plan_permuted_copy` joins axes that were
neighbours in the operand and drops axes of extent 1, because `layout_convert` reads four axes. A
permutation that leaves more than four runs of axes is refused by the builder. Any value of rank 4
or less passes, and a value of rank 5 or 6 passes when its batch extent is 1 or its axes stay
joined enough. The host rule indexes the
operand by the same permutation.

## Broadcast arithmetic and the sum along

`broadcast_add`, `broadcast_sub`, `broadcast_mul` and `broadcast_div` combine a tensor with a
vector whose shape is a prefix (`BroadcastSide::Leading`) or a suffix (`Trailing`) of the tensor's.
The side is attribute flag 0, `broadcast_side` reads it back, and the result has the tensor's
shape, type and layout. The four lower to `SushiBLAS::BroadcastOps`. `sum_along(x, kept, side)`
sums a tensor down to `kept`, a prefix or a suffix of its shape, as `ReductionOps::sum_along` over
an `[outer, inner]` view of the operand, axis 1 to keep a prefix and axis 0 to keep a suffix. The
equal-shape operations and the fusion patterns that match them are unchanged.

A position table `[T, D]` is added to a `[B, T, D]` value by `broadcast_add(x, table, Trailing)`; a
test holds the result equal, bit for bit, to the `[B, T * D]` reshape form.

## Layer normalisation and the causal mask

`GraphBuilder::layer_norm` emits one `K_LAYER_NORM` over `[x, gamma, beta]` with the epsilon in
attribute slot 0. It normalises each `[D]` row of a `[..., D]` value by the row's own mean and
biased variance, and writes three results: the value, and the `[rows]` mean and inverse
deviation that `layer_norm_backward` reads. Both return a `Result` and refuse as the row
gathers do. The operation is its own node because the IR has no square root and its
elementwise operations take equal shapes: a composition would spell each broadcast as a product
with a vector of ones and still lack the root.

The lowering records 8 SushiBLAS tasks and keeps no scratch; the gradient records 19. The row
sums are `ReductionOps::sum_along` with axis 1 over a `[rows, D]` view. Two `execute_broadcast`
calls carry the rest: the first writes the squared deviation plus the epsilon into the result,
with the mean as a leading vector, so that the row sum scaled by `1 / D` is the variance plus the
epsilon; the second writes `(x - mean) * inverse_deviation * gamma + beta` with the mean and the
inverse deviation leading and gamma and beta trailing. The gradient still broadcasts through
`SpatialOps::channel_affine` over a transposed `[1, 1, D, rows]` view.

`GraphBuilder::causal_mask` emits one `K_CAUSAL_MASK` over `[..., T, T]` scores, with the fill
in attribute slot 0: an entry above the diagonal of the last two axes becomes the fill, and
every other entry is copied. It is its own node because `K_CONSTANT` fills a tensor with one
value and nothing adds a `[T, T]` value to each matrix of a batch. The lowering is one
`execute_broadcast` whose trailing vector is a `[T * T]` keep table and whose functor is
`keep != 0 ? x : fill`, so a masked entry is replaced even when it is infinite. The table is
scratch of the node in the operand's type, filled on the host when the node is lowered. The
lowering bounds the fill below by the lowest finite value of the operand's type, so a HALF mask
holds -65504 and never minus infinity.

## Fake quantisation

`fake_quantize(x, scale, grid)` writes `(clamp(round(x / s) + z, q_min, q_max) - z) * s`, rounding
ties to even. The grid is a `FakeQuantGrid` in the node's attributes: the integer range, the zero
point, the axis that shares one scale (the whole tensor, the first axis or the last) and the factor
on the scale's gradient. The scale is a leaf of shape `[1]` or of the axis's size in `x`'s type.
`fake_quantize_mask` and `fake_quantize_step` are the two terms the backward rule emits; the three
share one `execute_broadcast` kernel, so they read the grid the same way.
Its backward rule emits the same node over
the gradient with a fill of zero. Neither operation narrows under `MixedPrecisionPolicy`.

## A step over part of a graph

`Lowering::record` and `CompiledStep::compile` take a `NodeRange`, the nodes from `first` up to
and without `end`; an `end` of `K_NO_NODE` stands for the node count, and the default range is
the whole graph. A range that ends before it starts or behind the last node is
`InvalidDescription`. Two steps compiled over two ranges of one graph share its `TensorPool`,
so the second reads what the first left in the pool and what the host wrote there between
the two runs. Each step has its own run count and its own preludes. `Train::TrainingStep`
uses this to stop a step for work on the host.

## Labels and origins

`CompiledStep::compile` takes a last parameter, `label`, which it gives to its tasks
before they are sealed, so the first plan carries it. The steps name themselves: `train.lead`
and `train.step` in `TrainingStep`, `eval.step` in `EvaluationStep`, `replica.step` in
`ReplicaStep`. A caller that passes none leaves the graph unnamed.

`Lowering::record` opens an origin scope around each rule: every task a node records carries
`<node id>:<operation name>` as its origin, and the scope ends with the rule, so a node that
records nothing, such as a view, leaves no origin open for the next. `Lowering::set_origin_prefix`
puts text before that label; the eager `RegionEmitter` gives each region `r<id>/`, because each
region's graph numbers its nodes from 0. `CompiledStep::compile` records the trailing recorder,
the optimizer, the gradient exchange and the carried state, under the origin `step.trailing`.
The profiling record groups device spans by label and origin; see
`docs/guides/PROFILING.md`. Labels are built when a step compiles and never on a run.

The two stages of `compile` are zones, `compile.lower` and `compile.runtime`.

## Host work before each replay

A lowering row calls `LoweringContext::before_each_replay` with a `ReplayPrelude`, a
`std::function<void(std::uint64_t run)>`. `Lowering` collects the preludes of a pass in node
order and hands them over through `take_preludes`. `CompiledStep` adds each one to its graph
with `before_each_step`, in that order, and the hook of the trailing recorder's `before_replay`
behind them. The graph calls the hooks on the thread that called `run()`, before it submits the
step, and each prelude gets `run_count()`. `run_count()` is 0 before the first replay and counts the replays that
finished. `restore_run_count(count)` sets it to what the step of a saved run had reached, so
the preludes of a resumed run get the indices the saved run would have given next. It returns
`InvalidDescription` with the count once the step has run or has been restored to a count
above 0. `run_at(index)` replays once with the preludes given `index` instead of `run_count()`,
and still counts the run, for a caller whose run index follows from a position it is told.
`replay_prelude_count()` returns how many a step
holds. A step whose graph registers none and has no trailing recorder adds no hook.

A prelude writes host-addressable memory that no task of the step writes, while no replay is in
flight. The kernels of the next replay read those bytes. SushiRuntime states this in the
`before_each_step` section of
`modules/surface/api/include/SushiRuntime/api/graph/plumbing/README.md`. A caller that

uses `Lowering` without `CompiledStep` and replays the recorded work itself calls the preludes
it took. A `LoweringContext` built by the constructor without a list answers `Unsupported`.

## Dropout

`GraphBuilder::dropout` emits one `K_DROPOUT` over `[x]` with the rate in attribute slot 0 and
a 64-bit site seed in slots 1 and 2, 32 bits each; `dropout_seed` reads it back. The node
writes two results shaped and typed like `x`: the value, and the mask of the run, whose
elements are 0 or `1 / (1 - rate)`. The backward rule in `autograd` multiplies the incoming
gradient by that saved mask, so the forward and the gradient of one replay use one draw. The
rate lies in `(0, 1)`; the layer above emits no node at a rate of 0.

The row is in `lowering/random.hpp`. It allocates an INT64 `[2]` scratch, the position, and
registers a replay prelude that writes it before each replay. It then records three tasks: one
`PositionedRandomOps::bernoulli` of probability `1 - rate` into the mask, a scale of the mask by
`1 / (1 - rate)`, and the product with `x`. A HALF mask is drawn into a FLOAT32 scratch and
converted, which adds a fourth task. The position is the only thing the host writes. The mask is
a planned value written by a task, so the memory plan may pack it; the position, which the pool
never packs, is not. The operation does not narrow under `MixedPrecisionPolicy`.

The prelude writes `{splitmix64_at(engine seed, node seed), run}` through `write_rng_position`,
where the engine seed is the seed of the engine's `RNGStream` at that replay, the node seed is the
seed the node holds and `run` is the index the prelude is given. A draw is therefore a function
of the engine's seed, the site, the run index and the element index: two steps on streams seeded
alike draw equal masks at equal run indices, two sites of one engine draw different masks, and
`run_at(index)` draws the mask of `index`. The row never reserves an offset from the stream, so
a step draws the same masks whatever else records random work on the engine. A step with a
dropout node needs an engine whose stream the caller seeded. `splitmix64_at(state, n)` in
`dropout_mask.hpp` is output `n` of the SplitMix64 sequence seeded with `state`: the finaliser
applied to `state + (n + 1) * 0x9E3779B97F4A7C15`; the layer above derives a site seed with
`dropout_site_seed`.

The prelude writes 16 bytes per site per replay and no per-element data, so the host cost does
not grow with the activation.

## The gradient of a log-softmax

`GraphBuilder::log_softmax_backward` emits one `K_LOG_SOFTMAX_BACKWARD` over `[dy, log_probs]`,
two `[N, C]` values, and returns a `Traced`. Its result is `dy - exp(log_probs) * rowsum(dy)`.
`log_softmax_backward` in `autograd` emits it for a `K_LOG_SOFTMAX` that no fused cross-entropy
absorbed, which is how `softmax` (`RESHAPE`, `LOG_SOFTMAX`, `EXP`, `RESHAPE`) is differentiated.

It is one node and not a composition. Composed from `K_CONSTANT`, `K_MATMUL`, `K_EXP`, `K_MUL`
and `K_SUB`, the rule would add seven nodes and three `[N, C]` values beside the result: the row
sums spread back over the columns, the exponential and their product. In an attention `[N, C]`
is `[batch * T, T]` per head, the largest values of the block. The lowering records 5 SushiBLAS
tasks and keeps one `[N]` scratch: `sum_along` sums the rows, the result takes
`exp(log_probs)`, one in-place `execute_broadcast` with the row sums as a leading vector writes
`-exp(log_probs) * rowsum(dy)`, and an `axpy` of `dy` finishes it.
The operation does not narrow under `MixedPrecisionPolicy`.

## Designs

<!-- designs:begin -->
- [GRAPH_CAPABILITIES](../../../docs/design/GRAPH_CAPABILITIES/README.md): The changes below SushiAI's layers tier that lift the limits found while the language, dataset, model-import and Darknet work was written in October 2026.
<!-- designs:end -->
