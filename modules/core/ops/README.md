# ops

## Owns

The compile-time operation identities in `SushiAI::Ops`: one identity per operation the graph can
hold, and the tables that say which of them differentiate, which pass no gradient and which are
activations.

## Depends on

The module declares no module dependency. It links `SushiRuntime::core` as public, for
`OperationID`.

## Operations added by the graph capabilities

`K_SQRT`, `K_LOG` and `K_POW` are differentiable elementwise math; the exponent of the power is
attribute slot 0. `K_UPSAMPLE2D_BILINEAR` is differentiable and its gradient,
`K_UPSAMPLE2D_BILINEAR_BACKWARD`, is not, as for the nearest pair. `K_TAKE_ALONG` and
`K_PUT_ALONG` are differentiable and each is the other's gradient. `K_BROADCAST_ADD`, `SUB`,
`MUL` and `DIV` and `K_SUM_ALONG` are differentiable and carry their side in attribute flag 0.
`K_TRANSPOSE` is differentiable, copies a value with its non-batch axes permuted, and holds the
permutation in attribute slots 0 to 4; its gradient is the same op with the inverse permutation.
`K_ARGMAX_ROWS` is a gradient barrier, declared through `gradient_barrier_op`; it has no rule, and
`no_gradient_barrier_has_a_rule` fails the build if one is added. `K_LAYER_NORM_DEVIATION` and
`K_LAYER_NORM_APPLY` name the two sub-tasks of the layer-norm row; no node carries them, so they
are listed in `K_UNLOWERED`. `K_FREE_BOX_DECODE`, `K_ANCHOR_DECODE` and `K_TOP_ROWS` are gradient
barriers too: they decode the outputs of a detection head, which no loss reads. Every identity above is a row of `K_ALL`.

`K_CONVOLUTION`, `K_CONVOLUTION_SILU`, `K_CONVOLUTION_MISH`, `K_CONVOLUTION_LEAKY_RELU`,
`K_CONVOLUTION_BACKWARD_INPUT`, `K_CONVOLUTION_BACKWARD_WEIGHT`, `K_BATCHNORM2D_SILU`,
`K_BATCHNORM2D_MISH`, `K_BATCHNORM2D_LEAKY_RELU` and the gradients of the last three are written by the fusion passes of `core/graph` over a finished graph. No emitter gives
one and none is differentiable.

## Operations a step records beside the graph

`step_op` declares the identity of a task that a training step records beside the graph and that
no node carries: `K_ADAMW_UPDATE`, `K_SGD_UPDATE`, `K_CLIP_SCALE`, `K_OVERFLOW_TOTAL`,
`K_STEP_RELEASE`, `K_EMA_UPDATE`, `K_MUON_MOMENTUM`, `K_MUON_NORMALISE`, `K_MUON_APPLY`,
`K_LAMB_DIRECTION`, `K_LAMB_RATIO`, `K_LAMB_APPLY`, `K_SHARPNESS_WEIGHT`, `K_SHARPNESS_SCALE`,
`K_SHARPNESS_ASCENT`, `K_SCHEDULE_FREE_ADAMW_UPDATE`, `K_SCHEDULE_FREE_SGD_UPDATE`,
`K_LION_UPDATE`, `K_ADOPT_UPDATE`, `K_AGREEMENT_MASK`, `K_AGREEMENT_SCALE`, `K_GRADIENT_ZERO`,
`K_GRADIENT_CLAMP` and `K_GRADIENT_BLOCK_RMS`. Such an identity sets `OpName::beside_graph`, takes a place in
`K_ALL`, and needs neither a lowering row nor a place in `K_UNLOWERED`: `count_beside_graph`
counts them for the two build-time checks of `graph/lowering/all.hpp`. A new optimizer or gradient transform adds its identity here and
nowhere else. A task recorded through `SushiBLAS::IndexOps`, such as the unit transforms of
`core/optim`, carries a name alone and has no identity.

## Public entry points

Each header is named by its include path under `include/`.

| Header | Declares |
| --- | --- |
| `SushiAI/ops/ops.hpp` | `OpName`, `op`, `differentiable_op`, `gradient_barrier_op`, `step_op`, `count_beside_graph`, the identities such as `K_LEAF`, `K_MATMUL`, `K_BATCHNORM2D`, `K_SQRT`, `K_LOG`, `K_POW`, `K_UPSAMPLE2D_BILINEAR`, `K_TAKE_ALONG`, `K_PUT_ALONG`, `K_ARGMAX_ROWS`, the four `K_BROADCAST_*`, `K_SUM_ALONG` and `K_TRANSPOSE`, `K_ALL`, `GradientSource`, `Activation`, `K_ACTIVATIONS`, `activation_of` |
