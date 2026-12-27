# optim

## Owns

The optimizers and the state they keep across a training step. `Optimizer` is the abstract base.
It holds the `ParameterSlot`s of a model and is a `Graph::StepRecorder`, so it records its
update into a step. Its implementations are `SGD`, with momentum, `AdamW`, with decoupled weight
decay, `Adopt`, which divides a gradient by the second moment before it, `Lamb`, which scales
AdamW's direction to the norm of each weight, `Lion`, which steps by
the sign of an interpolated momentum, `Muon`, which steps a matrix along its orthogonalised
momentum, `MuSGD`, which adds that direction to SGD on every matrix, `ScheduleFreeAdamW` and
`ScheduleFreeSGD`, which average their iterates, and `CompositeOptimizer`,
which gives each slot to one of several optimizers and records them as one update.
`AgreementMask` keeps the mask of AdamW's cautious step. `MuonDirection` records the
orthogonalised direction for one parameter, `NewtonSchulz` the iteration that orthogonalises it,
and `K_ORTHOGONALIZER_REGISTRY` names the coefficients of its rounds. `route_slots` decides which
part of a composite takes a slot, by the name patterns of `name_pattern.hpp` and by rank.
`Optimizer::learning_rate` and `set_learning_rate` read and set the step size of
any of them through the base class. `StepScalars` holds the scalars the update kernels read from pinned host
memory, which the host writes before every replay, each in float32 and in float64. `LossScaler` applies dynamic loss scaling for
mixed precision, `read_loss_scaling` reads its options from a training file, and `GradientClip`
clips a step's gradients to a global norm. `GradientTransform` is the interface of what
rewrites the gradients before an update, `GradientTransformChain` the ordered list an
optimizer records, and `ZeroNonFinite`, `ClipByValue`, `ClipByBlockRMS`,
`AdaptiveGradientClip`, `GradientCentralization` and `ClipByGlobalNorm` its six transforms;
`K_GRADIENT_TRANSFORM_REGISTRY` maps the type a training file names to the reader of one.
`GradientAccumulator` sums the gradients of several
replays and releases their mean or their sum for one update. `WeightEMA` keeps a running average of the
tensors a step updates, and `read_ema_section` reads its options from a training file.
`RunStateKeeper` is the interface of what a run saves, which an `Optimizer` and a `WeightEMA`
implement. `UpdateGate` is the interface of what skips an update, and `EvaluationWeights` the
one of weights a model is evaluated with in place of the trained ones. `RateSchedule` is the
interface a run asks for the rate of each update. `StepSchedule`, `CosineSchedule`, `WSDSchedule`, `OneCycleSchedule`,
`CosineRestartsSchedule`, `LinearSchedule` and `InverseSqrtSchedule` are its curves, and
`K_SCHEDULE_REGISTRY` maps the type a training file names to the reader of one.
`optimizer_registry` maps
a configured type name to a factory through `K_OPTIMIZER_REGISTRY`.

## Depends on

The module declares `config`, `dtype`, `failure`, `graph` and `shape` as public dependencies, and
`allocation`, `device_kernels`, `execution`, `ops` and `seam` as private ones.
`parameter_slot.hpp` includes `shape/shape.hpp` for `ParameterSlot::original_shape`, and the
header of each optimizer and each transform includes `config/value.hpp` for its reader.

## Public entry points

Each header is named by its include path under `include/`.

| Header | Declares |
| --- | --- |
| `SushiAI/optim/adamw.hpp` | `AdamWOptions`, `check_adamw_options`, `check_moment_index`, `AdamW`, `make_adamw` |
| `SushiAI/optim/adaptive_gradient_clip.hpp` | `K_ADAPTIVE_GRADIENT_CLIP_TYPE`, `AdaptiveGradientClipOptions`, `check_adaptive_gradient_clip_options`, `AdaptiveGradientClip`, `make_adaptive_gradient_clip` |
| `SushiAI/optim/clip_by_block_rms.hpp` | `K_CLIP_BY_BLOCK_RMS_TYPE`, `ClipByBlockRMS`, `make_clip_by_block_rms` |
| `SushiAI/optim/clip_by_global_norm.hpp` | `K_CLIP_BY_GLOBAL_NORM_TYPE`, `ClipByGlobalNorm`, `make_clip_by_global_norm` |
| `SushiAI/optim/clip_by_value.hpp` | `K_CLIP_BY_VALUE_TYPE`, `check_clip_bound`, `ClipByValue`, `make_clip_by_value` |
| `SushiAI/optim/composite_optimizer.hpp` | `K_COMPOSITE_TYPE`, `K_PARTS_KEY`, `K_PART_OPTIMIZER_KEY`, `K_COMPOSITE_NAME_LIMIT`, `PartFactory`, `CompositeOptimizer`, `make_composite` |
| `SushiAI/optim/apply_step_schedule.hpp` | `apply_step_schedule`, a template over any type with `rate_at`, a `RateSchedule` included |
| `SushiAI/optim/cosine_restarts_schedule.hpp` | `CosineRestartsSchedule`, `validate_cosine_restarts_schedule` |
| `SushiAI/optim/cosine_restarts_schedule_section.hpp` | `K_COSINE_RESTARTS_SCHEDULE_TYPE`, `read_cosine_restarts_schedule_section`, `write_cosine_restarts_schedule_section`, `make_rate_schedule`, `make_cosine_restarts_schedule` |
| `SushiAI/optim/cosine_schedule.hpp` | `CosineSchedule`, `validate_cosine_schedule` |
| `SushiAI/optim/cosine_schedule_section.hpp` | `K_COSINE_SCHEDULE_TYPE`, `read_cosine_schedule_section`, `write_cosine_schedule_section`, `make_rate_schedule`, `make_cosine_schedule` |
| `SushiAI/optim/gradient_accumulator.hpp` | `GradientAccumulator` |
| `SushiAI/optim/gradient_reduction.hpp` | `GradientReduction` |
| `SushiAI/optim/gradient_centralization.hpp` | `K_GRADIENT_CENTRALIZATION_TYPE`, `GradientCentralization`, `make_gradient_centralization` |
| `SushiAI/optim/gradient_clip.hpp` | `check_clip_norm`, `check_clip_kernel`, `GradientClip` |
| `SushiAI/optim/gradient_transform.hpp` | `GradientTransform` |
| `SushiAI/optim/gradient_transform_chain.hpp` | `GradientTransformChain` |
| `SushiAI/optim/gradient_transform_registry.hpp` | `K_GRADIENT_TRANSFORMS_KEY`, `K_CLIP_NORM_KEY`, `GradientTransformFactory`, `GradientTransformEntry`, `K_GRADIENT_TRANSFORM_REGISTRY`, `make_gradient_transform`, `apply_gradient_keys` |
| `SushiAI/optim/run_state_keeper.hpp` | `RunStateKeeper` |
| `SushiAI/optim/update_gate.hpp` | `UpdateGate` |
| `SushiAI/optim/evaluation_weights.hpp` | `EvaluationWeights`, `with_evaluation_weights` |
| `SushiAI/optim/weight_ema.hpp` | `K_EMA_STATE_PREFIX`, `K_EMA_UPDATES_STATE`, `EMASlot`, `EMAOptions`, `check_ema_options`, `ema_weight_at`, `describe_ema`, `WeightEMA` |
| `SushiAI/optim/weight_ema_section.hpp` | `K_EMA_SECTION`, `read_ema_section` |
| `SushiAI/optim/inverse_sqrt_schedule.hpp` | `InverseSqrtSchedule`, `validate_inverse_sqrt_schedule` |
| `SushiAI/optim/inverse_sqrt_schedule_section.hpp` | `K_INVERSE_SQRT_SCHEDULE_TYPE`, `read_inverse_sqrt_schedule_section`, `write_inverse_sqrt_schedule_section`, `make_rate_schedule`, `make_inverse_sqrt_schedule` |
| `SushiAI/optim/lamb.hpp` | `K_LAMB_TYPE`, `LambOptions`, `check_lamb_options`, `Lamb`, `make_lamb` |
| `SushiAI/optim/schedule_free_adamw.hpp` | `K_SCHEDULE_FREE_ADAMW_TYPE`, `ScheduleFreeAdamWOptions`, `check_schedule_free_adamw_options`, `ScheduleFreeAdamW`, `make_schedule_free_adamw` |
| `SushiAI/optim/schedule_free_sgd.hpp` | `K_SCHEDULE_FREE_SGD_TYPE`, `ScheduleFreeSGDOptions`, `check_schedule_free_sgd_options`, `ScheduleFreeSGD`, `make_schedule_free_sgd` |
| `SushiAI/optim/sharpness_perturbation.hpp` | `SharpnessOptions`, `check_sharpness_options`, `SharpnessPerturbation` |
| `SushiAI/optim/sharpness_section.hpp` | `K_SHARPNESS_SECTION`, `read_sharpness_section` |
| `SushiAI/optim/lion.hpp` | `K_LION_TYPE`, `LionOptions`, `check_lion_options`, `Lion`, `make_lion` |
| `SushiAI/optim/adopt.hpp` | `K_ADOPT_TYPE`, `AdoptOptions`, `check_adopt_options`, `adopt_clip_bound`, `Adopt`, `make_adopt` |
| `SushiAI/optim/agreement_mask.hpp` | `K_AGREEMENT_FLOOR`, `K_AGREEMENT_TASKS`, `AgreementOperands`, `AgreementMask` |
| `SushiAI/optim/muon.hpp` | `K_MUON_TYPE`, `K_MUON_RMS_FACTOR`, `K_MUON_ASPECT_SCALE`, `K_MUON_RMS_SCALE`, `MuonScale`, `MuonScaleEntry`, `K_MUON_SCALE_REGISTRY`, `MuonOptions`, `check_muon_options`, `muon_update_scale`, `Muon`, `make_muon` |
| `SushiAI/optim/muon_direction.hpp` | `K_MUON_EPSILON`, `K_MUON_LEADING_TASKS`, `K_MUON_SCALAR_COUNT`, `MuonStep`, `MatrixExtents`, `MuonDirectionOptions`, `muon_matrix_extents`, `MuonDirection` |
| `SushiAI/optim/musgd.hpp` | `K_MUSGD_TYPE`, `MuSGDOptions`, `check_musgd_options`, `MuSGD`, `make_musgd` |
| `SushiAI/optim/name_pattern.hpp` | `matches_name_pattern`, `matches_any_pattern`, `check_name_pattern` |
| `SushiAI/optim/newton_schulz.hpp` | `K_NEWTON_SCHULZ_STEPS`, `K_NEWTON_SCHULZ_TASKS_PER_STEP`, `K_NEWTON_SCHULZ_A`, `K_NEWTON_SCHULZ_B`, `K_NEWTON_SCHULZ_C`, `IterationCoefficients`, `NewtonSchulz` |
| `SushiAI/optim/orthogonalizer.hpp` | `K_NEWTON_SCHULZ_TYPE`, `K_POLAR_EXPRESS_TYPE`, `K_POLAR_EXPRESS_ROUNDS`, `K_POLAR_EXPRESS_SAFETY`, `newton_schulz_round`, `polar_express_round`, `OrthogonalizerEntry`, `K_ORTHOGONALIZER_REGISTRY`, `make_orthogonalizer_schedule` |
| `SushiAI/optim/linear_schedule.hpp` | `LinearSchedule`, `validate_linear_schedule` |
| `SushiAI/optim/linear_schedule_section.hpp` | `K_LINEAR_SCHEDULE_TYPE`, `read_linear_schedule_section`, `write_linear_schedule_section`, `make_rate_schedule`, `make_linear_schedule` |
| `SushiAI/optim/loss_scaler.hpp` | `LossScaleOptions`, `LossScaleState`, `LossScaler` |
| `SushiAI/optim/loss_scale_section.hpp` | `K_LOSS_SCALING_SECTION`, `read_loss_scaling` |
| `SushiAI/optim/one_cycle_schedule.hpp` | `OneCycleSchedule`, `validate_one_cycle_schedule` |
| `SushiAI/optim/one_cycle_schedule_section.hpp` | `K_ONE_CYCLE_SCHEDULE_TYPE`, `read_one_cycle_schedule_section`, `write_one_cycle_schedule_section`, `make_rate_schedule`, `make_one_cycle_schedule` |
| `SushiAI/optim/optimizer.hpp` | `UpdateKernel`, `check_slot_groups`, `check_learning_rate`, `Optimizer` |
| `SushiAI/optim/optimizer_registry.hpp` | `OptimizerFactory`, `OptimizerEntry`, `make_composite_of_rows`, `K_OPTIMIZER_REGISTRY`, `make_optimizer` |
| `SushiAI/optim/parameter_group.hpp` | `ParameterGroup`, `check_parameter_group`, `resolve_parameter_groups` |
| `SushiAI/optim/parameter_slot.hpp` | `ParameterSlot`, `validate_slots` |
| `SushiAI/optim/rate_schedule.hpp` | `RateSchedule` |
| `SushiAI/optim/rate_schedule_registry.hpp` | `ScheduleFactory`, `ScheduleEntry`, `K_SCHEDULE_REGISTRY`, `K_DEFAULT_SCHEDULE_TYPE` |
| `SushiAI/optim/rate_schedule_section.hpp` | `read_rate_schedule_section`, `write_rate_schedule_section` |
| `SushiAI/optim/run_schedule.hpp` | `K_LEARNING_RATE_KEY`, `read_rate_schedule` |
| `SushiAI/optim/run_state.hpp` | `K_STEP_COUNT_STATE`, `K_LOSS_SCALE_STATE`, `K_LOSS_SCALE_GOOD_STEPS_STATE`, `K_MOMENTUM_ROLE`, `K_MUON_MOMENTUM_ROLE`, `K_FIRST_MOMENT_ROLE`, `K_SECOND_MOMENT_ROLE`, `StateTensor`, `StateScalar`, `RunState`, `find_scalar`, `check_state_owner`, `check_scalar_list` |
| `SushiAI/optim/sgd.hpp` | `SGDOptions`, `sgd_state_names`, `SGD`, `make_sgd` |
| `SushiAI/optim/slot_router.hpp` | `K_SLOT_MATCH_KEY`, `K_SLOT_EXCLUDE_KEY`, `K_SLOT_MIN_RANK_KEY`, `K_SLOT_RULE_KEYS`, `SlotRule`, `slot_layer_rank`, `takes_slot`, `check_slot_rule`, `read_slot_rule`, `route_slots` |
| `SushiAI/optim/step_scalars.hpp` | `check_scalar_write`, `check_scalar_range`, `StepScalars` |
| `SushiAI/optim/step_schedule.hpp` | `StepSchedule`, `validate_step_schedule` |
| `SushiAI/optim/step_schedule_section.hpp` | `K_STEP_SCHEDULE_TYPE`, `read_step_schedule_section`, `write_step_schedule_section`, `make_rate_schedule`, `make_step_schedule` |
| `SushiAI/optim/unit_layout.hpp` | `UnitLayout`, `has_fan_axes`, `unit_layout_of` |
| `SushiAI/optim/wsd_schedule.hpp` | `DecayShape`, `decay_shape_name`, `WSDSchedule`, `validate_wsd_schedule` |
| `SushiAI/optim/wsd_schedule_section.hpp` | `K_WSD_SCHEDULE_TYPE`, `read_wsd_schedule_section`, `write_wsd_schedule_section`, `make_rate_schedule`, `make_wsd_schedule` |
| `SushiAI/optim/zero_non_finite.hpp` | `K_ZERO_NON_FINITE_TYPE`, `ZeroNonFinite`, `make_zero_non_finite` |

## Run state

`Optimizer::run_state()` lists what an optimizer keeps across updates and its options do not
state, so that a run can be saved and resumed. `type_name()` is the name a training file gives
the type: `K_SGD_TYPE`, "sgd", `K_ADAMW_TYPE`, "adamw", `K_ADOPT_TYPE`, "adopt",
`K_LAMB_TYPE`, "lamb", `K_LION_TYPE`, "lion", `K_MUON_TYPE`, "muon", `K_MUSGD_TYPE`, "musgd",
`K_SCHEDULE_FREE_ADAMW_TYPE`, "schedule_free_adamw", or `K_SCHEDULE_FREE_SGD_TYPE`,
"schedule_free_sgd". A
`CompositeOptimizer` names itself by its parts, as "An optimizer made of parts" says, and lists
the tensors of every part under the names the part gives them.

| Name | Kind | Kept by |
| --- | --- | --- |
| `step_count` | Scalar, a count | Every optimizer |
| `loss_scale` | Scalar, a real | An optimizer with a loss scaler attached |
| `loss_scale.good_steps` | Scalar, a count | An optimizer with a loss scaler attached |
| `schedule_free.weight_sum`, `schedule_free.rate_maximum` | Scalar, a real | A schedule-free optimizer; behind `part<i>.` in a composite |
| `<parameter>.schedule_free_offset` | Tensor | A schedule-free optimizer |
| `<parameter>.momentum` | Tensor | `SGD` made with a momentum above 0, `Lion`, `Muon`, `MuSGD` |
| `<parameter>.muon_momentum` | Tensor | `MuSGD`, for a matrix slot |
| `<parameter>.first_moment`, `<parameter>.second_moment` | Tensor | `AdamW`, `Adopt`, `Lamb`; `ScheduleFreeAdamW` keeps the second alone |

`<parameter>` is `ParameterSlot::name`, and the tensors come in slot order. A listed tensor
shares the optimizer's storage, so writing its elements restores it. The scratch tensors of
the separate kernels and the step scalars are not state: `write_step_scalars` recomputes the
scalars from the options and the step count before every update.

`restore_scalars(scalars)` takes exactly the scalars `run_state()` lists and sets them. It
returns `Incompatible`, naming the scalar and the optimizer type, for one that is missing,
surplus, stated twice or of the other kind, and `LossScaleState::restore` refuses a scale that
is no power of two within its bounds and a clean-step count at or above the growth interval.
`check_state_owner(owner)` refuses state another type wrote, with both type names. Both checks are
value functions of `run_state.hpp` (`check_state_owner(owner, type)` and
`check_scalar_list(kept, given, type)`) that the member functions call. `sgd_state_names` lists the
momentum buffer names of an SGD as a function of its options.

An `Optimizer` is a `RunStateKeeper`. `append_run_state(state)` appends what `run_state()` lists
behind what the state already holds, and `restore_run_scalars(scalars)` picks the optimizer's own
scalars by name out of the listing of a whole run before it hands them to `restore_scalars`; a
listing that lacks one is `Incompatible`, naming the scalar and the type. `layers/io` saves and
restores a run through that interface alone, the optimizer first.
`IO::save_run_checkpoint` and `IO::load_run_checkpoint` write and read the listing.
`tests/core/optim/test_run_state.cpp` covers the names, the restore and each refusal.

## The step schedule

`StepSchedule::rate_at(iteration)` returns the learning rate of one update. Below
`warmup_iterations` it is `base_rate * (iteration / warmup_iterations) ^ warmup_power`; after
that it is `base_rate` times the scale of every step whose iteration has been reached.
`validate_step_schedule` refuses a schedule whose steps do not ascend or whose scales are not as
many as its steps. The schedule holds no state and names no optimizer. `tests/core/optim/test_step_schedule.cpp` covers it.

## The schedule section

`read_step_schedule_section` and `write_step_schedule_section` convert a `StepSchedule` to and
from the `schedule` object of a training file. The object is a `Config::Value`, which is why
this module depends on `config`. Each key is the name of the field it states:

| Key | Holds | Field |
| --- | --- | --- |
| `type` | `"step"`, `K_STEP_SCHEDULE_TYPE` | none |
| `base_rate` | A finite number | `base_rate` |
| `warmup_iterations` | A whole number, 0 or more | `warmup_iterations` |
| `warmup_power` | A finite number, 0 or more | `warmup_power` |
| `steps` | A list of whole numbers, strictly ascending | `steps` |
| `scales` | A list of finite numbers, as long as `steps` | `scales` |

```json
"schedule": {
    "type": "step",
    "base_rate": 0.00261,
    "warmup_iterations": 1000,
    "warmup_power": 4.0,
    "steps": [400000, 450000],
    "scales": [0.1, 0.1]
}
```

The reader gives a key left out the default of its field, so `{}` reads as `StepSchedule{}`,
whose `base_rate` is 0. It accepts the object with `type` or with `type` taken out, as
`Config::TrainSpec` hands a typed block to its factory; a `type` that is stated must be
`"step"`. A key outside the table is refused with the keys the section accepts. The writer
states `type` and every key, in the order of the table.

Both functions refuse a rate, a power or a scale that is not finite, because JSON holds no such
number, and then run `validate_step_schedule`. Every refusal is `InvalidDescription` and starts
with `schedule`; one that concerns a key names it, as in
`schedule 'steps' entry 1 must be a whole number, but it is a number`. A refusal of
`validate_step_schedule` keeps that function's message behind the prefix `schedule: `.

A double is written as itself, so `read(write(schedule))` returns every field unchanged, and
`write(read(section))` returns a section that states every key in the order of the table. A
whole number where the table says number is read and written back as a real.

One table in `step_schedule_section.cpp` holds each key with its reader and its writer, so a
new field of `StepSchedule` is one row there. The private header `source/schedule_section.hpp`
holds what every schedule section shares: the row type, `real_field` and `whole_field`, which
build the row of a number from a pointer to its field, and the loops that read and write a
table. The checks of the keys, of `type` and of each kind are those of
`Config::SectionReader`, so the texts of the refusals are the ones `core/config` states. `tests/core/optim/test_step_schedule_section.cpp`
round-trips the defaults and a two-step schedule with a tolerance of zero and has a case for
each refusal.

## The cosine schedule

`CosineSchedule::rate_at(iteration)` is `base_rate * iteration / warmup_iterations` below
`warmup_iterations`, `final_rate` from `total_iterations` on, and between the two
`final_rate + (base_rate - final_rate) * (1 + cos(pi * progress)) / 2`, where `progress` is
`(iteration - warmup_iterations) / (total_iterations - warmup_iterations)`.
`validate_cosine_schedule` refuses a negative warm-up, a decay that ends before the warm-up
does, and a final rate that is negative or above the base rate. Its section states
`"type": "cosine"` and the four fields under their own names:

```json
"schedule": {
    "type": "cosine",
    "base_rate": 0.0006,
    "warmup_iterations": 2000,
    "total_iterations": 600000,
    "final_rate": 0.00006
}
```

`tests/core/optim/test_cosine_schedule.cpp` covers the rate at the quarters of the decay, the check and
the section.

## The other curves

Five more curves have the shape of `CosineSchedule`: a struct of fields with `rate_at` and
`describe`, a `validate_<type>_schedule`, and a section whose keys are the field names. A curve
with a `warmup_iterations` key gives `base_rate * iteration / warmup_iterations` below it.

| `type` | Struct | Keys besides `type` and `base_rate` | Rate after the warm-up |
| --- | --- | --- | --- |
| `wsd` | `WSDSchedule` | `warmup_iterations`, `stable_iterations`, `decay_iterations`, `decay_shape`, `final_rate` | `base_rate` for `stable_iterations`, then a decay to `final_rate` over `decay_iterations` |
| `one_cycle` | `OneCycleSchedule` | `total_iterations`, `pct_start`, `div_factor`, `final_div_factor` | Half a cosine from `base_rate / div_factor` up to `base_rate` at `pct_start * total_iterations`, then half a cosine down to `base_rate / final_div_factor` at `total_iterations` |
| `cosine_restarts` | `CosineRestartsSchedule` | `warmup_iterations`, `first_cycle_iterations`, `cycle_multiplier`, `final_rate` | Half a cosine from `base_rate` to `final_rate` in each cycle; a cycle is `cycle_multiplier` times as long as the one before |
| `linear` | `LinearSchedule` | `warmup_iterations`, `total_iterations`, `final_rate` | A straight line from `base_rate` to `final_rate` at `total_iterations` |
| `inverse_sqrt` | `InverseSqrtSchedule` | `warmup_iterations`, `final_rate` | `base_rate * sqrt(warmup_iterations / iteration)`, never below `final_rate` |

`decay_shape` is `"linear"`, `"cosine"` or `"sqrt"`, and a section that leaves it out decays
linearly. With `progress` as the share of `decay_iterations` that has passed, `base_rate -
final_rate` is weighted by `1 - progress`, `(1 + cos(pi * progress)) / 2` or `1 -
sqrt(progress)`. A key left out keeps the default of its field: 0.3 for `pct_start`, 25 for
`div_factor`, 10000 for `final_div_factor`, 1 for `cycle_multiplier` and 0 for every other
number. A one-cycle section has no `warmup_iterations` key, since its rise is the warm-up.

```json
"schedule": {
    "type": "wsd",
    "base_rate": 0.0006,
    "warmup_iterations": 2000,
    "stable_iterations": 400000,
    "decay_iterations": 198000,
    "decay_shape": "sqrt",
    "final_rate": 0.00006
}
```

Each check refuses what its `rate_at` cannot use. A warm-up is 0 or more, and 1 or more for
`inverse_sqrt`, whose fall is scaled from the warm-up's length. `final_rate` lies between 0 and
`base_rate`. `decay_iterations`, `first_cycle_iterations`, `cycle_multiplier` and the
`total_iterations` of a cycle are 1 or more, `stable_iterations` is 0 or more, a linear decay
ends at or after its warm-up, `pct_start` lies strictly between 0 and 1, and both factors are
finite and 1 or more.

`source/schedule_curves.hpp` holds the warm-up, the cosine weight and the checks the curves
share. Each type has `tests/core/optim/test_<type>_schedule.cpp` for the curve and the check and
`test_<type>_schedule_section.cpp` for the section.

## A schedule of any type

`RateSchedule` is the abstract class a run holds its schedule through. It has five functions:
`rate_at(iteration)`, `base_rate()`, `type_name()`, `describe()` for the line `sushiai train`
prints, and `to_config()` for the section of a training file. A training loop, the training
program and a checkpoint call these and name no curve.

A curve is still a plain struct that a section reads and writes field by field.
`make_rate_schedule(curve)`, declared beside the section of each type, runs the checks of that
type and returns the curve behind the interface, so every `RateSchedule` has passed its
validation. `make_<type>_schedule(section)` does the same from a section.

`K_SCHEDULE_REGISTRY` in `rate_schedule_registry.hpp` has one row for each type: the `type`
string and the `make_<type>_schedule` that reads it. `read_rate_schedule_section` reads `type`
and calls the reader of that row; a section that states no `type` is read as
`K_DEFAULT_SCHEDULE_TYPE`, `step`, and a type no row has is refused with every type there is.
`write_rate_schedule_section` returns `to_config()`. A new curve is its two header pairs and one
row of the registry: `rate_schedule_section.cpp`, the loops and
`applications/programs/source/training_program.cpp` stay as they are.

`apply_step_schedule` is a template over any type with `rate_at`, which a `RateSchedule` is. `tests/core/optim/test_rate_schedule.cpp` covers the interface and
`tests/core/optim/test_rate_schedule_registry.cpp` reads one section of every row.

## The rate of each update

An optimizer does not bake its rate into the compiled step. `SGD` and `AdamW` keep it in their
options and write it into a `StepScalars` buffer in `write_step_scalars`, which
`Optimizer::before_replay` calls before every replay, in the plan or not. A rate set between two
updates is therefore the rate of the next one, and the step is compiled once.

`Optimizer::set_learning_rate(rate)` sets it for any optimizer; a rate that `check_learning_rate`
refuses, one that is negative or not finite, stops the process. `apply_step_schedule(schedule, optimizer)` sets
`schedule.rate_at(optimizer.step_count() + 1)` and returns it. The iteration comes from the
optimizer's own count of applied updates, so the caller keeps no counter and an update the loss
scaler skipped does not use up an iteration. `tests/core/optim/test_apply_step_schedule.cpp` covers both
optimizers and the parameter after three updates.

## One source of the rate

`read_rate_schedule(schedule, optimizer_attributes)` reads the schedule of a run, of any type
in the registry, from the two sections of a training file that could each state a rate.
It returns a `std::unique_ptr<RateSchedule>`, null when the file states no schedule;
`apply_step_schedule` takes the interface, so a loop names no type.

| The file states | Result |
| --- | --- |
| No `schedule` | No schedule; the optimizer trains at its `learning_rate`, or at its default |
| `schedule` with a `base_rate` above zero, no `optimizer.learning_rate` | The schedule |
| `schedule` and `optimizer.learning_rate` | `InvalidDescription`, even when the two are equal |
| `schedule` without `base_rate`, or with one at or below zero | `InvalidDescription` |

Neither section is the default of the other, so no file trains at a rate it does not state.
`tests/core/optim/test_run_schedule.cpp` has a case for each row.

## Weight decay by slot

`ParameterSlot::decays` says whether weight decay applies to a parameter. A slot built by hand
decays; `Train::bind_parameters` sets the flag from the parameter's role. Both kernels of `SGD`
and of `AdamW`, the kernels of `Lamb`, `Lion` and `Adopt` and the SGD half of `MuSGD` skip the decay of
a slot that does not take it. The option `decay_all`, false by
default, decays every slot; a training file states it as `optimizer.decay_all`.
`tests/core/optim/test_optimizer.cpp` covers both optimizers, both kernels and the key.

## LAMB

`Lamb` keeps AdamW's two moments per slot. A step writes the direction
`u = mhat / (sqrt(vhat) + eps) + wd theta`, takes the Euclidean norm of the weights and of `u`,
and moves `theta <- theta - lr r u`, where the trust ratio `r` is
`clamp(||theta||, weight_norm_floor, weight_norm_ceiling) / ||u||`, or 1 when `||u||` or the clamped
norm of the weights is 0.
A slot that takes no decay keeps `u` without the decay term and a ratio of 1. A slot with a ratio
records five tasks (`Ops::K_LAMB_DIRECTION`, two `nrm2` reductions, `Ops::K_LAMB_RATIO`,
`Ops::K_LAMB_APPLY`) and one without records two, so a loss scaler's overflow flag holds both the
moments and the parameter.

`LambOptions` defaults to a rate of 1e-3, `beta1` 0.9, `beta2` 0.999, `eps` 1e-6, no decay and no
ceiling, and `check_lamb_options` refuses a coefficient outside [0, 1), an `eps` of 0 or less and a
ceiling under the floor. A training file names it `"type": "lamb"` with the keys `learning_rate`,
`beta1`, `beta2`, `eps`, `weight_decay`, `weight_norm_floor`, `weight_norm_ceiling`, `decay_all`,
`gradient_transforms` and `clip_norm`. `tests/core/optim/test_lamb.cpp` compares it with a
reference in double precision.

## Schedule-Free AdamW and SGD

A schedule-free optimizer (Defazio et al., 2024) trains the iterate y and averages the iterate z
of the plain step into x, so a run needs no decaying rate. Both optimizers keep y in the
parameters and `d = z - y` beside them. A step computes the direction `u`, AdamW's
`g / (sqrt(v / (1 - beta2^t)) + eps)` or SGD's `g`, plus `wd y` on a slot that decays, and then
`y <- y + c d - lr (1 - beta (1 - c)) u` and `d <- (1 - c) (d - lr beta u)` in one fused kernel
(`Ops::K_SCHEDULE_FREE_ADAMW_UPDATE`, `Ops::K_SCHEDULE_FREE_SGD_UPDATE`). `beta` is `beta1` or
the momentum. The weight `c` is `r^2 / sum r^2`, r the largest rate set so far, as the reference
implementation has it; the optimizer's rate is used, so a group's `lr_scale` leaves `c` as it is.

`x = y - d (1 - beta) / beta` is what the model is evaluated with: `evaluation_weights()` returns
it, and entering exchanges it into the parameters through one buffer per slot, made at the first
entry, so that leaving puts y back bit for bit. A run validates with it and writes it to
`averaged_weights`. The run checkpoint holds y and `d`, so a run resumes on the same bits. The
running statistics of a batch normalisation are those of y and are not recomputed for x.

`ScheduleFreeAdamWOptions` defaults to a rate of 0.0025, `beta1` 0.9, `beta2` 0.999, `eps` 1e-8;
`ScheduleFreeSGDOptions` to a rate of 1 and a momentum of 0.9. The momentum lies in (0, 1) and no
warmup ramps it. The training file keys are `learning_rate`, `beta1`, `beta2`, `eps` or
`momentum`, `weight_decay`, `decay_all`, `gradient_transforms` and `clip_norm`.
`tests/core/optim/test_schedule_free_adamw.cpp` and `test_schedule_free_sgd.cpp` compare them
with the paper's y and z in double precision.

## SAM's perturbation

`SharpnessPerturbation` records the two halves of sharpness-aware minimisation (Foret et al.,
2021) into the two passes of `Train::SamStep`. Behind the first backward pass `ascent()` takes the
norm of each gradient, folds them into `rho / (||g|| + eps)` (`Ops::K_SHARPNESS_SCALE`), keeps
each weight and adds `scale * g` to it (`Ops::K_SHARPNESS_ASCENT`); with `adaptive` (Kwon et al.,
2021) the direction is `|theta| g` (`Ops::K_SHARPNESS_WEIGHT`) and each element moves by
`scale * theta^2 g`. A non-finite norm moves nothing. `restore()` copies the kept weights back
ahead of the second pass's update, bit for bit. The training file's
`"sam": {"rho": 0.05, "adaptive": false}` is read by `read_sharpness_section`; `rho` must be above 0.

## Lion

`Lion` keeps one momentum per slot and updates a slot in one fused kernel
(`Ops::K_LION_UPDATE`):

1. `theta <- theta (1 - lr wd)` on a slot that decays;
2. `theta <- theta - lr sign(beta1 m + (1 - beta1) g)`;
3. `m <- beta2 m + (1 - beta2) g`.

`LionOptions` defaults to a rate of 1e-4, `beta1` 0.9, `beta2` 0.99 and no decay, and
`check_lion_options` refuses a coefficient outside [0, 1). The sign of 0 is 0, so an element whose
interpolation is exactly 0 does not move. A training file names it `"type": "lion"` with the keys
`learning_rate`, `beta1`, `beta2`, `weight_decay`, `decay_all`, `gradient_transforms` and
`clip_norm`. `tests/core/optim/test_lion.cpp` works each line by hand.

## ADOPT

`Adopt` keeps two moments per slot and updates a slot in one fused kernel
(`Ops::K_ADOPT_UPDATE`). Its first applied step measures and moves nothing: `v <- g^2`. Every
later step, with `n` steps already applied:

1. `theta <- theta (1 - lr wd)` on a slot that decays;
2. `c <- clamp(g / max(sqrt(v), eps), -n^0.25, n^0.25)`;
3. `m <- beta1 m + (1 - beta1) c` and `theta <- theta - lr m`;
4. `v <- beta2 v + (1 - beta2) g^2`.

The gradient is divided by the second moment of the steps before it, which is what separates
the update from Adam's. `AdoptOptions` defaults to a rate of 1e-3, `beta1` 0.9, `beta2` 0.9999,
`eps` 1e-6 and no decay; `check_adopt_options` refuses a coefficient outside [0, 1) and an `eps`
that is not positive, and `adopt_clip_bound` returns the bound of a step. A step the loss scaler
skips does not count, so the step that measures is the first one applied. A training file names
it `"type": "adopt"` with the keys `learning_rate`, `beta1`, `beta2`, `eps`, `weight_decay`,
`decay_all`, `gradient_transforms` and `clip_norm`. `tests/core/optim/test_adopt.cpp` works
each line by hand and compares five steps with the algorithm in double precision.

## The cautious options of AdamW

`AdamWOptions::cautious_weight_decay` decays only an element whose parameter and direction have
the same sign, where `direction = m / (sqrt(v / bc2) + eps)`: the decay never works against the
step. `AdamWOptions::cautious` multiplies the direction of each element by a mask, 0 where the
new first moment and the gradient disagree in sign and `1 / max(share, K_AGREEMENT_FLOOR)`
elsewhere, `share` being the fraction of the slot's elements that agree. `AgreementMask` owns
one mask and one mean per slot and records three tasks before the update of a slot: the mask
(`Ops::K_AGREEMENT_MASK`), its mean, and the division (`Ops::K_AGREEMENT_SCALE`). The update is
then `record_adamw_cautious_slot`, one more fused kernel under `Ops::K_ADAMW_UPDATE`. Neither
option keeps state across steps, and both are refused with `UpdateKernel::Separate`. A training
file states them as `optimizer.cautious` and `optimizer.cautious_weight_decay`.
`tests/core/optim/test_adamw.cpp` and `tests/core/optim/test_agreement_mask.cpp` hold the sums.

## MuSGD

`MuSGD` applies SGD with momentum to every slot and adds Muon's orthogonalised direction on every
matrix slot. `muon_matrix_extents(slot)` decides which slot is a matrix: the layer shape of the
slot, `ParameterSlot::original_shape` or the tensor's own when the binder stated none, has a rank
of at least 2, and its first extent and the product of the others are both at least 2. A slot
`[rows, ...]` is orthogonalised as the matrix of `rows` by that product.

On a matrix slot one step is:

1. `m <- mu m + (1 - mu) g`, and `u = mu m + (1 - mu) g` with Nesterov or `u = m` without;
2. `X = u / (|u| + 1e-7)` with the Frobenius norm, then five steps of
   `X <- 3.4445 X + (-4.7750 A + 2.0315 A A) X` with `A = X X^T`, taken over the shorter side;
3. `theta <- theta - lr muon scale X`;
4. SGD with momentum at the rate `lr sgd`: `g' = g + wd theta`, `b <- mu b + g'`, and
   `theta <- theta - lr sgd (g' + mu b)` with Nesterov or `lr sgd b` without.

Any other slot takes line 4 alone, at the rate `lr`. `scale` is `sqrt(max(1, ratio))`: `ratio` is
rows over columns at rank 2, and above it the ratio of the last two extents once the last extent
stands second, which is the kernel height over the kernel width of a rank-4 convolution weight
and therefore 1 for a square kernel.

`MuonDirection` owns lines 1 to 3 for one slot: `write_scalars` writes the seven scalars its
tasks read, `record` records the momentum task (`Ops::K_MUON_MOMENTUM`), the norm, the division
(`Ops::K_MUON_NORMALISE`) and the 25 tasks of `NewtonSchulz`, and `record_apply` records line 3
(`Ops::K_MUON_APPLY`), which first multiplies the parameter by `MuonStep::decay_factor`, 1 here.
`NewtonSchulz` records each round as a `gemm` for `A`, a copy and a `gemm` for the polynomial,
and a copy and a `gemm` for the next `X`; a tall matrix takes `A = X^T X` and multiplies from the
right. Its rounds are a list of `IterationCoefficients`, five of the static triple unless the
caller states another; after an even number of rounds one more task copies the result into
`result()`. Line 4 is the fused SGD kernel `SGD` itself records, read from a tuple
of its own. Every scalar is read at replay, so the update is replay invariant, and a step that
overflowed leaves the parameter and both momenta as they are.

`MuSGDOptions` defaults to a rate of 0.01, a momentum of 0.9 with Nesterov and weights of 0.5 and
0.5. `check_musgd_options` refuses a momentum outside [0, 1), Nesterov without momentum, a `muon`
weight that is not positive and an `sgd` weight below 0. A matrix slot must be float32 or
float64. A training file names it `"type": "musgd"` with the keys `learning_rate`, `momentum`,
`weight_decay`, `nesterov`, `muon`, `sgd`, `decay_all`, `gradient_transforms` and `clip_norm`.
`tests/core/optim/test_newton_schulz.cpp`, `test_muon_direction.cpp` and `test_musgd.cpp` compare
each unit with the same rule computed in double.

## Muon

`Muon` steps every slot along its orthogonalised momentum and nothing else, so every slot must be
a matrix as `muon_matrix_extents` reads one; `make` refuses any other slot and names the
composite as the optimizer that gives it to another. One step of a slot is lines 1 and 2 of
MuSGD with the rounds below, then `theta <- theta (1 - lr wd) - lr scale X`. The decay is
decoupled and applies to a slot that decays, or to every slot with `decay_all`.

`K_ORTHOGONALIZER_REGISTRY` names the rounds. `newton_schulz` repeats the static triple.
`polar_express` reads the eight triples the reference of Polar Express lists for a start whose
singular values lie in [0.001, 1]. A round divides its triple `(a, b, c)` by `s`, `s^3` and
`s^5`: `s` is 1.01 in rounds 1 to 6 and 1.01 squared in round 0, which folds the reference's
division of the start by `1.01 |u|` into the first polynomial. Every round from the eighth on
repeats the last triple (1.875, -1.25, 0.375) unchanged.
`make_orthogonalizer_schedule(type, rounds)` returns the list a `NewtonSchulz` runs.

`MuonScale` chooses `scale`: `Aspect`, `sqrt(max(1, rows / columns))` over the matrix the slot is
orthogonalised as, or `Rms`, `0.2 sqrt(max(rows, columns))`. `MuonOptions` defaults to a rate of
0.02, a momentum of 0.95 with Nesterov, no weight decay, five rounds of `polar_express` and the
aspect scale. `check_muon_options` refuses a momentum outside [0, 1), Nesterov without momentum,
a negative weight decay and no round. The state of a slot is `<parameter>.momentum`. A training
file names it `"type": "muon"` with the keys `learning_rate`, `momentum`, `nesterov`,
`weight_decay`, `decay_all`, `orthogonalizer`, `ns_steps`, `scale`, `gradient_transforms` and
`clip_norm`. `tests/core/optim/test_orthogonalizer.cpp` and `test_muon.cpp` compare the rounds
and the step with the published rule in double.

## An optimizer made of parts

`CompositeOptimizer` holds the slots of a model and a list of parts, each an `Optimizer` over
some of them; `make` refuses a slot that is in no part or in two. One update records the loss
scaler's screens and the gradient transforms of the composite once, over every slot, and then
the update of each part in part order, so the parts are one recording and one compiled step.
A part reads the step count, the loss scale, the overflow flag and the clip factor of the
composite, and states no loss scaler, transform or clip of its own; `Optimizer::attach_part`
refuses one that does, one that has already stepped and one that is already held.

`learning_rate()` of a composite is a factor, 1 until set: `set_learning_rate(f)` gives each part
`f` times the rate it was made with. A rate schedule over a composite therefore states the
factor, and each part its own rate. `type_name()` is `composite(<type>:<slots>,...)@` followed by
sixteen hexadecimal digits of a digest over the type, the slot count and the slot names of every
part in part order, so `check_state_owner` refuses the run state of another composition or
another routing. The parts are spelled while their list fits in 96 characters and the rest are
counted as `+N`, and a part that is itself a composite is spelled `composite:<slots>`; the name
therefore never exceeds `K_COMPOSITE_NAME_LIMIT`, 160 characters, which is within the 256 a run
checkpoint gives the owner of its run state. The state tensors keep the names of the parts' own,
which are the names a run of each part alone writes.

A training file names it `"type": "composite"` with `parts`, a list in which each entry holds an
`optimizer` section and the rule that routes slots to it:

| Key of a part | Default | Takes a slot when |
| --- | --- | --- |
| `match` | `*` | its name matches the pattern, as `matches_name_pattern` reads one |
| `exclude` | none | its name matches none of the listed patterns |
| `min_rank` | 0 | its layer shape has at least that many extents, `slot_layer_rank` |

`route_slots` gives a slot to the first part whose rule takes it and refuses a slot no part takes
and a part that takes none. Beside `parts` the composite accepts `learning_rate`, its factor,
and `gradient_transforms` and `clip_norm`, which act on every slot. `make_composite` builds each
part through a `PartFactory`; `make_composite_of_rows` passes `make_optimizer`, so a part is any
row of `K_OPTIMIZER_REGISTRY`. `tests/core/optim/test_slot_router.cpp` and
`test_composite_optimizer.cpp` cover the routing and the composite against its parts run apart.

## Parameter groups

A `ParameterGroup` changes the step size and the weight decay of the slots that name it.
`ParameterSlot::group_id` names the group of a slot, 0 by default, and `AdamW::make`, `SGD::make`
and `make_optimizer` take the list of groups as their last argument. An optimizer built without
one holds a single group that changes nothing, so `Optimizer::groups()` is never empty.

| Field | Default | Effect on the slots of the group |
| --- | --- | --- |
| `lr_scale` | 1 | The step size is `learning_rate() * lr_scale`; 0 freezes the group |
| `warmup_from_step`, `warmup_steps` | 0, 0 | With `warmup_steps` above 0, the step size is `warmup_initial_lr` before update `warmup_from_step` and moves linearly to the group's rate over `warmup_steps` updates (`warmup_factor`) |
| `warmup_initial_lr` | 0 | The absolute step size the warmup starts from |
| `warmup_momentum` | none | While set, the momentum, `beta1` of AdamW, ADOPT, LAMB and Lion, climbs from it to the optimizer's over the same updates |
| `override_decay`, `weight_decay` | false, 0 | While `override_decay` is set, `weight_decay` replaces the optimizer's own |
| `decay_scale` | 1 | Multiplies whichever weight decay applies |
| `decays` | true | False decays no slot of the group, whatever `ParameterSlot::decays` says |

A slot decays when the optimizer's `decay_all` is set, or when both its own `decays` and its
group's are. `check_parameter_group` refuses a negative or non-finite `lr_scale`, `weight_decay`,
`warmup_initial_lr` or `decay_scale` and a `warmup_momentum` outside [0, 1).
`Optimizer::takes_momentum_warmup` says whether an optimizer reads a momentum: every one here
does except the schedule-free ones, SGD only with a positive momentum, and `make_optimizer` refuses a `warmup_momentum` for one
that does not. `check_slot_groups` refuses a slot whose `group_id` names no group; both run in `make` before
anything is allocated.

The scalar buffer of an optimizer holds one tuple per group, in group order: nine scalars for
AdamW and seven for SGD. `write_step_scalars` fills every tuple before each replay through
`StepScalars::write_at`, and the update of a slot is recorded with a view of its group's
tuple. `StepScalars` keeps each scalar as the double it was given and rounded once to float32: a
kernel over float64 elements reads the first, every other kernel the second. A rate of 0.1 is
therefore 0.1 in double for a float64 slot, and a float32 update reads no double, which a device
without float64 could not run. A rate set with `set_learning_rate`, by a schedule or by hand, therefore reaches every
group scaled, with the step compiled once and the kernels unchanged.

`ParameterSlot::original_shape` carries the shape a parameter has in its layer, and
`unit_axis` the axis of that shape its units lie along. `MuSGD` reads the shape to find its
matrices, and the transforms that work by unit read both.
`tests/core/optim/test_optimizer.cpp` covers the groups for both optimizers and both kernels.

## Gradient transforms

A `GradientTransform` rewrites the gradients of the slots it was made over, or states a factor
for the update to apply. An optimizer holds a `GradientTransformChain` and records it between
its overflow screens and its updates, so one compiled step carries the transforms and the host
reads nothing back. `Optimizer::add_gradient_transform` appends one, and
`gradient_transforms()` reads the chain. A transform is made over the optimizer's own slots,
`Optimizer::parameters()`, since those tensors are the ones the update reads.

| Type in a training file | Class | Keys | What one step does |
| --- | --- | --- | --- |
| `zero_nans` | `ZeroNonFinite` | none | Writes 0 over each element that is NaN or infinite |
| `clip_by_value` | `ClipByValue` | `limit` | Holds each element inside `[-limit, limit]` |
| `clip_by_block_rms` | `ClipByBlockRMS` | `threshold` | Scales a gradient whose root mean square is over `threshold` down to it, slot by slot |
| `adaptive_grad_clip` | `AdaptiveGradientClip` | `clipping`, `eps` (1e-3) | Scales each unit whose gradient norm is over `clipping * max(weight norm, eps)` down to that bound |
| `centralize` | `GradientCentralization` | none | Takes the mean of each unit off its elements |
| `clip_by_global_norm` | `ClipByGlobalNorm` | `max_norm` | Folds the norm over every gradient into the factor the update multiplies by |

A training file lists them under the optimizer's `gradient_transforms`, an array of objects
that each state a `type` and that type's keys, and `apply_gradient_keys` adds them in the order
written. A key that is required and absent, a key the type does not have and an unknown type are
refused with the position of the entry.

A unit is one slice of a parameter along `ParameterSlot::unit_axis` of its layer shape: a row
of a `Linear` weight `[out, in]`, a filter of a convolution kernel `[out, kh, kw, in]`, and a
channel of a depthwise kernel `[kh, kw, C]`, whose unit axis is its last. `unit_layout_of`
returns the unit count, the elements behind the axis and the fan, the elements of one unit. A
parameter of one axis is a single unit to `AdaptiveGradientClip`, and
`GradientCentralization` leaves it alone, as it leaves a unit of one element, which is its own
mean.

Every bound is stated for the gradient with the loss scale taken out. A transform is handed
`1 / loss scale` in `before_replay` and compares or clamps with it, so the same file trains
with and without loss scaling. `ZeroNonFinite` is recorded behind the overflow screens, so a
loss scaler still sees and skips a step that overflowed; without a scaler the transform keeps a
NaN out of the moment buffers.

`ClipByGlobalNorm` is the last transform of a chain. Its factor is applied inside the fused
update kernel, so a transform added behind it would not see a clipped gradient;
`add_gradient_transform` refuses that, and refuses the clip on a separate-kernel optimizer. A
transform keeps no state between steps, and a checkpoint holds nothing of it.

`tests/core/optim/test_gradient_transform_registry.cpp` runs the six in one chain against the
same arithmetic in double precision, and one file per header tests each transform alone.

## Clipping by global norm

`Optimizer::enable_gradient_clip(max_norm)` appends a `ClipByGlobalNorm` to the chain and
hands its `GradientClip` out through `gradient_clip()`. The optimizer then
records, in front of its updates, one `nrm2` per gradient and one task that folds the norms
into a one-element factor: `max_norm / norm` when the norm over every gradient is above
`max_norm`, and 1 otherwise. Each fused update declares a read of that factor and multiplies
its gradient by it, so the device orders the three stages and the host reads nothing back.
`max_norm` is a step scalar: `set_clip_norm` sets the norm of the next update, and the step is
compiled once. Under loss scaling the norm is that of the unscaled gradient.

An optimizer without a clip records no task for it and its kernels are the ones it had. A
separate-kernel optimizer refuses a clip, and so do gradients of more than one element type.
A training file states the norm as `optimizer.clip_norm`; the key left out means no clip.
The key and a `clip_by_global_norm` entry spell the same transform, so a file states one of
them. A second `enable_gradient_clip` is refused; `set_clip_norm` is how the norm changes.
`GradientClip::applied_scale()` reads the factor of the last update. The folding task squares
each gradient's norm, so a norm above the square root of the largest float gives a factor of 0.
`tests/core/optim/test_gradient_clip.cpp` covers both optimizers, the checks of the norm and the kernel, and the key.

The folding task is recorded as `sushiai.optim.clip_scale`. Its identity is
`Ops::K_CLIP_SCALE`, a row of `Ops::K_ALL` declared through `Ops::step_op`: no graph node carries it.

## A step that overflows

`LossScaler::record_screens` records one `count_nonfinite` reduction per gradient and then one
task that sums those counts into a single int64 element, `LossScaler::overflow()`. Each fused
update declares a read of that element and returns before it touches its parameter or its state
when the element is not zero. The total reads every count and every update reads the total, so
the device orders each update after every screen of the step. One non-finite gradient element
therefore leaves every parameter, every moment and every momentum buffer of the step as it was,
with or without a clip norm.

`LossScaler::after_replay` reads the one element back, multiplies the scale by `backoff`, 0.5 unless
stated, on a non-zero count and leaves the optimizer's step count where it was. A scale the factor
would take below its minimum stays as it is. An optimizer without a scaler declares no such
read and records no such task.

The totalling task is recorded as `sushiai.optim.overflow_total`. Its identity is
`Ops::K_OVERFLOW_TOTAL`, declared through `Ops::step_op` like the clip's.
`tests/layers/train/test_trainer/test_loss_scaling.cpp` covers the skip for AdamW and both SGD
kernels.

## Gradients summed over several replays

`GradientAccumulator::make` allocates one zeroed sum per slot, of the shape and element type of
the slot's gradient. The accumulator has two recorders, and each goes into a step of its own;
`make_summing()` gives a further summing recorder for each other step that adds to the same sums.

| Recorder | Records, per gradient | Around a replay |
| --- | --- | --- |
| `summing()` | `sum += gradient`, an `axpy` of `SushiBLAS::BLASOps` | counts the replay in `pending()` afterwards |
| `releasing()` | `gradient = sum * factor`, then `sum = 0`, as `sushiai.optim.step_release` | writes the factor before, sets `pending()` to 0 afterwards |

`make` takes a `GradientReduction`: `Mean`, the default, makes the factor `1 / pending()`, for a loss
that averages over its batch, and `Sum` makes it 1, for a loss that grows with its batch, so the
update reads what one batch of `pending()` times the images would have given. The release writes the
result over the gradient tensor itself, so an optimizer, a clip and a loss
scaler recorded behind it read the gradients of their slots as they do in any step. The factor
lives in a one-element `StepScalars`, which the release kernel reads at every replay: a release
over three replays and one over four run the same compiled task. A release with nothing summed
stops the process, and so does a second step that records either recorder. The release is the
one task of the two with an identity of its own, `Ops::K_STEP_RELEASE`, declared with
`Ops::step_op`.
`Train::MicroBatchStep` places the two recorders;
`tests/core/optim/test_gradient_accumulator.cpp` covers the sums, both reductions and the count.

## A running average of the weights

`WeightEMA::make` takes the tensors to follow as `EMASlot`s, a name and a live tensor each,
allocates a shadow per slot and copies the tensor into it. The average is a `Graph::StepRecorder`:
recorded behind the optimizer of a step, it records one `sushiai.optim.ema` task per slot
(`Ops::K_EMA_UPDATE`, declared with `Ops::step_op`) that moves the shadow towards the tensor by a
share, `shadow += share * (tensor - shadow)`. The share lives in a one-element `StepScalars` that
`before_replay` writes, so every update replays the same compiled task. `ema_weight_at` is the
share of the next update:

| `EMAOptions` | Share of followed update t |
| --- | --- |
| `swa_mode` false | 0 unless t is a multiple of `update_every`; else 1 - d(n), with n = t / `update_every` and d(n) = `decay` * (1 - exp(-n / `warmup_tau`)), or `decay` when `warmup_tau` is 0 |
| `swa_mode` true | 0 up to `swa_start_step` and between two multiples of `update_every` after it; else 1 / n for the n-th averaged update, which makes the shadow their uniform mean |

A share of 0 leaves the shadow as it is, and a share of 1 writes the tensor over it exactly. An
average made with an `UpdateGate`, the interface a `LossScaler` implements, reads the step's
overflow count through it: a step the gate skips leaves every shadow untouched and `followed()`
does not count it.

`WeightEMA` is a `RunStateKeeper`. `append_run_state` lists each shadow as `ema.<name>` and the
count of followed updates as `ema.updates`; `restore_run_scalars` takes the count back.
`IO::save_run_checkpoint` and `IO::load_run_checkpoint` take a list of keepers, which is how a
resumed run goes on with the average it saved. `restart(backend)` copies the tensors into the
shadows again and zeroes the count, for a caller that initialises the weights after `make`.

`WeightEMA` is an `EvaluationWeights` as well. `enter_evaluation(backend)` swaps the contents of
every shadow and its tensor, so the model holds the averaged weights, and
`leave_evaluation(backend)` swaps them back; a replay, a restart and a run-state listing between
the two are refused, and so are a second entry and an exit without an entry.
`with_evaluation_weights(weights, backend, work)` runs work between the two calls, leaves the
evaluation when the work fails, and returns the failure of the work first; a null pointer runs the
work alone, which is how a caller serves a run with and without an average through one path.

`read_ema_section` reads the `ema` value of a training file into `EMAOptions`, and
`describe_ema` returns the one-line text a program prints for them. The file the averaged weights
are written to is the `averaged_weights` key of the training file, which `core/config` reads.

| Key of `ema` | Default | Meaning |
| --- | --- | --- |
| `decay` | 0.9999 | The decay the average rises to, in (0, 1) |
| `warmup_tau` | 2000 | The averaged updates over which the decay rises; 0 holds it at `decay` |
| `update_every` | 1 | The followed updates between two averaged ones |
| `swa_mode` | false | `true` keeps the uniform mean in place of the exponential average |
| `swa_start_step` | 0 | The updates a uniform mean leaves out at its start |

`tests/core/optim/test_weight_ema.cpp` and `test_weight_ema_section.cpp` cover both.

## The loss scaling of a training file

`read_loss_scaling` reads the `loss_scaling` member of the `precision` value of a training file
into `LossScaleOptions`, or into nothing for a run that scales no loss. It takes the member as
`Graph::PrecisionSection::loss_scaling` holds it, and whether the run narrows an operation.

| The member is | The run |
| --- | --- |
| absent | scales its loss with the default options when it narrows, and scales none otherwise |
| `true` | scales its loss with the default options |
| `false` | scales no loss |
| an object | scales its loss with the options the object states over the defaults |

An object may state `initial`, `growth`, `backoff`, `minimum` and `maximum` as numbers and
`growth_interval` as a positive whole number; each fills the option of its name. The reader runs
`LossScaleState::make` over the result, so a scale that is no power of two or a floor above the
ceiling is refused when the file is read. A member of another kind, a key the object does not
have and a refused option are each `InvalidDescription` naming `precision 'loss_scaling'`.
