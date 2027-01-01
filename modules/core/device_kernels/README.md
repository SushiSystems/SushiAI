# core/device_kernels

Internal shared-library boundary (`SushiAI::device`, `sushiai_device`) holding SushiAI's SYCL
device kernel translation units, the `*_kernels.cpp` files of `source/`, so device linking runs
once per build instead of once per executable.

## Owns

- `<SushiAI/device_kernels/export.hpp>`: `SA_DEVICE_API` symbol visibility macro.
- `<SushiAI/device_kernels/graph_kernels.hpp>`: stateless device-kernel launchers invoked by
  `core/graph` for its lowering rows and for `BufferUpdateRecorder`.
- `<SushiAI/device_kernels/assignment_kernels.hpp>`: stateless device-kernel launchers invoked by
  `vision/training`, which give each anchor of a detection head its ground-truth box.
- `<SushiAI/device_kernels/detection_loss_kernels.hpp>`: stateless device-kernel launchers invoked
  by `core/graph`, which sum the terms of an anchor-free detection loss and write their gradients.
- `<SushiAI/device_kernels/detection_decode_kernels.hpp>`: stateless device-kernel launchers invoked
  by `core/graph`, which turn the outputs of a detection head into boxes, scores and best rows.
- `<SushiAI/device_kernels/optim_kernels.hpp>`: stateless device-kernel launchers invoked by
  `core/optim` (the optimizers, `AgreementMask`, `GradientAccumulator`, `GradientClip`, the
  gradient transforms, `LossScaler`, `MuonDirection` and `WeightEMA`).
- `<SushiAI/device_kernels/step_scalar_view.hpp>`: `StepScalarView`, the address an update kernel reads
  the scalars of a step from; it holds a float32 and a float64 copy and reads the one of the
  element type.
- `sushiai_device`: shared library target (`SushiAI::device`) with `PRIVATE` SYCL device link flags.

## Depends on

- Public: `SushiBLAS::sushiblas`, `SushiRuntime::core`, `SushiRuntime::api`.
- Private: `SushiBLAS::device_code`.
- No dependency on any other SushiAI module.

## Entry points

- `SushiAI::DeviceKernels::record_dynamic_scale`
- `SushiAI::DeviceKernels::record_gemm_bias`, `record_gemm_bias_relu`, `record_gemm_bias_sigmoid`,
  `record_gemm_bias_tanh`, `record_gemm_bias_gelu`, `record_exp_sub_scale`
- `SushiAI::DeviceKernels::record_log_softmax_backward_scale`, `record_causal_mask`, `record_fake_quantize`
- `SushiAI::DeviceKernels::record_batchnorm_statistics`, `record_batchnorm_apply`,
  `record_batchnorm_gradient_sums`, `record_batchnorm_backward_dx`, over the tensors
  `BatchNormTerms` names; `record_layer_norm_*`
- `SushiAI::DeviceKernels::record_free_box_loss` and `record_free_box_loss_backward`, over the
  tensors `FreeBoxOperands` names; `record_logistic_loss` and `record_logistic_loss_backward`
- `SushiAI::DeviceKernels::record_free_box_decode`, `record_anchor_decode` over
  `AnchorSlotGeometry`, and `record_top_rows`
- `SushiAI::DeviceKernels::record_blends`, over `BlendSlot`: running statistics moved towards those
  of a batch
- `SushiAI::DeviceKernels::record_prediction_decode`, `record_candidate_lists`,
  `record_candidate_picks`, `record_contest_settling`, `record_owner_metrics`,
  `record_target_scores`, `record_score_divisor`, `record_class_leaf`, `record_image_weight_leaf`,
  `record_box_leaves`, `record_distance_leaves`, `record_distribution_leaf`: the assignment of an
  anchor-free head, over the tensors `AssignmentState` names
- `SushiAI::DeviceKernels::record_adamw_fused_slot`, `record_gradient_clip_scale`,
  `record_global_overflow_reduce`, `record_sgd_fused_plain` and `record_sgd_fused_momentum` over
  `SGDSlot`
- `SushiAI::DeviceKernels::record_release_mean`, `record_ema_slot`
- `SushiAI::DeviceKernels::record_muon_momentum`, `record_muon_normalise`, `record_muon_apply`,
  `record_lion_fused_slot`, `record_adopt_fused_slot`
- `SushiAI::DeviceKernels::record_lamb_direction`, `record_lamb_ratio`, `record_lamb_apply`
- `SushiAI::DeviceKernels::record_schedule_free_adamw_slot`, `record_schedule_free_sgd_slot`
- `SushiAI::DeviceKernels::record_sharpness_weighted`, `record_sharpness_scale`,
  `record_sharpness_ascent`: SAM's perturbation
- `SushiAI::DeviceKernels::record_agreement_mask`, `record_agreement_scale`,
  `record_adamw_cautious_slot` with its `AdamWCaution`
- `SushiAI::DeviceKernels::record_gradient_zero`, `record_gradient_clamp`,
  `record_gradient_block_rms`: the elementwise gradient transforms
- `SushiAI::DeviceKernels::record_unit_norms`, `record_unit_means`, `record_unit_clip`,
  `record_unit_centre`: the transforms that work on one slice of a parameter along its unit
  axis, with `UnitClipScalar` naming the scalars of the clip
- `SushiAI::DeviceKernels::AdamWScalar`, `SGDScalar`, `MuonScalar`, `LambScalar`, `ScheduleFreeScalar`,
  `LionScalar`, `AdoptScalar`:
  the index of
  each scalar an update kernel reads from the tuple its caller writes

## The box terms of a detection level in one kernel a pass

`record_free_box_loss` folds the anchors of a level once. An anchor with a box takes the softmax of
its bins, the box those bins stand for, the CIoU of that box with the assigned one and the cross
entropy of the bins; an anchor without a box reads its mask and stops, and most of a batch's anchors
have none. `record_free_box_loss_backward` runs the same arithmetic on numbers that carry their
derivatives by the four corners (`source/dual_number.hpp`), so the CIoU is written once, in
`source/free_box_terms.hpp`, and its gradient cannot part from it. The weight of the aspect term is
a constant of that derivative, as Zheng et al. (2020) take it.

## The largest values of a row in one work-group

`record_top_rows` gives each row one work-group of up to 256 items, each of which holds a part of the
row. A value is ranked as an integer that orders as the value does. The group finds the cut, the
largest rank that K values reach, one bit at a time in 32 counts, then takes every value above it and
fills the places left with the first values equal to it. Two scans give each item the place it writes
from, so the positions come out in ascending order and no value is moved.

## Batch normalisation in two kernels a pass

`record_batchnorm_statistics` reads the input once and gives each channel its mean, its biased
variance and its inverse deviation. Two sums of a channel, of its values and of their squares, are kept
as pairs of floats (`source/twin_sum.hpp`), so a mean far above the deviation leaves the variance its
digits: on values of 1024 plus or minus 1/4 the variance is exact to 4 roundoffs in FLOAT32.
`record_batchnorm_apply` then writes the normalised image, through a SiLU, a Mish or a leaky ReLU when
`BatchNormTerms::activation` names one.

The gradient takes two kernels as well: `record_batchnorm_gradient_sums` folds the gradients of the
scale and the shift, and `record_batchnorm_backward_dx` writes the input's. Behind an activation both
compute the normalised image again from the input and the saved statistics, so a step keeps no copy of
it. `source/channel_fold.hpp` runs either fold; it cuts a channel into parts over the device's groups as
`SushiBLAS::Reduce::plan_axis_split` says.

## Several tensors in one kernel

`source/slot_batch.hpp` moves the elements of up to sixteen tensors in one task. A small kernel costs 4
to 7 microseconds whatever its size on an RTX 3080 Ti, and a yolov8n step has 183 parameters and 114
running statistics. An element finds its slot in four comparisons. Slots join one task only when they
have one element type and none writes memory another one touches, so a target given twice is moved twice,
in order. SGD, MuSGD's descent and the running statistics go through it.

The rate, the momentum and the decay of a step lie in pinned host memory. Read there by every element,
they set the pace: the 3.2 million parameters of yolov8n took 2.4 ms, most of it on the bus. A batch
whose update names scalars (`K_SCALARS`) therefore submits two kernels. The first copies the scalars of
its slots into leased device memory, and the second updates the elements from there.
