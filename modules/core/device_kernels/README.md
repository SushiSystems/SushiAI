# core/device_kernels

Internal shared-library boundary (`SushiAI::device`, `sushiai_device`) holding SushiAI's SYCL
device kernel translation units, the `*_kernels.cpp` files of `source/`, so device linking runs
once per build instead of once per executable.

## Owns

- `<SushiAI/device_kernels/export.hpp>`: `SA_DEVICE_API` symbol visibility macro.
- `<SushiAI/device_kernels/graph_kernels.hpp>`: stateless device-kernel launchers invoked by
  `core/graph` lowering (`elementwise`, `fused`, `loss`, `mask`, `norm`, `quantize`).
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
- `SushiAI::DeviceKernels::record_batchnorm_*`, `record_layer_norm_*`
- `SushiAI::DeviceKernels::record_adamw_fused_slot`, `record_gradient_clip_scale`,
  `record_global_overflow_reduce`, `record_sgd_fused_plain`, `record_sgd_fused_momentum`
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
