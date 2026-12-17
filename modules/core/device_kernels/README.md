# core/device_kernels

Internal shared-library boundary (`SushiAI::device`, `sushiai_device`) holding SushiAI's eight SYCL
device kernel translation units so device linking runs once per build instead of once per
executable.

## Owns

- `<SushiAI/device_kernels/export.hpp>`: `SA_DEVICE_API` symbol visibility macro.
- `<SushiAI/device_kernels/graph_kernels.hpp>`: stateless device-kernel launchers invoked by
  `core/graph` lowering (`elementwise`, `fused`, `loss`, `mask`, `norm`).
- `<SushiAI/device_kernels/optim_kernels.hpp>`: stateless device-kernel launchers invoked by
  `core/optim` (`AdamW`, `GradientClip`, `SGD`).
- `sushiai_device`: shared library target (`SushiAI::device`) with `PRIVATE` SYCL device link flags.

## Depends on

- Public: `SushiBLAS::sushiblas`, `SushiRuntime::core`, `SushiRuntime::api`.
- Private: `SushiBLAS::device_code`.
- No dependency on any other SushiAI module.

## Entry points

- `SushiAI::DeviceKernels::record_dynamic_scale`
- `SushiAI::DeviceKernels::record_gemm_bias`, `record_gemm_bias_relu`, `record_gemm_bias_sigmoid`,
  `record_gemm_bias_tanh`, `record_gemm_bias_gelu`, `record_exp_sub_scale`
- `SushiAI::DeviceKernels::record_log_softmax_backward_scale`, `record_causal_mask`
- `SushiAI::DeviceKernels::record_batchnorm_*`, `record_layer_norm_*`
- `SushiAI::DeviceKernels::record_adamw_fused_slot`, `record_gradient_clip_scale`,
  `record_sgd_fused_plain`, `record_sgd_fused_momentum`
