/**************************************************************************/
/* graph_kernels.hpp                                                      */
/**************************************************************************/
/*                          This file is part of:                         */
/*                                 SushiAI                                */
/*                 https://github.com/SushiSystems/SushiAI                */
/*                         https://sushisystems.io                        */
/**************************************************************************/
/* Copyright (c) 2026-present Mustafa Garip & Sushi Systems               */
/*                                                                        */
/* Licensed under the Apache License, Version 2.0 (the "License"); you    */
/* may not use this file except in compliance with the License. You may   */
/* obtain a copy of the License at                                        */
/*                                                                        */
/*     https://www.apache.org/licenses/LICENSE-2.0                        */
/*                                                                        */
/* Unless required by applicable law or agreed to in writing, software    */
/* distributed under the License is distributed on an "AS IS" BASIS,      */
/* WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or        */
/* implied. See the License for the specific language governing           */
/* permissions and limitations under the License.                         */
/**************************************************************************/

/**
 * @file graph_kernels.hpp
 * @brief Declares the SYCL graph-lowering kernel launchers exported by sushiai_device.
 * @author Mustafa Garip
 */

#pragma once

#include <array>
#include <cstdint>

#include <cstddef>
#include <SushiRuntime/core/operation_id.hpp>
#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiAI/device_kernels/export.hpp>

namespace SushiAI
{
    namespace DeviceKernels
    {
        /** @brief Records an in-place scale of @p target by a one-element runtime @p factor. */
        SA_DEVICE_API void record_dynamic_scale(SushiBLAS::TaskRecorder& recorder,
                                                SushiBLAS::Tensor& target,
                                                const SushiBLAS::Tensor& factor,
                                                const char* task_name,
                                                SushiRuntime::OperationID op_id);

        /** @brief Records a GEMM fused with a per-column bias epilogue. */
        SA_DEVICE_API void record_gemm_bias(SushiBLAS::TaskRecorder& recorder,
                                            const SushiBLAS::Tensor& a,
                                            const SushiBLAS::Tensor& b,
                                            const SushiBLAS::Tensor& bias,
                                            SushiBLAS::Tensor& c,
                                            SushiBLAS::Core::Transpose trans_a,
                                            SushiBLAS::Core::Transpose trans_b,
                                            const char* task_name,
                                            SushiRuntime::OperationID op_id);

        /** @brief Records a GEMM fused with per-column bias and ReLU epilogue. */
        SA_DEVICE_API void record_gemm_bias_relu(SushiBLAS::TaskRecorder& recorder,
                                                 const SushiBLAS::Tensor& a,
                                                 const SushiBLAS::Tensor& b,
                                                 const SushiBLAS::Tensor& bias,
                                                 SushiBLAS::Tensor& c,
                                                 SushiBLAS::Core::Transpose trans_a,
                                                 SushiBLAS::Core::Transpose trans_b,
                                                 const char* task_name,
                                                 SushiRuntime::OperationID op_id);

        /** @brief Records a GEMM fused with per-column bias and logistic sigmoid epilogue. */
        SA_DEVICE_API void record_gemm_bias_sigmoid(SushiBLAS::TaskRecorder& recorder,
                                                    const SushiBLAS::Tensor& a,
                                                    const SushiBLAS::Tensor& b,
                                                    const SushiBLAS::Tensor& bias,
                                                    SushiBLAS::Tensor& c,
                                                    SushiBLAS::Core::Transpose trans_a,
                                                    SushiBLAS::Core::Transpose trans_b,
                                                    const char* task_name,
                                                    SushiRuntime::OperationID op_id);

        /** @brief Records a GEMM fused with per-column bias and tanh epilogue. */
        SA_DEVICE_API void record_gemm_bias_tanh(SushiBLAS::TaskRecorder& recorder,
                                                 const SushiBLAS::Tensor& a,
                                                 const SushiBLAS::Tensor& b,
                                                 const SushiBLAS::Tensor& bias,
                                                 SushiBLAS::Tensor& c,
                                                 SushiBLAS::Core::Transpose trans_a,
                                                 SushiBLAS::Core::Transpose trans_b,
                                                 const char* task_name,
                                                 SushiRuntime::OperationID op_id);

        /** @brief Records a GEMM fused with per-column bias, pre-activation spill and GELU. */
        SA_DEVICE_API void record_gemm_bias_gelu(SushiBLAS::TaskRecorder& recorder,
                                                 const SushiBLAS::Tensor& a,
                                                 const SushiBLAS::Tensor& b,
                                                 const SushiBLAS::Tensor& bias,
                                                 SushiBLAS::Tensor& c,
                                                 SushiBLAS::Tensor& aux,
                                                 SushiBLAS::Core::Transpose trans_a,
                                                 SushiBLAS::Core::Transpose trans_b,
                                                 const char* task_name,
                                                 SushiRuntime::OperationID op_id);

        /** @brief Records `out = (exp(a) - b) * alpha` in float64 or single precision. */
        SA_DEVICE_API void record_exp_sub_scale(SushiBLAS::TaskRecorder& recorder,
                                                SushiBLAS::Tensor& out,
                                                SushiBLAS::Tensor& a,
                                                SushiBLAS::Tensor& b,
                                                double alpha,
                                                bool use_float64,
                                                const char* task_name,
                                                SushiRuntime::OperationID op_id);

        /** @brief Records `dx = -exp(log_probs) * row_sums` broadcast along the leading axis. */
        SA_DEVICE_API void record_log_softmax_backward_scale(SushiBLAS::TaskRecorder& recorder,
                                                             const SushiBLAS::Tensor& row_sums,
                                                             SushiBLAS::Tensor& dx,
                                                             const char* task_name,
                                                             SushiRuntime::OperationID op_id);

        /** @brief Names what a fake quantisation kernel writes per entry. */
        enum class FakeQuantPart : std::uint8_t
        {
            Value, /**< (clamp(round(x/s)+z, q_min, q_max) - z) * s. */
            Mask,  /**< One where round(x/s)+z is inside the grid, else zero. */
            Step,  /**< The entry's learned step size gradient of Esser et al. */
        };

        /** @brief Records @p part of the fake quantisation of @p x by one scale per group. */
        SA_DEVICE_API void record_fake_quantize(SushiBLAS::TaskRecorder& recorder,
                                                const SushiBLAS::Tensor& x,
                                                const SushiBLAS::Tensor& scale,
                                                SushiBLAS::Tensor& out,
                                                FakeQuantPart part,
                                                bool leading,
                                                const std::array<double, 3>& grid,
                                                const char* task_name,
                                                SushiRuntime::OperationID op_id);

        /** @brief Records the causal mask select replacing masked scores with @p fill. */
        SA_DEVICE_API void record_causal_mask(SushiBLAS::TaskRecorder& recorder,
                                              const SushiBLAS::Tensor& scores,
                                              const SushiBLAS::Tensor& keep,
                                              SushiBLAS::Tensor& masked,
                                              double fill,
                                              const char* task_name,
                                              SushiRuntime::OperationID op_id);

        /** @brief Records the compensated-sum channel mean of a rank-2 `[rows, C]` view. */
        SA_DEVICE_API void record_batchnorm_channel_mean(SushiBLAS::TaskRecorder& recorder,
                                                         const SushiBLAS::Tensor& rows,
                                                         SushiBLAS::Tensor& result,
                                                         const char* task_name,
                                                         SushiRuntime::OperationID op_id);

        /** @brief Records `(x - mean)^2` broadcast across trailing channel axis into @p y. */
        SA_DEVICE_API void record_batchnorm_squared_deviation(SushiBLAS::TaskRecorder& recorder,
                                                              const SushiBLAS::Tensor& x,
                                                              const SushiBLAS::Tensor& mean,
                                                              SushiBLAS::Tensor& y,
                                                              const char* task_name,
                                                              SushiRuntime::OperationID op_id);

        /** @brief Records the NHWC batch-normalization apply kernel writing @p y and @p inv_std. */
        SA_DEVICE_API void record_batchnorm_apply(SushiBLAS::TaskRecorder& recorder,
                                                  const SushiBLAS::Tensor& x,
                                                  const SushiBLAS::Tensor& mean,
                                                  const SushiBLAS::Tensor& variance,
                                                  const SushiBLAS::Tensor& gamma,
                                                  const SushiBLAS::Tensor& beta,
                                                  SushiBLAS::Tensor& y,
                                                  SushiBLAS::Tensor& inv_std,
                                                  std::size_t channels,
                                                  double epsilon);

        /** @brief Records the NHWC batch-normalization backward `dy * x_hat` product kernel. */
        SA_DEVICE_API void record_batchnorm_backward_product(SushiBLAS::TaskRecorder& recorder,
                                                             const SushiBLAS::Tensor& dy,
                                                             const SushiBLAS::Tensor& x,
                                                             const SushiBLAS::Tensor& mean,
                                                             const SushiBLAS::Tensor& inv_std,
                                                             SushiBLAS::Tensor& dx,
                                                             std::size_t channels);

        /** @brief Records the NHWC batch-normalization backward input gradient kernel. */
        SA_DEVICE_API void record_batchnorm_backward_dx(SushiBLAS::TaskRecorder& recorder,
                                                        const SushiBLAS::Tensor& dy,
                                                        const SushiBLAS::Tensor& x,
                                                        const SushiBLAS::Tensor& gamma,
                                                        const SushiBLAS::Tensor& mean,
                                                        const SushiBLAS::Tensor& inv_std,
                                                        const SushiBLAS::Tensor& dgamma,
                                                        const SushiBLAS::Tensor& dbeta,
                                                        SushiBLAS::Tensor& dx,
                                                        std::size_t channels,
                                                        double negative_inverse_rows);

        /** @brief Records `(x - mean)^2 + epsilon` broadcast along the leading axis into @p y. */
        SA_DEVICE_API void record_layer_norm_deviation(SushiBLAS::TaskRecorder& recorder,
                                                       const SushiBLAS::Tensor& x,
                                                       const SushiBLAS::Tensor& mean,
                                                       SushiBLAS::Tensor& y,
                                                       double epsilon,
                                                       const char* task_name,
                                                       SushiRuntime::OperationID op_id);

        /** @brief Records `(x - mean) * inv_std * gamma + beta` broadcast into @p y. */
        SA_DEVICE_API void record_layer_norm_apply(SushiBLAS::TaskRecorder& recorder,
                                                   const SushiBLAS::Tensor& x,
                                                   const SushiBLAS::Tensor& mean,
                                                   const SushiBLAS::Tensor& inv_std,
                                                   const SushiBLAS::Tensor& gamma,
                                                   const SushiBLAS::Tensor& beta,
                                                   SushiBLAS::Tensor& y,
                                                   const char* task_name,
                                                   SushiRuntime::OperationID op_id);
    } // namespace DeviceKernels
} // namespace SushiAI
