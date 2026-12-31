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
#include <SushiRuntime/core/span.hpp>
#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiBLAS/geometry/convolution_activation.hpp>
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

        /**
         * @brief Names what a batch normalisation computes from an input:
         *        `activation((x - mean) * inv_std * gamma + beta)`, each per channel.
         */
        struct BatchNormTerms
        {
            const SushiBLAS::Tensor& mean;    /**< The mean of each channel. */
            const SushiBLAS::Tensor& inv_std; /**< One over the deviation of each channel. */
            const SushiBLAS::Tensor& gamma;   /**< The scale of each channel. */
            const SushiBLAS::Tensor* beta;    /**< The shifts; a gradient of Identity needs none. */
            SushiBLAS::Spatial::ConvolutionActivation activation{}; /**< What follows the shift. */
        };

        /**
         * @brief Records one pass over the NHWC @p x that writes the mean, the biased variance and
         *        `1 / sqrt(variance + epsilon)` of each channel.
         * @pre @p x is contiguous.
         */
        SA_DEVICE_API void record_batchnorm_statistics(SushiBLAS::TaskRecorder& recorder,
                                                       const SushiBLAS::Tensor& x,
                                                       double epsilon,
                                                       SushiBLAS::Tensor& mean,
                                                       SushiBLAS::Tensor& variance,
                                                       SushiBLAS::Tensor& inv_std,
                                                       const char* task_name,
                                                       SushiRuntime::OperationID op_id);

        /** @brief Records the result of @p terms over the NHWC @p x into @p y. */
        SA_DEVICE_API void record_batchnorm_apply(SushiBLAS::TaskRecorder& recorder,
                                                  const SushiBLAS::Tensor& x,
                                                  const BatchNormTerms& terms,
                                                  SushiBLAS::Tensor& y,
                                                  const char* task_name);

        /**
         * @brief Records one pass over @p dy, the gradient of what @p terms gives for @p x, that
         *        writes the gradients of the scales and of the shifts.
         * @pre @p dy and @p x are contiguous.
         */
        SA_DEVICE_API void record_batchnorm_gradient_sums(SushiBLAS::TaskRecorder& recorder,
                                                          const SushiBLAS::Tensor& dy,
                                                          const SushiBLAS::Tensor& x,
                                                          const BatchNormTerms& terms,
                                                          SushiBLAS::Tensor& dgamma,
                                                          SushiBLAS::Tensor& dbeta,
                                                          const char* task_name,
                                                          SushiRuntime::OperationID op_id);

        /** @brief Records the gradient of @p x from what record_batchnorm_gradient_sums() wrote. */
        SA_DEVICE_API void record_batchnorm_backward_dx(SushiBLAS::TaskRecorder& recorder,
                                                        const SushiBLAS::Tensor& dy,
                                                        const SushiBLAS::Tensor& x,
                                                        const BatchNormTerms& terms,
                                                        const SushiBLAS::Tensor& dgamma,
                                                        const SushiBLAS::Tensor& dbeta,
                                                        SushiBLAS::Tensor& dx,
                                                        const char* task_name);

        /** @brief Holds one tensor a blend moves towards another. */
        struct BlendSlot
        {
            SushiBLAS::Tensor* target = nullptr;       /**< Moved in place. */
            const SushiBLAS::Tensor* source = nullptr; /**< Of the target's shape and type. */
            double kept = 1.0;                         /**< The weight of what the target holds. */
            double added = 0.0;                        /**< The weight of the source. */
        };

        /**
         * @brief Records `target = kept * target + added * source` for every slot, in the order
         *        given, several slots to a task; a target kept by 0 is not read.
         * @return How many tasks were recorded.
         */
        SA_DEVICE_API std::size_t record_blends(SushiBLAS::TaskRecorder& recorder,
                                                SushiRuntime::span<const BlendSlot> slots,
                                                const char* task_name,
                                                SushiRuntime::OperationID op_id);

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
