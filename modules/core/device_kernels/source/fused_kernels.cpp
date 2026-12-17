/**************************************************************************/
/* fused_kernels.cpp                                                      */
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
 * @file fused_kernels.cpp
 * @brief Implements fused GEMM epilogue and exp-sub-scale SYCL launchers for sushiai_device.
 * @author Mustafa Garip
 */

#include <SushiAI/device_kernels/graph_kernels.hpp>

#include <array>
#include <cstdint>
#include <type_traits>
#include <SushiBLAS/arithmetic/safe_math.hpp>
#include <SushiBLAS/blas/dispatch.hpp>
#include <SushiBLAS/elementwise/dispatch.hpp>

namespace SushiAI
{
    namespace DeviceKernels
    {
        namespace
        {
            /** @brief Adds a per-column bias to the GEMM's result. */
            struct BiasEpilogue
            {
                /** @brief Returns @p value plus the bias of column @p col. */
                template<typename T>
                T operator()(T value, std::int64_t, std::int64_t col, const T* bias) const
                {
                    return value + bias[col];
                }
            };

            /** @brief Adds a per-column bias, then SushiBLAS's ReLU. */
            struct BiasReLUEpilogue
            {
                /** @brief Returns the ReLU of @p value plus the bias of column @p col. */
                template<typename T>
                T operator()(T value, std::int64_t, std::int64_t col, const T* bias) const
                {
                    const T y = value + bias[col];
                    return SushiBLAS::Dispatch::greater_than_zero(y) ? y : T(0);
                }
            };

            /** @brief Adds a per-column bias, then SushiBLAS's logistic sigmoid. */
            struct BiasSigmoidEpilogue
            {
                /** @brief Returns the sigmoid of @p value plus the bias of column @p col. */
                template<typename T>
                T operator()(T value, std::int64_t, std::int64_t col, const T* bias) const
                {
                    const T y = value + bias[col];
                    return T(1) / (T(1) + SushiBLAS::Dispatch::safe_exp(-y));
                }
            };

            /** @brief Adds a per-column bias, then SushiBLAS's tanh. */
            struct BiasTanhEpilogue
            {
                /** @brief Returns the tanh of @p value plus the bias of column @p col. */
                template<typename T>
                T operator()(T value, std::int64_t, std::int64_t col, const T* bias) const
                {
                    return SushiBLAS::Dispatch::safe_tanh(value + bias[col]);
                }
            };

            /** @brief Adds a per-column bias, stores the sum in a second buffer, then GELU. */
            struct BiasGELUSpillEpilogue
            {
                /// @brief Element distance between two rows of the buffer.
                std::int64_t aux_row_stride;

                /// @brief Element distance between two columns of the buffer.
                std::int64_t aux_col_stride;

                /** @brief Stores the biased @p value at (@p row, @p col) and returns its GELU. */
                template<typename T>
                T operator()(T value, std::int64_t row, std::int64_t col, const T* bias,
                             T* aux) const
                {
                    const T y = value + bias[col];

                    aux[row * aux_row_stride + col * aux_col_stride] = y;

                    const T y3 = y * y * y;
                    const T inner = T(0.7978845608028654) * (y + T(0.044715) * y3);
                    return T(0.5) * y * (T(1) + SushiBLAS::Dispatch::safe_tanh(inner));
                }
            };

            /** @brief Records `(exp(a) - b) * alpha` with the scalar captured in type @p Alpha. */
            template<typename Alpha>
            void launch_exp_sub_scale(SushiBLAS::TaskRecorder& recorder,
                                      const std::array<SushiBLAS::Tensor*, 3>& operands,
                                      Alpha alpha, const char* task_name,
                                      SushiRuntime::OperationID op_id)
            {
                SushiBLAS::Dispatch::execute_zip_inplace(
                    recorder, operands, task_name, op_id,
                    [alpha](auto& value, auto& logit, auto& target)
                    {
                        using T = std::decay_t<decltype(value)>;
                        value = (SushiBLAS::Dispatch::safe_exp(logit) - target)
                              * static_cast<T>(alpha);
                    });
            }
        } // namespace

        void record_gemm_bias(SushiBLAS::TaskRecorder& recorder,
                              const SushiBLAS::Tensor& a,
                              const SushiBLAS::Tensor& b,
                              const SushiBLAS::Tensor& bias,
                              SushiBLAS::Tensor& c,
                              SushiBLAS::Core::Transpose trans_a,
                              SushiBLAS::Core::Transpose trans_b,
                              const char* task_name,
                              SushiRuntime::OperationID op_id)
        {
            SushiBLAS::Dispatch::execute_gemm(
                recorder, a, b, c, trans_a, trans_b, 1.0, 0.0, task_name, op_id,
                SushiBLAS::Dispatch::gemm_epilogue(BiasEpilogue{}).reads(bias));
        }

        void record_gemm_bias_relu(SushiBLAS::TaskRecorder& recorder,
                                   const SushiBLAS::Tensor& a,
                                   const SushiBLAS::Tensor& b,
                                   const SushiBLAS::Tensor& bias,
                                   SushiBLAS::Tensor& c,
                                   SushiBLAS::Core::Transpose trans_a,
                                   SushiBLAS::Core::Transpose trans_b,
                                   const char* task_name,
                                   SushiRuntime::OperationID op_id)
        {
            SushiBLAS::Dispatch::execute_gemm(
                recorder, a, b, c, trans_a, trans_b, 1.0, 0.0, task_name, op_id,
                SushiBLAS::Dispatch::gemm_epilogue(BiasReLUEpilogue{}).reads(bias));
        }

        void record_gemm_bias_sigmoid(SushiBLAS::TaskRecorder& recorder,
                                      const SushiBLAS::Tensor& a,
                                      const SushiBLAS::Tensor& b,
                                      const SushiBLAS::Tensor& bias,
                                      SushiBLAS::Tensor& c,
                                      SushiBLAS::Core::Transpose trans_a,
                                      SushiBLAS::Core::Transpose trans_b,
                                      const char* task_name,
                                      SushiRuntime::OperationID op_id)
        {
            SushiBLAS::Dispatch::execute_gemm(
                recorder, a, b, c, trans_a, trans_b, 1.0, 0.0, task_name, op_id,
                SushiBLAS::Dispatch::gemm_epilogue(BiasSigmoidEpilogue{}).reads(bias));
        }

        void record_gemm_bias_tanh(SushiBLAS::TaskRecorder& recorder,
                                   const SushiBLAS::Tensor& a,
                                   const SushiBLAS::Tensor& b,
                                   const SushiBLAS::Tensor& bias,
                                   SushiBLAS::Tensor& c,
                                   SushiBLAS::Core::Transpose trans_a,
                                   SushiBLAS::Core::Transpose trans_b,
                                   const char* task_name,
                                   SushiRuntime::OperationID op_id)
        {
            SushiBLAS::Dispatch::execute_gemm(
                recorder, a, b, c, trans_a, trans_b, 1.0, 0.0, task_name, op_id,
                SushiBLAS::Dispatch::gemm_epilogue(BiasTanhEpilogue{}).reads(bias));
        }

        void record_gemm_bias_gelu(SushiBLAS::TaskRecorder& recorder,
                                   const SushiBLAS::Tensor& a,
                                   const SushiBLAS::Tensor& b,
                                   const SushiBLAS::Tensor& bias,
                                   SushiBLAS::Tensor& c,
                                   SushiBLAS::Tensor& aux,
                                   SushiBLAS::Core::Transpose trans_a,
                                   SushiBLAS::Core::Transpose trans_b,
                                   const char* task_name,
                                   SushiRuntime::OperationID op_id)
        {
            SushiBLAS::Dispatch::execute_gemm(
                recorder, a, b, c, trans_a, trans_b, 1.0, 0.0, task_name, op_id,
                SushiBLAS::Dispatch::gemm_epilogue(
                    BiasGELUSpillEpilogue{aux.strides[0], aux.strides[1]})
                    .reads(bias)
                    .writes_at(aux, aux.strides[0], aux.strides[1]));
        }

        void record_exp_sub_scale(SushiBLAS::TaskRecorder& recorder,
                                  SushiBLAS::Tensor& out,
                                  SushiBLAS::Tensor& a,
                                  SushiBLAS::Tensor& b,
                                  double alpha,
                                  bool use_float64,
                                  const char* task_name,
                                  SushiRuntime::OperationID op_id)
        {
            const std::array<SushiBLAS::Tensor*, 3> operands{&out, &a, &b};
            if (use_float64)
                launch_exp_sub_scale(recorder, operands, alpha, task_name, op_id);
            else
                launch_exp_sub_scale(recorder, operands, static_cast<float>(alpha), task_name,
                                     op_id);
        }
    } // namespace DeviceKernels
} // namespace SushiAI
