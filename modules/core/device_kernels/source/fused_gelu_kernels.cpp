/**************************************************************************/
/* fused_gelu_kernels.cpp                                                 */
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
 * @file fused_gelu_kernels.cpp
 * @brief Implements the launcher of a GEMM fused with the bias and the GELU for sushiai_device.
 * @author Mustafa Garip
 */

#include <SushiAI/device_kernels/graph_kernels.hpp>

#include <cstdint>
#include <SushiBLAS/arithmetic/safe_math.hpp>
#include <SushiBLAS/blas/dispatch.hpp>

namespace SushiAI
{
    namespace DeviceKernels
    {
        namespace
        {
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
        } // namespace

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
    } // namespace DeviceKernels
} // namespace SushiAI
