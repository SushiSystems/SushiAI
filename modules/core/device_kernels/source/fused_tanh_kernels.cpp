/**************************************************************************/
/* fused_tanh_kernels.cpp                                                 */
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
 * @file fused_tanh_kernels.cpp
 * @brief Implements the launcher of a GEMM fused with the bias and the tanh for sushiai_device.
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
        } // namespace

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
    } // namespace DeviceKernels
} // namespace SushiAI
