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
 * @brief Implements the fused GEMM bias and exp-sub-scale SYCL launchers for sushiai_device.
 * @author Mustafa Garip
 */

#include <SushiAI/device_kernels/graph_kernels.hpp>

#include <array>
#include <cstdint>
#include <type_traits>
#include <SushiBLAS/arithmetic/safe_math.hpp>
#include <SushiBLAS/blas/dispatch.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/channel_bias_epilogue.hpp>
#include <SushiBLAS/elementwise/dispatch.hpp>

namespace SushiAI
{
    namespace DeviceKernels
    {
        namespace
        {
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
                SushiBLAS::Dispatch::gemm_epilogue(
                    SushiBLAS::Kernels::BoundChannelBiasEpilogue{0, 1})
                    .reads(bias));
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
