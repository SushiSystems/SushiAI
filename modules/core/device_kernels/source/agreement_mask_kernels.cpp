/**************************************************************************/
/* agreement_mask_kernels.cpp                                             */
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
 * @file agreement_mask_kernels.cpp
 * @brief Implements the SYCL kernel launchers of the agreement mask for sushiai_device.
 * @author Mustafa Garip
 */

#include <SushiAI/device_kernels/optim_kernels.hpp>

#include <array>
#include <cstddef>
#include <type_traits>

#include <SushiBLAS/elementwise/dispatch.hpp>

#include "update_reads.hpp"

namespace SushiAI
{
    namespace DeviceKernels
    {
        void record_agreement_mask(SushiBLAS::TaskRecorder& recorder,
                                   SushiBLAS::Tensor& mask,
                                   SushiBLAS::Tensor& gradient,
                                   SushiBLAS::Tensor& momentum,
                                   const float* beta,
                                   const float* inverse_loss_scale,
                                   const SushiBLAS::Tensor* clip,
                                   const char* task_name,
                                   SushiRuntime::OperationID op_id)
        {
            const std::array<SushiBLAS::Tensor*, 3> operands{&mask, &gradient, &momentum};

            Detail::record_update(
                recorder, operands, clip, nullptr, task_name, op_id,
                [beta, inverse_loss_scale](auto& agrees, auto& g_scaled, auto& m, auto... reads)
                {
                    using T = std::decay_t<decltype(agrees)>;
                    const T g = g_scaled * static_cast<T>(inverse_loss_scale[0])
                              * Detail::clip_factor<T>(reads...);
                    const T blended = m * static_cast<T>(beta[0]) + static_cast<T>(beta[1]) * g;
                    agrees = blended * g > static_cast<T>(0) ? static_cast<T>(1)
                                                             : static_cast<T>(0);
                });
        }

        void record_agreement_scale(SushiBLAS::TaskRecorder& recorder,
                                    SushiBLAS::Tensor& mask,
                                    const SushiBLAS::Tensor& mean,
                                    float floor,
                                    const char* task_name,
                                    SushiRuntime::OperationID op_id)
        {
            SushiBLAS::Dispatch::execute_unary_inplace(
                recorder, mask, task_name, op_id,
                SushiBLAS::Dispatch::bind_reads(
                    [floor](auto previous, auto mean_values)
                    {
                        using T = std::decay_t<decltype(previous)>;
                        const T least = static_cast<T>(floor);
                        const T share = mean_values[0] > least ? mean_values[0] : least;
                        return previous / share;
                    },
                    SushiBLAS::Dispatch::read_as_element(mean)));
        }
    } // namespace DeviceKernels
} // namespace SushiAI
