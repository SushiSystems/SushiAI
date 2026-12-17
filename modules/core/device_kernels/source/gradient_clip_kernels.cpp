/**************************************************************************/
/* gradient_clip_kernels.cpp                                              */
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
 * @file gradient_clip_kernels.cpp
 * @brief Implements the global-norm gradient clip SYCL kernel launcher for sushiai_device.
 * @author Mustafa Garip
 */

#include <SushiAI/device_kernels/optim_kernels.hpp>

#include <cstddef>
#include <type_traits>
#include <SushiBLAS/elementwise/dispatch.hpp>

namespace SushiAI
{
    namespace DeviceKernels
    {
        namespace
        {
            constexpr std::size_t K_MAX_NORM = 0;
            constexpr std::size_t K_INVERSE_LOSS_SCALE = 1;
        } // namespace

        void record_gradient_clip_scale(SushiBLAS::TaskRecorder& recorder,
                                        SushiBLAS::Tensor& scale,
                                        const SushiBLAS::Tensor& norms,
                                        const float* scalars,
                                        std::size_t gradient_count,
                                        const char* task_name,
                                        SushiRuntime::OperationID op_id)
        {
            SushiBLAS::Dispatch::execute_unary_inplace(
                recorder, scale, task_name, op_id,
                SushiBLAS::Dispatch::bind_reads(
                    [scalars, gradient_count](auto previous, auto norm_values)
                    {
                        using T = std::decay_t<decltype(previous)>;

                        T squares = static_cast<T>(0);
                        for (std::size_t k = 0; k < gradient_count; ++k)
                            squares = squares + norm_values[k] * norm_values[k];

                        const T norm = SushiBLAS::Dispatch::safe_sqrt(squares)
                                     * static_cast<T>(scalars[K_INVERSE_LOSS_SCALE]);
                        const T limit = static_cast<T>(scalars[K_MAX_NORM]);

                        return norm > limit ? limit / norm : static_cast<T>(1);
                    },
                    SushiBLAS::Dispatch::read_as_element(norms)));
        }
    } // namespace DeviceKernels
} // namespace SushiAI
