/**************************************************************************/
/* sharpness_kernels.cpp                                                  */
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
 * @file sharpness_kernels.cpp
 * @brief Implements the SYCL kernel launchers of SAM's ascent for sushiai_device.
 * @author Mustafa Garip
 */

#include <SushiAI/device_kernels/optim_kernels.hpp>

#include <array>
#include <cstddef>
#include <type_traits>
#include <SushiBLAS/arithmetic/device_math.hpp>
#include <SushiBLAS/elementwise/dispatch.hpp>

namespace SushiAI
{
    namespace DeviceKernels
    {
        void record_sharpness_weighted(SushiBLAS::TaskRecorder& recorder,
                                       SushiBLAS::Tensor& weighted,
                                       const SushiBLAS::Tensor& parameter,
                                       const SushiBLAS::Tensor& gradient,
                                       const char* task_name, SushiRuntime::OperationID op_id)
        {
            namespace Dispatch = SushiBLAS::Dispatch;

            Dispatch::execute_binary(
                recorder, parameter, gradient, weighted, task_name, op_id,
                [](auto theta, auto g)
                {
                    using T = std::decay_t<decltype(theta)>;
                    return (theta < static_cast<T>(0) ? -theta : theta) * g;
                });
        }

        void record_sharpness_scale(SushiBLAS::TaskRecorder& recorder, SushiBLAS::Tensor& scale,
                                    const SushiBLAS::Tensor& norms, std::size_t count,
                                    double rho, double epsilon, const char* task_name,
                                    SushiRuntime::OperationID op_id)
        {
            namespace Dispatch = SushiBLAS::Dispatch;

            Dispatch::execute_unary_inplace(
                recorder, scale, task_name, op_id,
                Dispatch::bind_reads(
                    [count, rho, epsilon](auto previous, auto values)
                    {
                        using T = std::decay_t<decltype(previous)>;
                        T sum = static_cast<T>(0);
                        for (std::size_t i = 0; i < count; ++i)
                            sum = sum + values[i] * values[i];
                        const T norm = SushiBLAS::Dispatch::safe_sqrt(sum);
                        // Non-finite gradients perturb nothing; the update's screens skip them.
                        return SushiBLAS::Math::isfinite(norm)
                                   ? static_cast<T>(rho) / (norm + static_cast<T>(epsilon))
                                   : static_cast<T>(0);
                    },
                    Dispatch::read_as_element(norms)));
        }

        void record_sharpness_ascent(SushiBLAS::TaskRecorder& recorder,
                                     SushiBLAS::Tensor& parameter, SushiBLAS::Tensor& backup,
                                     SushiBLAS::Tensor& direction,
                                     const SushiBLAS::Tensor& scale, bool adaptive,
                                     const char* task_name, SushiRuntime::OperationID op_id)
        {
            namespace Dispatch = SushiBLAS::Dispatch;

            const std::array<SushiBLAS::Tensor*, 3> operands{&parameter, &backup, &direction};
            Dispatch::execute_zip_inplace(
                recorder, operands, task_name, op_id,
                Dispatch::bind_reads(
                    [adaptive](auto& theta, auto& kept, auto& d, auto factor)
                    {
                        using T = std::decay_t<decltype(theta)>;
                        kept = theta;
                        const T weight = theta < static_cast<T>(0) ? -theta : theta;
                        if (factor[0] == static_cast<T>(0))
                            return;
                        const T step = factor[0] * d;
                        theta = theta + (adaptive ? weight * step : step);
                    },
                    Dispatch::read_as_element(scale)));
        }
    } // namespace DeviceKernels
} // namespace SushiAI
