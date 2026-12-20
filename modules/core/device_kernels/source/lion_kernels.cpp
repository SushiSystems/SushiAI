/**************************************************************************/
/* lion_kernels.cpp                                                       */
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
 * @file lion_kernels.cpp
 * @brief Implements the fused Lion SYCL kernel launcher for sushiai_device.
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
        namespace
        {
            /** @brief Names the layout of the tuple the update reads. */
            namespace Scalar = LionScalar;

            /** @brief Returns -1, 0 or 1 as @p value is negative, zero or positive. */
            template<typename T>
            T sign_of(T value)
            {
                const T zero = static_cast<T>(0);
                if (value > zero) return static_cast<T>(1);
                if (value < zero) return static_cast<T>(-1);
                return zero;
            }

            /** @brief Applies one element's Lion update from its unscaled gradient. */
            template<typename T>
            void apply_lion_update(T& theta, T g, T& m, const float* s, bool decays)
            {
                const T decay = static_cast<T>(s[Scalar::K_DECAY_FACTOR]);
                if (decays && decay != static_cast<T>(1)) theta = theta * decay;

                const T blended = m * static_cast<T>(s[Scalar::K_BETA1])
                                + static_cast<T>(s[Scalar::K_ONE_MINUS_BETA1]) * g;
                theta = theta + static_cast<T>(s[Scalar::K_NEG_LEARNING_RATE]) * sign_of(blended);
                m = m * static_cast<T>(s[Scalar::K_BETA2])
                  + static_cast<T>(s[Scalar::K_ONE_MINUS_BETA2]) * g;
            }
        } // namespace

        void record_lion_fused_slot(SushiBLAS::TaskRecorder& recorder,
                                    SushiBLAS::Tensor& parameter,
                                    SushiBLAS::Tensor& gradient,
                                    SushiBLAS::Tensor& momentum,
                                    const float* scalars,
                                    const SushiBLAS::Tensor* overflow,
                                    const SushiBLAS::Tensor* clip,
                                    bool decays,
                                    const char* task_name,
                                    SushiRuntime::OperationID op_id)
        {
            const std::array<SushiBLAS::Tensor*, 3> operands{&parameter, &gradient, &momentum};
            Detail::record_update(
                recorder, operands, clip, overflow, task_name, op_id,
                [scalars, decays](auto& theta, auto& g, auto& m, auto... reads)
                {
                    using T = std::decay_t<decltype(theta)>;
                    if (Detail::step_overflowed<T>(reads...)) return;
                    const T staged = g * static_cast<T>(scalars[Scalar::K_INVERSE_LOSS_SCALE])
                                   * Detail::clip_factor<T>(reads...);
                    apply_lion_update<T>(theta, staged, m, scalars, decays);
                });
        }
    } // namespace DeviceKernels
} // namespace SushiAI
