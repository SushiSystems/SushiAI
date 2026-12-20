/**************************************************************************/
/* sgd_kernels.cpp                                                        */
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
 * @file sgd_kernels.cpp
 * @brief Implements the fused SGD SYCL kernel launchers for sushiai_device.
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
            namespace Scalar = SGDScalar;

            /** @brief Applies one element's SGD update without momentum. */
            template<typename T>
            void apply_plain(T& theta, T staged, const float* s, bool decays)
            {
                const T decay = static_cast<T>(s[Scalar::K_WEIGHT_DECAY]);
                if (decays && decay != static_cast<T>(0)) staged = staged + decay * theta;

                theta = theta + static_cast<T>(s[Scalar::K_NEG_LEARNING_RATE]) * staged;
            }

            /** @brief Applies one element's SGD update through its momentum buffer @p b. */
            template<typename T>
            void apply_momentum(T& theta, T staged, T& b, const float* s, bool decays)
            {
                const T decay = static_cast<T>(s[Scalar::K_WEIGHT_DECAY]);
                if (decays && decay != static_cast<T>(0)) staged = staged + decay * theta;

                const T momentum = static_cast<T>(s[Scalar::K_MOMENTUM]);

                if (static_cast<T>(s[Scalar::K_FIRST_STEP]) != static_cast<T>(0))
                    b = staged;
                else
                    b = b * momentum + static_cast<T>(s[Scalar::K_RETAINED]) * staged;

                if (static_cast<T>(s[Scalar::K_NESTEROV]) != static_cast<T>(0))
                    staged = staged + momentum * b;
                else
                    staged = b;

                theta = theta + static_cast<T>(s[Scalar::K_NEG_LEARNING_RATE]) * staged;
            }
        } // namespace

        void record_sgd_fused_plain(SushiBLAS::TaskRecorder& recorder,
                                    SushiBLAS::Tensor& parameter,
                                    SushiBLAS::Tensor& gradient,
                                    const float* scalars,
                                    const SushiBLAS::Tensor* overflow,
                                    const SushiBLAS::Tensor* clip,
                                    bool decays,
                                    const char* task_name,
                                    SushiRuntime::OperationID op_id)
        {
            const std::array<SushiBLAS::Tensor*, 2> operands{&parameter, &gradient};

            Detail::record_update(
                recorder, operands, clip, overflow, task_name, op_id,
                [scalars, decays](auto& theta, auto& g, auto... reads)
                {
                    using T = std::decay_t<decltype(theta)>;

                    if (Detail::step_overflowed<T>(reads...)) return;

                    const T staged = g * static_cast<T>(scalars[Scalar::K_INVERSE_LOSS_SCALE])
                                   * Detail::clip_factor<T>(reads...);
                    apply_plain<T>(theta, staged, scalars, decays);
                });
        }

        void record_sgd_fused_momentum(SushiBLAS::TaskRecorder& recorder,
                                       SushiBLAS::Tensor& parameter,
                                       SushiBLAS::Tensor& gradient,
                                       SushiBLAS::Tensor& buffer,
                                       const float* scalars,
                                       const SushiBLAS::Tensor* overflow,
                                       const SushiBLAS::Tensor* clip,
                                       bool decays,
                                       const char* task_name,
                                       SushiRuntime::OperationID op_id)
        {
            const std::array<SushiBLAS::Tensor*, 3> operands{&parameter, &gradient, &buffer};

            Detail::record_update(
                recorder, operands, clip, overflow, task_name, op_id,
                [scalars, decays](auto& theta, auto& g, auto& b, auto... reads)
                {
                    using T = std::decay_t<decltype(theta)>;

                    if (Detail::step_overflowed<T>(reads...)) return;

                    const T staged = g * static_cast<T>(scalars[Scalar::K_INVERSE_LOSS_SCALE])
                                   * Detail::clip_factor<T>(reads...);
                    apply_momentum<T>(theta, staged, b, scalars, decays);
                });
        }
    } // namespace DeviceKernels
} // namespace SushiAI
