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
#include <cstdint>
#include <type_traits>
#include <SushiBLAS/elementwise/dispatch.hpp>

namespace SushiAI
{
    namespace DeviceKernels
    {
        namespace
        {
            constexpr std::size_t K_NEG_LEARNING_RATE = 0;
            constexpr std::size_t K_MOMENTUM = 1;
            constexpr std::size_t K_WEIGHT_DECAY = 2;
            constexpr std::size_t K_RETAINED = 3;
            constexpr std::size_t K_FIRST_STEP = 4;
            constexpr std::size_t K_NESTEROV = 5;
            constexpr std::size_t K_INVERSE_LOSS_SCALE = 6;

            /** @brief Applies one element's SGD update without momentum. */
            template<typename T>
            void apply_plain(T& theta, T staged, const float* s, bool decays)
            {
                const T decay = static_cast<T>(s[K_WEIGHT_DECAY]);
                if (decays && decay != static_cast<T>(0)) staged = staged + decay * theta;

                theta = theta + static_cast<T>(s[K_NEG_LEARNING_RATE]) * staged;
            }

            /** @brief Applies one element's SGD update through its momentum buffer @p b. */
            template<typename T>
            void apply_momentum(T& theta, T staged, T& b, const float* s, bool decays)
            {
                const T decay = static_cast<T>(s[K_WEIGHT_DECAY]);
                if (decays && decay != static_cast<T>(0)) staged = staged + decay * theta;

                const T momentum = static_cast<T>(s[K_MOMENTUM]);

                if (static_cast<T>(s[K_FIRST_STEP]) != static_cast<T>(0))
                    b = staged;
                else
                    b = b * momentum + static_cast<T>(s[K_RETAINED]) * staged;

                if (static_cast<T>(s[K_NESTEROV]) != static_cast<T>(0))
                    staged = staged + momentum * b;
                else
                    staged = b;

                theta = theta + static_cast<T>(s[K_NEG_LEARNING_RATE]) * staged;
            }
        } // namespace

        void record_sgd_fused_plain(SushiBLAS::TaskRecorder& recorder,
                                    SushiBLAS::Tensor& parameter,
                                    SushiBLAS::Tensor& gradient,
                                    const float* scalars,
                                    const std::int64_t* gate,
                                    std::size_t slot_index,
                                    const SushiBLAS::Tensor* clip,
                                    bool decays,
                                    const char* task_name,
                                    SushiRuntime::OperationID op_id)
        {
            std::array<SushiBLAS::Tensor*, 2> operands{&parameter, &gradient};

            if (clip == nullptr)
            {
                SushiBLAS::Dispatch::execute_zip_inplace(
                    recorder, operands, task_name, op_id,
                    [scalars, gate, slot_index, decays](auto& theta, auto& g)
                    {
                        using T = std::decay_t<decltype(theta)>;

                        if (gate != nullptr && gate[slot_index] != 0) return;

                        const T staged = g * static_cast<T>(scalars[K_INVERSE_LOSS_SCALE]);
                        apply_plain<T>(theta, staged, scalars, decays);
                    });
                return;
            }

            SushiBLAS::Dispatch::execute_zip_inplace(
                recorder, operands, task_name, op_id,
                SushiBLAS::Dispatch::bind_reads(
                    [scalars, gate, slot_index, decays](auto& theta, auto& g, auto clip_factor)
                    {
                        using T = std::decay_t<decltype(theta)>;

                        if (gate != nullptr && gate[slot_index] != 0) return;

                        const T staged = g * static_cast<T>(scalars[K_INVERSE_LOSS_SCALE])
                                       * clip_factor[0];
                        apply_plain<T>(theta, staged, scalars, decays);
                    },
                    SushiBLAS::Dispatch::read_as_element(*clip)));
        }

        void record_sgd_fused_momentum(SushiBLAS::TaskRecorder& recorder,
                                       SushiBLAS::Tensor& parameter,
                                       SushiBLAS::Tensor& gradient,
                                       SushiBLAS::Tensor& buffer,
                                       const float* scalars,
                                       const std::int64_t* gate,
                                       std::size_t slot_index,
                                       const SushiBLAS::Tensor* clip,
                                       bool decays,
                                       const char* task_name,
                                       SushiRuntime::OperationID op_id)
        {
            std::array<SushiBLAS::Tensor*, 3> operands{&parameter, &gradient, &buffer};

            if (clip == nullptr)
            {
                SushiBLAS::Dispatch::execute_zip_inplace(
                    recorder, operands, task_name, op_id,
                    [scalars, gate, slot_index, decays](auto& theta, auto& g, auto& b)
                    {
                        using T = std::decay_t<decltype(theta)>;

                        if (gate != nullptr && gate[slot_index] != 0) return;

                        const T staged = g * static_cast<T>(scalars[K_INVERSE_LOSS_SCALE]);
                        apply_momentum<T>(theta, staged, b, scalars, decays);
                    });
                return;
            }

            SushiBLAS::Dispatch::execute_zip_inplace(
                recorder, operands, task_name, op_id,
                SushiBLAS::Dispatch::bind_reads(
                    [scalars, gate, slot_index, decays](auto& theta, auto& g, auto& b,
                                                        auto clip_factor)
                    {
                        using T = std::decay_t<decltype(theta)>;

                        if (gate != nullptr && gate[slot_index] != 0) return;

                        const T staged = g * static_cast<T>(scalars[K_INVERSE_LOSS_SCALE])
                                       * clip_factor[0];
                        apply_momentum<T>(theta, staged, b, scalars, decays);
                    },
                    SushiBLAS::Dispatch::read_as_element(*clip)));
        }
    } // namespace DeviceKernels
} // namespace SushiAI
