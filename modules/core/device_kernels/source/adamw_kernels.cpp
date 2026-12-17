/**************************************************************************/
/* adamw_kernels.cpp                                                      */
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
 * @file adamw_kernels.cpp
 * @brief Implements the fused AdamW SYCL kernel launcher for sushiai_device.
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
            constexpr std::size_t K_DECAY_FACTOR = 0;
            constexpr std::size_t K_BETA1 = 1;
            constexpr std::size_t K_ONE_MINUS_BETA1 = 2;
            constexpr std::size_t K_BETA2 = 3;
            constexpr std::size_t K_ONE_MINUS_BETA2 = 4;
            constexpr std::size_t K_INVERSE_BC2 = 5;
            constexpr std::size_t K_EPSILON = 6;
            constexpr std::size_t K_STEP_SIZE = 7;
            constexpr std::size_t K_INVERSE_LOSS_SCALE = 8;

            /** @brief Applies one element's AdamW update from its unscaled gradient. */
            template<typename T>
            void apply_adamw_update(T& theta, T g, T& m, T& v, const float* s, bool decays)
            {
                const T decay = static_cast<T>(s[K_DECAY_FACTOR]);
                if (decays && decay != static_cast<T>(1)) theta = theta * decay;

                m = m * static_cast<T>(s[K_BETA1])
                  + static_cast<T>(s[K_ONE_MINUS_BETA1]) * g;

                v = v * static_cast<T>(s[K_BETA2])
                  + static_cast<T>(s[K_ONE_MINUS_BETA2]) * (g * g);

                T denom = v * static_cast<T>(s[K_INVERSE_BC2]);
                denom = SushiBLAS::Dispatch::safe_sqrt(denom);
                denom = denom + static_cast<T>(s[K_EPSILON]);

                theta = theta + static_cast<T>(s[K_STEP_SIZE]) * (m / denom);
            }
        } // namespace

        void record_adamw_fused_slot(SushiBLAS::TaskRecorder& recorder,
                                     SushiBLAS::Tensor& parameter,
                                     SushiBLAS::Tensor& gradient,
                                     SushiBLAS::Tensor& first_moment,
                                     SushiBLAS::Tensor& second_moment,
                                     const float* scalars,
                                     const std::int64_t* gate,
                                     std::size_t slot_index,
                                     const SushiBLAS::Tensor* clip,
                                     bool decays,
                                     const char* task_name,
                                     SushiRuntime::OperationID op_id)
        {
            std::array<SushiBLAS::Tensor*, 4> operands{
                &parameter, &gradient, &first_moment, &second_moment,
            };

            if (clip == nullptr)
            {
                SushiBLAS::Dispatch::execute_zip_inplace(
                    recorder, operands, task_name, op_id,
                    [scalars, gate, slot_index, decays](auto& theta, auto& g_scaled, auto& m,
                                                        auto& v)
                    {
                        using T = std::decay_t<decltype(theta)>;

                        if (gate != nullptr && gate[slot_index] != 0) return;

                        const T g = g_scaled * static_cast<T>(scalars[K_INVERSE_LOSS_SCALE]);
                        apply_adamw_update<T>(theta, g, m, v, scalars, decays);
                    });
                return;
            }

            SushiBLAS::Dispatch::execute_zip_inplace(
                recorder, operands, task_name, op_id,
                SushiBLAS::Dispatch::bind_reads(
                    [scalars, gate, slot_index, decays](auto& theta, auto& g_scaled, auto& m,
                                                        auto& v, auto clip_factor)
                    {
                        using T = std::decay_t<decltype(theta)>;

                        if (gate != nullptr && gate[slot_index] != 0) return;

                        const T g = g_scaled * static_cast<T>(scalars[K_INVERSE_LOSS_SCALE])
                                  * clip_factor[0];
                        apply_adamw_update<T>(theta, g, m, v, scalars, decays);
                    },
                    SushiBLAS::Dispatch::read_as_element(*clip)));
        }
    } // namespace DeviceKernels
} // namespace SushiAI
