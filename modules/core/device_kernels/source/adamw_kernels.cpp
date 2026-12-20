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
            namespace Scalar = AdamWScalar;

            /** @brief Applies one element's AdamW update from its unscaled gradient. */
            template<typename T>
            void apply_adamw_update(T& theta, T g, T& m, T& v, const float* s, bool decays)
            {
                const T decay = static_cast<T>(s[Scalar::K_DECAY_FACTOR]);
                if (decays && decay != static_cast<T>(1)) theta = theta * decay;

                m = m * static_cast<T>(s[Scalar::K_BETA1])
                  + static_cast<T>(s[Scalar::K_ONE_MINUS_BETA1]) * g;

                v = v * static_cast<T>(s[Scalar::K_BETA2])
                  + static_cast<T>(s[Scalar::K_ONE_MINUS_BETA2]) * (g * g);

                T denom = v * static_cast<T>(s[Scalar::K_INVERSE_BC2]);
                denom = SushiBLAS::Dispatch::safe_sqrt(denom);
                denom = denom + static_cast<T>(s[Scalar::K_EPSILON]);

                theta = theta + static_cast<T>(s[Scalar::K_STEP_SIZE]) * (m / denom);
            }

            /**
             * @brief Applies one element's cautious AdamW update from its unscaled gradient.
             * @param agreement Multiplies the direction; 1 for an update without a mask.
             * @param cautious_decay Decays only where the direction and the parameter agree.
             */
            template<typename T>
            void apply_cautious_update(T& theta, T g, T& m, T& v, T agreement, const float* s,
                                       bool decays, bool cautious_decay)
            {
                m = m * static_cast<T>(s[Scalar::K_BETA1])
                  + static_cast<T>(s[Scalar::K_ONE_MINUS_BETA1]) * g;
                v = v * static_cast<T>(s[Scalar::K_BETA2])
                  + static_cast<T>(s[Scalar::K_ONE_MINUS_BETA2]) * (g * g);

                T denom = v * static_cast<T>(s[Scalar::K_INVERSE_BC2]);
                denom = SushiBLAS::Dispatch::safe_sqrt(denom);
                denom = denom + static_cast<T>(s[Scalar::K_EPSILON]);
                const T direction = (m * agreement) / denom;

                const T decay = static_cast<T>(s[Scalar::K_DECAY_FACTOR]);
                const bool agrees = !cautious_decay || direction * theta >= static_cast<T>(0);
                if (decays && agrees && decay != static_cast<T>(1)) theta = theta * decay;

                theta = theta + static_cast<T>(s[Scalar::K_STEP_SIZE]) * direction;
            }
        } // namespace

        void record_adamw_fused_slot(SushiBLAS::TaskRecorder& recorder,
                                     SushiBLAS::Tensor& parameter,
                                     SushiBLAS::Tensor& gradient,
                                     SushiBLAS::Tensor& first_moment,
                                     SushiBLAS::Tensor& second_moment,
                                     const float* scalars,
                                     const SushiBLAS::Tensor* overflow,
                                     const SushiBLAS::Tensor* clip,
                                     bool decays,
                                     const char* task_name,
                                     SushiRuntime::OperationID op_id)
        {
            const std::array<SushiBLAS::Tensor*, 4> operands{
                &parameter, &gradient, &first_moment, &second_moment,
            };

            Detail::record_update(
                recorder, operands, clip, overflow, task_name, op_id,
                [scalars, decays](auto& theta, auto& g_scaled, auto& m, auto& v, auto... reads)
                {
                    using T = std::decay_t<decltype(theta)>;

                    if (Detail::step_overflowed<T>(reads...)) return;

                    const T g = g_scaled * static_cast<T>(scalars[Scalar::K_INVERSE_LOSS_SCALE])
                              * Detail::clip_factor<T>(reads...);
                    apply_adamw_update<T>(theta, g, m, v, scalars, decays);
                });
        }

        void record_adamw_cautious_slot(SushiBLAS::TaskRecorder& recorder,
                                        SushiBLAS::Tensor& parameter,
                                        SushiBLAS::Tensor& gradient,
                                        SushiBLAS::Tensor& first_moment,
                                        SushiBLAS::Tensor& second_moment,
                                        const AdamWCaution& caution,
                                        const float* scalars,
                                        const SushiBLAS::Tensor* overflow,
                                        const SushiBLAS::Tensor* clip,
                                        bool decays,
                                        const char* task_name,
                                        SushiRuntime::OperationID op_id)
        {
            const bool cautious_decay = caution.decay;
            if (caution.agreement == nullptr)
            {
                const std::array<SushiBLAS::Tensor*, 4> operands{
                    &parameter, &gradient, &first_moment, &second_moment,
                };

                Detail::record_update(
                    recorder, operands, clip, overflow, task_name, op_id,
                    [scalars, decays, cautious_decay](auto& theta, auto& g_scaled, auto& m,
                                                      auto& v, auto... reads)
                    {
                        using T = std::decay_t<decltype(theta)>;
                        if (Detail::step_overflowed<T>(reads...)) return;

                        const T g = g_scaled
                                  * static_cast<T>(scalars[Scalar::K_INVERSE_LOSS_SCALE])
                                  * Detail::clip_factor<T>(reads...);
                        apply_cautious_update<T>(theta, g, m, v, static_cast<T>(1), scalars,
                                                 decays, cautious_decay);
                    });
                return;
            }

            const std::array<SushiBLAS::Tensor*, 5> operands{
                &parameter, &gradient, &first_moment, &second_moment, caution.agreement,
            };

            Detail::record_update(
                recorder, operands, clip, overflow, task_name, op_id,
                [scalars, decays, cautious_decay](auto& theta, auto& g_scaled, auto& m, auto& v,
                                                  auto& agreement, auto... reads)
                {
                    using T = std::decay_t<decltype(theta)>;
                    if (Detail::step_overflowed<T>(reads...)) return;

                    const T g = g_scaled * static_cast<T>(scalars[Scalar::K_INVERSE_LOSS_SCALE])
                              * Detail::clip_factor<T>(reads...);
                    apply_cautious_update<T>(theta, g, m, v, agreement, scalars, decays,
                                             cautious_decay);
                });
        }
    } // namespace DeviceKernels
} // namespace SushiAI
