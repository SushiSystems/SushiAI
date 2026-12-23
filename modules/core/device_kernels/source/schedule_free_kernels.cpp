/**************************************************************************/
/* schedule_free_kernels.cpp                                              */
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
 * @file schedule_free_kernels.cpp
 * @brief Implements the SYCL kernel launchers of the Schedule-Free updates for sushiai_device.
 * @author Mustafa Garip
 */

#include <SushiAI/device_kernels/optim_kernels.hpp>

#include <array>
#include <type_traits>
#include <SushiBLAS/elementwise/dispatch.hpp>
#include "update_reads.hpp"

namespace SushiAI
{
    namespace DeviceKernels
    {
        namespace
        {
            /** @brief Names the layout of the tuple the kernels read. */
            namespace Scalar = ScheduleFreeScalar;

            /**
             * @brief Moves the iterate y and the offset z - y of one element along @p direction.
             * @param scalars The tuple of the element's group.
             */
            template<typename T>
            inline void schedule_free_move(T& theta, T& offset, T direction,
                                           const float* scalars)
            {
                const T averaging = static_cast<T>(scalars[Scalar::K_AVERAGING]);
                const T rate = static_cast<T>(scalars[Scalar::K_LEARNING_RATE]);
                const T beta1 = static_cast<T>(scalars[Scalar::K_BETA1]);
                const T kept = static_cast<T>(1) - averaging;
                theta = theta + averaging * offset
                      - rate * (static_cast<T>(1) - beta1 * kept) * direction;
                offset = kept * (offset - rate * beta1 * direction);
            }
        } // namespace

        void record_schedule_free_adamw_slot(
            SushiBLAS::TaskRecorder& recorder, SushiBLAS::Tensor& parameter,
            SushiBLAS::Tensor& gradient, SushiBLAS::Tensor& second_moment,
            SushiBLAS::Tensor& offset, const float* scalars, const SushiBLAS::Tensor* overflow,
            const SushiBLAS::Tensor* clip, bool decays, const char* task_name,
            SushiRuntime::OperationID op_id)
        {
            const std::array<SushiBLAS::Tensor*, 4> operands{&parameter, &gradient,
                                                             &second_moment, &offset};
            Detail::record_update(
                recorder, operands, clip, overflow, task_name, op_id,
                [scalars, decays](auto& theta, auto& g, auto& v, auto& d, auto... reads)
                {
                    using T = std::decay_t<decltype(theta)>;
                    if (Detail::step_overflowed<T>(reads...)) return;
                    const auto s = [scalars](std::size_t at)
                    { return static_cast<T>(scalars[at]); };
                    const T staged = g * s(Scalar::K_INVERSE_LOSS_SCALE)
                                   * Detail::clip_factor<T>(reads...);
                    v = v * s(Scalar::K_BETA2)
                      + s(Scalar::K_ONE_MINUS_BETA2) * staged * staged;
                    const T root = SushiBLAS::Dispatch::safe_sqrt(v * s(Scalar::K_INVERSE_BC2));
                    T direction = staged / (root + s(Scalar::K_EPSILON));
                    if (decays)
                        direction = direction + s(Scalar::K_WEIGHT_DECAY) * theta;
                    schedule_free_move(theta, d, direction, scalars);
                });
        }

        void record_schedule_free_sgd_slot(
            SushiBLAS::TaskRecorder& recorder, SushiBLAS::Tensor& parameter,
            SushiBLAS::Tensor& gradient, SushiBLAS::Tensor& offset, const float* scalars,
            const SushiBLAS::Tensor* overflow, const SushiBLAS::Tensor* clip, bool decays,
            const char* task_name, SushiRuntime::OperationID op_id)
        {
            const std::array<SushiBLAS::Tensor*, 3> operands{&parameter, &gradient, &offset};
            Detail::record_update(
                recorder, operands, clip, overflow, task_name, op_id,
                [scalars, decays](auto& theta, auto& g, auto& d, auto... reads)
                {
                    using T = std::decay_t<decltype(theta)>;
                    if (Detail::step_overflowed<T>(reads...)) return;
                    T direction = g * static_cast<T>(scalars[Scalar::K_INVERSE_LOSS_SCALE])
                                * Detail::clip_factor<T>(reads...);
                    if (decays)
                        direction = direction
                                  + static_cast<T>(scalars[Scalar::K_WEIGHT_DECAY]) * theta;
                    schedule_free_move(theta, d, direction, scalars);
                });
        }
    } // namespace DeviceKernels
} // namespace SushiAI
