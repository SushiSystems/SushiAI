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

#include <cstddef>
#include <vector>

#include "slot_batch.hpp"

namespace SushiAI
{
    namespace DeviceKernels
    {
        namespace
        {
            /** @brief Names the layout of the tuple the update reads. */
            namespace Scalar = SGDScalar;

            /** @brief Returns the gradient @p g unscaled, clipped and with @p theta's decay. */
            template<typename T>
            T staged_gradient(T theta, T g, bool decays, const StepReads<T>& reads)
            {
                const T staged = g * reads.scalars[Scalar::K_INVERSE_LOSS_SCALE] * reads.factor();
                const T decay = reads.scalars[Scalar::K_WEIGHT_DECAY];
                return decays && decay != static_cast<T>(0) ? staged + decay * theta : staged;
            }

            /** @brief Moves one element without momentum. */
            struct PlainUpdate
            {
                /** @brief The scalars it reads. */
                static constexpr std::size_t K_SCALARS = Scalar::K_COUNT;

                StepScalarView scalars; /**< The tuple of the slot's group. */
                bool decays = false;    /**< Whether weight decay applies. */

                /** @brief Moves @p theta along its gradient @p g. */
                template<typename T>
                void operator()(T& theta, T& g, const StepReads<T>& reads) const
                {
                    if (reads.overflowed()) return;

                    theta = theta + reads.scalars[Scalar::K_NEG_LEARNING_RATE]
                                  * staged_gradient(theta, g, decays, reads);
                }
            };

            /** @brief Moves one element through its momentum. */
            struct MomentumUpdate
            {
                /** @brief The scalars it reads. */
                static constexpr std::size_t K_SCALARS = Scalar::K_COUNT;

                StepScalarView scalars; /**< The tuple of the slot's group. */
                bool decays = false;    /**< Whether weight decay applies. */

                /** @brief Moves the momentum @p b by the gradient @p g, then @p theta by @p b. */
                template<typename T>
                void operator()(T& theta, T& g, T& b, const StepReads<T>& reads) const
                {
                    if (reads.overflowed()) return;

                    const T* const scalar = reads.scalars;
                    const T staged = staged_gradient(theta, g, decays, reads);
                    const T momentum = scalar[Scalar::K_MOMENTUM];

                    if (scalar[Scalar::K_FIRST_STEP] != static_cast<T>(0))
                        b = staged;
                    else
                        b = b * momentum + scalar[Scalar::K_RETAINED] * staged;

                    const bool looks_ahead = scalar[Scalar::K_NESTEROV] != static_cast<T>(0);
                    const T direction = looks_ahead ? staged + momentum * b : b;
                    theta = theta + scalar[Scalar::K_NEG_LEARNING_RATE] * direction;
                }
            };
        } // namespace

        std::size_t record_sgd_fused_plain(SushiBLAS::TaskRecorder& recorder,
                                           SushiRuntime::span<const SGDSlot> slots,
                                           const SushiBLAS::Tensor* overflow,
                                           const SushiBLAS::Tensor* clip, const char* task_name,
                                           SushiRuntime::OperationID op_id)
        {
            std::vector<BatchSlot<2, PlainUpdate>> batch;
            batch.reserve(slots.size());
            for (const SGDSlot& slot : slots)
                batch.push_back({{slot.parameter, slot.gradient}, {slot.scalars, slot.decays}});

            return record_slot_batches(recorder, batch, {true, false}, clip, overflow, task_name,
                                       op_id);
        }

        std::size_t record_sgd_fused_momentum(SushiBLAS::TaskRecorder& recorder,
                                              SushiRuntime::span<const SGDSlot> slots,
                                              const SushiBLAS::Tensor* overflow,
                                              const SushiBLAS::Tensor* clip, const char* task_name,
                                              SushiRuntime::OperationID op_id)
        {
            std::vector<BatchSlot<3, MomentumUpdate>> batch;
            batch.reserve(slots.size());
            for (const SGDSlot& slot : slots)
                batch.push_back({{slot.parameter, slot.gradient, slot.buffer},
                                 {slot.scalars, slot.decays}});

            return record_slot_batches(recorder, batch, {true, false, true}, clip, overflow,
                                       task_name, op_id);
        }
    } // namespace DeviceKernels
} // namespace SushiAI
