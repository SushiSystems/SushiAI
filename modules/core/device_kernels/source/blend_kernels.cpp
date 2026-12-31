/**************************************************************************/
/* blend_kernels.cpp                                                      */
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
 * @file blend_kernels.cpp
 * @brief Implements the kernel that moves tensors towards others by fixed weights.
 * @author Mustafa Garip
 */

#include <SushiAI/device_kernels/graph_kernels.hpp>

#include <cstddef>
#include <type_traits>
#include <vector>

#include "slot_batch.hpp"

namespace SushiAI
{
    namespace DeviceKernels
    {
        namespace
        {
            /**
             * @brief Holds one weight in float32 and as it was given, so that a float32
             *        kernel runs on a device without float64.
             */
            class Weight final
            {
                public:
                    /** @brief Holds zero. */
                    Weight() noexcept = default;

                    /** @brief Holds @p value. */
                    explicit Weight(double value) noexcept
                        : single_(static_cast<float>(value)), precise_(value)
                    {

                    }

                    /** @brief Returns the weight in the element type T. */
                    template<typename T>
                    [[nodiscard]] T as() const noexcept
                    {
                        if constexpr (std::is_same_v<T, double>)
                            return precise_;
                        else
                            return static_cast<T>(single_);
                    }

                private:
                    /// @brief The weight rounded to float32.
                    float single_ = 0.0f;

                    /// @brief The weight as it was given.
                    double precise_ = 0.0;
            };

            /** @brief Moves one element of a target towards its source. */
            struct Blend
            {
                /** @brief The scalars it reads of the step: its weights are fixed. */
                static constexpr std::size_t K_SCALARS = 0;

                Weight kept;  /**< The weight of what the target holds. */
                Weight added; /**< The weight of the source. */

                /** @brief Moves @p target; a weight of 0 leaves what it held unread. */
                template<typename T>
                void operator()(T& target, T& source, const StepReads<T>&) const
                {
                    const T moved = added.as<T>() * source;
                    const T weight = kept.as<T>();
                    target = weight == static_cast<T>(0) ? moved : weight * target + moved;
                }
            };
        } // namespace

        std::size_t record_blends(SushiBLAS::TaskRecorder& recorder,
                                  SushiRuntime::span<const BlendSlot> slots, const char* task_name,
                                  SushiRuntime::OperationID op_id)
        {
            std::vector<BatchSlot<2, Blend>> batch;
            batch.reserve(slots.size());
            for (const BlendSlot& slot : slots)
                batch.push_back({{slot.target, slot.source},
                                 {Weight(slot.kept), Weight(slot.added)}});

            return record_slot_batches(recorder, batch, {true, false}, nullptr, nullptr, task_name,
                                       op_id);
        }
    } // namespace DeviceKernels
} // namespace SushiAI
