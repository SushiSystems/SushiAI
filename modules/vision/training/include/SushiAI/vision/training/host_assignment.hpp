/**************************************************************************/
/* host_assignment.hpp                                                    */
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
 * @file host_assignment.hpp
 * @brief Declares HostAssignment, what the host does between the two passes of a detection step.
 * @author Mustafa Garip
 * @see modules/vision/training/README.md
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <SushiRuntime/core/span.hpp>

#include <SushiAI/failure/status.hpp>
#include <SushiAI/vision/detect/ground_truth.hpp>

namespace SushiAI::Vision::Training
{
    /** @brief Names one value of a training graph the host reads or writes, as float32. */
    struct HostValue
    {
        std::string name;          /**< A model output's name, or a loss leaf's role. */
        std::int64_t elements = 0; /**< Floats the value holds. */
    };

    /**
     * @brief Assigns the truth of one batch from the ports of the first pass and fills the
     *        leaves the second pass reads.
     */
    class HostAssignment
    {
        public:
            /** @brief Destroys the assignment through its interface. */
            virtual ~HostAssignment() = default;

            /** @brief Returns the outputs of the model the host reads after the first pass. */
            [[nodiscard]] virtual const std::vector<HostValue>& ports() const noexcept = 0;

            /** @brief Returns the leaves of the loss the host writes before the second pass. */
            [[nodiscard]] virtual const std::vector<HostValue>& leaves() const noexcept = 0;

            /** @brief Returns Incompatible or InvalidDescription for a truth assign() refuses. */
            [[nodiscard]] virtual Status check(
                const Detect::GroundTruthBatch& truth) const noexcept = 0;

            /**
             * @brief Assigns @p truth over the values of the ports.
             * @param ports The values of each entry of ports(), in its order.
             * @return InvalidDescription for a port of another size or a non-finite value.
             * @pre check() accepted @p truth.
             */
            [[nodiscard]] virtual Status assign(
                SushiRuntime::span<const SushiRuntime::span<const float>> ports,
                const Detect::GroundTruthBatch& truth) noexcept = 0;

            /**
             * @brief Writes leaf @p leaf of the last assign() into @p values.
             * @param leaf An index into leaves().
             * @param values Receives as many floats as that leaf holds.
             * @return InvalidDescription if @p values has another size.
             */
            [[nodiscard]] virtual Status write_leaf(
                std::size_t leaf, SushiRuntime::span<float> values) const noexcept = 0;
    };

} // namespace SushiAI::Vision::Training
