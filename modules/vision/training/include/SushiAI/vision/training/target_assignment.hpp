/**************************************************************************/
/* target_assignment.hpp                                                  */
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
 * @file target_assignment.hpp
 * @brief Declares TargetAssignment, what fills the loss leaves between two passes of a step.
 * @author Mustafa Garip
 * @see modules/vision/training/README.md
 */

#pragma once

#include <vector>

#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiRuntime/core/span.hpp>

#include <SushiAI/failure/status.hpp>
#include <SushiAI/vision/detect/ground_truth.hpp>
#include <SushiAI/vision/training/host_assignment.hpp>

namespace SushiAI
{
    class ExecutionBackend;
} // namespace SushiAI

namespace SushiAI::Vision::Training
{
    /**
     * @brief Assigns the truth of one batch over the tensors the first pass wrote and fills the
     *        tensors the second pass reads.
     * @see docs/design/VISION/README.md
     */
    class TargetAssignment
    {
        public:
            /** @brief Destroys the assignment through its interface. */
            virtual ~TargetAssignment() = default;

            /** @brief Returns the outputs of the model the assignment reads. */
            [[nodiscard]] virtual const std::vector<HostValue>& ports() const noexcept = 0;

            /** @brief Returns the leaves of the loss the assignment writes. */
            [[nodiscard]] virtual const std::vector<HostValue>& leaves() const noexcept = 0;

            /** @brief Returns Incompatible or InvalidDescription for a truth assign() refuses. */
            [[nodiscard]] virtual Status check(
                const Detect::GroundTruthBatch& truth) const noexcept = 0;

            /**
             * @brief Takes the float32 tensors every later assign() reads and writes.
             * @param ports One tensor per entry of ports(), in its order.
             * @param leaves One tensor per entry of leaves(), in its order.
             * @pre The backend and the tensors outlive the assignment or the next bind().
             * @return InvalidDescription for another count, or the failure of an allocation.
             */
            [[nodiscard]] virtual Status bind(
                ExecutionBackend& backend,
                SushiRuntime::span<const SushiBLAS::Tensor* const> ports,
                SushiRuntime::span<SushiBLAS::Tensor* const> leaves) noexcept = 0;

            /**
             * @brief Assigns @p truth over the ports and returns once every leaf is written.
             * @pre bind() succeeded and check() accepted @p truth.
             * @return InvalidDescription for a port with a value that is not finite, or the
             *         failure of a copy or a kernel.
             */
            [[nodiscard]] virtual Status assign(const Detect::GroundTruthBatch& truth) noexcept = 0;
    };

} // namespace SushiAI::Vision::Training
