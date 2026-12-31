/**************************************************************************/
/* free_device_assignment.hpp                                             */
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
 * @file free_device_assignment.hpp
 * @brief Declares FreeDeviceAssignment, the assignment of an anchor-free step in kernels.
 * @author Mustafa Garip
 * @see modules/vision/training/README.md
 */

#pragma once

#include <memory>
#include <vector>

#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiRuntime/core/span.hpp>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/vision/detect/ground_truth.hpp>
#include <SushiAI/vision/training/free_objective.hpp>
#include <SushiAI/vision/training/target_assignment.hpp>

namespace SushiAI::Vision::Training
{
    /**
     * @brief Assigns what FreeHostAssignment assigns, with kernels that read the ports and write
     *        the leaves where they are, so that no port and no leaf is copied to the host.
     * @see docs/design/VISION/README.md
     */
    class FreeDeviceAssignment final : public TargetAssignment
    {
        public:
            /**
             * @brief Builds the assignment of @p objective, whose copy it keeps.
             * @return The assignment, or the refusal of FreeHostAssignment::make().
             */
            [[nodiscard]] static Result<std::unique_ptr<FreeDeviceAssignment>> make(
                const FreeObjective& objective) noexcept;

            FreeDeviceAssignment(const FreeDeviceAssignment&) = delete;
            FreeDeviceAssignment& operator=(const FreeDeviceAssignment&) = delete;
            FreeDeviceAssignment(FreeDeviceAssignment&&) = delete;
            FreeDeviceAssignment& operator=(FreeDeviceAssignment&&) = delete;
            ~FreeDeviceAssignment() override;

            [[nodiscard]] const std::vector<HostValue>& ports() const noexcept override;
            [[nodiscard]] const std::vector<HostValue>& leaves() const noexcept override;
            [[nodiscard]] Status check(
                const Detect::GroundTruthBatch& truth) const noexcept override;
            [[nodiscard]] Status bind(
                ExecutionBackend& backend,
                SushiRuntime::span<const SushiBLAS::Tensor* const> ports,
                SushiRuntime::span<SushiBLAS::Tensor* const> leaves) noexcept override;
            [[nodiscard]] Status assign(const Detect::GroundTruthBatch& truth) noexcept override;

            /** @brief Returns the objective that describes the ports and the leaves. */
            [[nodiscard]] const FreeObjective& objective() const noexcept;

            /**
             * @brief Sets the weight of the one-to-many loss; the one-to-one loss takes the
             *        rest of 1. The next assign() writes both into their leaves.
             * @pre @p weight lies in 0..1. Ignored by a model without a one-to-one copy.
             */
            void set_one_to_many_weight(float weight) noexcept;

            /** @brief Returns the weight of the one-to-many loss the next assign() writes. */
            [[nodiscard]] float one_to_many_weight() const noexcept;

        private:
            /** @brief Holds the kernels, their tensors and the recording. */
            class Program;

            /** @brief Takes the program make() built. */
            explicit FreeDeviceAssignment(std::unique_ptr<Program> program) noexcept;

            /// @brief Assigns the truth; never null.
            std::unique_ptr<Program> program_;
    };

} // namespace SushiAI::Vision::Training
