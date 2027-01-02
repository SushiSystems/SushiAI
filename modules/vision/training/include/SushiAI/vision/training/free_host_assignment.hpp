/**************************************************************************/
/* free_host_assignment.hpp                                               */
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
 * @file free_host_assignment.hpp
 * @brief Declares FreeHostAssignment, the host assignment of an anchor-free training step.
 * @author Mustafa Garip
 * @see modules/vision/training/README.md
 */

#pragma once

#include <cstddef>
#include <memory>
#include <vector>

#include <SushiRuntime/core/span.hpp>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/vision/detect/ground_truth.hpp>
#include <SushiAI/vision/training/free_assignment_stage.hpp>
#include <SushiAI/vision/training/free_objective.hpp>
#include <SushiAI/vision/training/host_assignment.hpp>

namespace SushiAI::Vision::Training
{
    /**
     * @brief Assigns the truth over the one-to-many ports, and over the one-to-one ports of a
     *        model with that copy, and fills the leaves of FreeObjective.
     * @see the ultralytics detectors plan in the version history, section 4.
     */
    class FreeHostAssignment final : public HostAssignment
    {
        public:
            /**
             * @brief Builds the assignment of @p objective, whose copy it keeps.
             * @return The assignment, or the refusal of FreeAssignmentStage::make().
             */
            [[nodiscard]] static Result<std::unique_ptr<FreeHostAssignment>> make(
                const FreeObjective& objective) noexcept;

            [[nodiscard]] const std::vector<HostValue>& ports() const noexcept override;
            [[nodiscard]] const std::vector<HostValue>& leaves() const noexcept override;
            [[nodiscard]] Status check(
                const Detect::GroundTruthBatch& truth) const noexcept override;
            [[nodiscard]] Status assign(
                SushiRuntime::span<const SushiRuntime::span<const float>> ports,
                const Detect::GroundTruthBatch& truth) noexcept override;
            [[nodiscard]] Status write_leaf(
                std::size_t leaf, SushiRuntime::span<float> values) const noexcept override;

            /** @brief Returns the objective that describes the ports and the leaves. */
            [[nodiscard]] const FreeObjective& objective() const noexcept;

            /** @brief Returns the one-to-many stage as the last assign() left it. */
            [[nodiscard]] const FreeAssignmentStage& stage() const noexcept;

            /**
             * @brief Sets the weight of the one-to-many loss; the one-to-one loss takes the
             *        rest of 1. The next run writes both into their leaves.
             * @pre @p weight lies in 0..1. Ignored by a model without a one-to-one copy.
             */
            void set_one_to_many_weight(float weight) noexcept;

            /** @brief Returns the weight of the one-to-many loss the next run writes. */
            [[nodiscard]] float one_to_many_weight() const noexcept;

        private:
            /** @brief Names where a leaf's values come from. */
            enum class Source : std::uint8_t
            {
                Stage,            /**< A leaf of one copy's assignment stage. */
                Projection,       /**< The bin values of the distribution. */
                OneToManyWeight,  /**< The weight of the one-to-many loss. */
                OneToOneWeight,   /**< The weight of the one-to-one loss. */
            };

            /** @brief Holds where one entry of leaves() is filled from. */
            struct LeafSource
            {
                Source source = Source::Stage; /**< What fills it. */
                std::size_t copy = 0;          /**< The copy of a stage leaf. */
                std::size_t index = 0;         /**< The stage's index of a stage leaf. */
            };

            /** @brief Takes the parts make() built and lists the ports and the leaves. */
            FreeHostAssignment(const FreeObjective& objective,
                               std::vector<FreeAssignmentStage> stages);

            /** @brief Lists the ports of every copy, boxes then scores of each level. */
            void list_ports();

            /** @brief Lists the leaves the loss reads, then the projection and the weights. */
            void list_leaves();

            /// @brief Describes the ports, the leaves and the gains.
            FreeObjective objective_;

            /// @brief Holds the one-to-many stage, then the one-to-one stage when there is one.
            std::vector<FreeAssignmentStage> stages_;

            /// @brief Holds the ports, the one-to-many copy first.
            std::vector<HostValue> ports_;

            /// @brief Holds the leaves the host writes.
            std::vector<HostValue> leaves_;

            /// @brief Holds where each entry of leaves_ is filled from.
            std::vector<LeafSource> sources_;

            /// @brief Holds a view of each level's ports as a stage reads them.
            std::vector<FreeLevelViews> views_;

            /// @brief Holds the weight of the one-to-many loss the next run writes.
            float one_to_many_weight_ = 1.0f;
    };

} // namespace SushiAI::Vision::Training
