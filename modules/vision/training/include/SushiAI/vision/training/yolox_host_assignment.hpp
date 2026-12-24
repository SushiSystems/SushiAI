/**************************************************************************/
/* yolox_host_assignment.hpp                                              */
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
 * @file yolox_host_assignment.hpp
 * @brief Declares YoloxHostAssignment, the host assignment of a YOLOX training step.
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
#include <SushiAI/vision/detect/assignment.hpp>
#include <SushiAI/vision/detect/ground_truth.hpp>
#include <SushiAI/vision/detect/yolox/simota_assigner.hpp>
#include <SushiAI/vision/detect/yolox/yolox_anchors.hpp>
#include <SushiAI/vision/detect/yolox/yolox_decode.hpp>
#include <SushiAI/vision/detect/yolox/yolox_target_leaves.hpp>
#include <SushiAI/vision/training/host_assignment.hpp>
#include <SushiAI/vision/training/yolox_objective.hpp>

namespace SushiAI::Vision::Training
{
    /**
     * @brief Decodes the ports of a YOLOX head, assigns the truth with SimOTA and fills the
     *        leaves of YoloxObjective.
     * @see docs/design/VISION/README.md, "Phase 10".
     */
    class YoloxHostAssignment final : public HostAssignment
    {
        public:
            /**
             * @brief Builds the assignment of @p objective, whose copy it keeps.
             * @return The assignment, or the refusal of SimOTAAssigner::make().
             */
            [[nodiscard]] static Result<std::unique_ptr<YoloxHostAssignment>> make(
                const YoloxObjective& objective) noexcept;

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
            [[nodiscard]] const YoloxObjective& objective() const noexcept;

            /** @brief Returns the assignment the last assign() made. */
            [[nodiscard]] const Detect::Assignment& assignment() const noexcept;

            /**
             * @brief Sets whether the next run adds the L1 term; it writes the switch leaf.
             *        Ignored by an objective without L1 epochs.
             */
            void set_l1(bool enabled) noexcept;

            /** @brief Returns whether the next run adds the L1 term. */
            [[nodiscard]] bool l1() const noexcept;

        private:
            /** @brief Names where a leaf's values come from. */
            enum class Source : std::uint8_t
            {
                Targets,         /**< A per-cell array, split to its level. */
                ForegroundCount, /**< The matched cells of the batch. */
                L1Switch,        /**< 0 or 1. */
            };

            /** @brief Holds where one entry of leaves() is filled from. */
            struct LeafSource
            {
                Source source = Source::Targets;          /**< What fills it. */
                YoloxLeafKind kind = YoloxLeafKind::Grid; /**< The array of a cell leaf. */
                std::size_t level = 0;                    /**< The level of a cell leaf. */
                std::int64_t channels = 0;                /**< Values per cell of it. */
            };

            /** @brief Takes the parts make() built and lists the ports and the leaves. */
            YoloxHostAssignment(const YoloxObjective& objective,
                                Detect::Yolox::SimOTAAssigner assigner);

            /** @brief Lists the ports: classes, boxes and objectness of each level. */
            void list_ports();

            /** @brief Lists the leaves of the objective, then the count and the switch. */
            void list_leaves();

            /** @brief Decodes @p ports into boxes and scores of every cell. */
            [[nodiscard]] Status decode(
                SushiRuntime::span<const SushiRuntime::span<const float>> ports);

            /// @brief Describes the ports, the leaves and the settings.
            YoloxObjective objective_;

            /// @brief Holds the cells of every level.
            Detect::Yolox::YoloxAnchors anchors_;

            /// @brief Assigns the truth to the cells.
            Detect::Yolox::SimOTAAssigner assigner_;

            /// @brief Holds the ports, level by level.
            std::vector<HostValue> ports_;

            /// @brief Holds the leaves the host writes.
            std::vector<HostValue> leaves_;

            /// @brief Holds where each entry of leaves_ is filled from.
            std::vector<LeafSource> sources_;

            /// @brief Holds a view of each level's ports as the decoder reads them.
            std::vector<Detect::Yolox::YoloxLevel> views_;

            /// @brief Holds the boxes and scores of the last ports.
            Detect::Yolox::YoloxDecoded decoded_;

            /// @brief Holds the assignment of the last batch.
            Detect::Assignment assignment_;

            /// @brief Holds the arrays of the last assignment.
            Detect::Yolox::YoloxTargetLeaves targets_;

            /// @brief Holds whether the next run adds the L1 term.
            bool l1_ = false;
    };

} // namespace SushiAI::Vision::Training
