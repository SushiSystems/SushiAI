/**************************************************************************/
/* yolox_objective.hpp                                                    */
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
 * @file yolox_objective.hpp
 * @brief Declares YoloxObjective, the training objective of a YOLOX detector.
 * @author Mustafa Garip
 * @see modules/vision/training/README.md
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/nn/model_outputs.hpp>
#include <SushiAI/optim/gradient_reduction.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/train/objective.hpp>
#include <SushiAI/vision/detect/yolox/yolox_task.hpp>
#include <SushiAI/vision/training/step_losses.hpp>
#include <SushiAI/vision/training/yolox_loss_settings.hpp>
#include <SushiAI/vision/training/yolox_loss_terms.hpp>
#include <SushiAI/vision/training/yolox_model_facts.hpp>

namespace SushiAI::Vision::Training
{
    /** @brief Holds what an update makes of the batches: each YOLOX loss is already a mean. */
    inline constexpr Optim::GradientReduction K_YOLOX_GRADIENT_REDUCTION =
        Optim::GradientReduction::Mean;

    /** @brief Holds the "type" of an objective section that trains a YOLOX detector. */
    inline constexpr std::string_view K_YOLOX_OBJECTIVE_TYPE = "yolox";

    /** @brief Holds the role of the `[1]` count of matched cells every term divides by. */
    inline constexpr std::string_view K_YOLOX_FOREGROUND_ROLE = "yolox.foreground_count";

    /** @brief Holds the role of the `[1]` switch of the L1 term, 0 or 1; absent without L1. */
    inline constexpr std::string_view K_YOLOX_L1_SWITCH_ROLE = "yolox.l1_switch";

    /** @brief Names the value that holds the box term of the loss, before its gain. */
    inline constexpr std::string_view K_YOLOX_BOX_VALUE = "yolox.box";

    /** @brief Names the value that holds the objectness term of the loss. */
    inline constexpr std::string_view K_YOLOX_OBJECTNESS_VALUE = "yolox.objectness";

    /** @brief Names the value that holds the class term of the loss. */
    inline constexpr std::string_view K_YOLOX_CLASSES_VALUE = "yolox.classes";

    /** @brief Names the value that holds the L1 term; absent without L1 epochs. */
    inline constexpr std::string_view K_YOLOX_L1_VALUE = "yolox.l1";

    /** @brief Names which array of a level a YOLOX leaf holds. */
    enum class YoloxLeafKind : std::uint8_t
    {
        Grid,              /**< `[B, H, W, 2]` column and row of each cell. */
        BoxMask,           /**< `[B, H, W, 4]` 1 on a matched cell. */
        BoxTargets,        /**< `[B, H, W, 4]` x1 y1 x2 y2 in cells. */
        BoxWeights,        /**< `[B, H, W, 1]`. */
        ObjectnessTargets, /**< `[B, H, W, 1]`. */
        ObjectnessWeights, /**< `[B, H, W, 1]`. */
        ClassTargets,      /**< `[B, H, W, C]`. */
        ClassWeights,      /**< `[B, H, W, C]`. */
        L1Targets,         /**< `[B, H, W, 4]`. */
        L1Weights,         /**< `[B, H, W, 4]`. */
    };

    /** @brief Describes one leaf of one level. */
    struct YoloxLeaf
    {
        YoloxLeafKind kind = YoloxLeafKind::Grid; /**< Which array it holds. */
        std::size_t level = 0;                    /**< The level it belongs to. */
        std::string role;                         /**< Its role and debug name. */
        Shape shape;                              /**< `[B, H, W, channels]`. */
    };

    /**
     * @brief Trains the ports of a YOLOX head on the leaves its step's host stage assigns.
     * @see docs/design/VISION/README.md, "Phase 10".
     */
    class YoloxObjective final : public Train::Objective
    {
        public:
            /**
             * @brief Checks the description and builds the objective.
             * @param batch Images per step, B.
             * @return The objective, or InvalidDescription for a batch below 1, facts with no
             *         level or class, or settings validate_yolox_loss_settings() refuses.
             */
            [[nodiscard]] static Result<YoloxObjective> make(
                YoloxModelFacts facts, Detect::Yolox::YoloxTask task, std::int64_t batch,
                YoloxLossSettings settings, bool reads_sample_weight = false) noexcept;

            /** @brief Declares every leaf, the foreground count and, with L1, its switch. */
            void declare(const Graph::GraphBuilder& builder,
                         Train::ObjectiveLeaves& leaves) const override;

            /**
             * @brief Emits emit_yolox_detection_loss() over the ports and the leaves.
             * @return The `[1]` total with each term under its value name.
             * @pre @p outputs are the outputs the facts were derived from.
             */
            [[nodiscard]] Result<Train::LossTrace> loss(
                const Graph::GraphBuilder& builder, const Graph::Graph& graph,
                const NN::ModelOutputs& outputs,
                const Train::ObjectiveLeaves& leaves) const override;

            /** @brief Publishes the terms loss() kept in @p trace, each under its name. */
            [[nodiscard]] Result<NN::ModelOutputs> declare_metric_values(
                const Graph::GraphBuilder& builder, const NN::ModelOutputs& outputs,
                const Train::LossTrace& trace) const override;

            /** @brief Returns K_YOLOX_OBJECTIVE_TYPE. */
            std::string_view name() const noexcept override;

            /** @brief Returns every leaf the loss reads, level by level. */
            [[nodiscard]] const std::vector<YoloxLeaf>& leaves() const noexcept;

            /** @brief Returns the facts the traced outputs state. */
            [[nodiscard]] const YoloxModelFacts& facts() const noexcept;

            /** @brief Returns the task section the assigner settings come from. */
            [[nodiscard]] const Detect::Yolox::YoloxTask& task() const noexcept;

            /** @brief Returns the images per step, B. */
            [[nodiscard]] std::int64_t batch() const noexcept;

            /** @brief Returns the factors of the loss. */
            [[nodiscard]] const YoloxLossSettings& settings() const noexcept;

            /** @brief Returns true when each image's loss is scaled by its 'sample_weight'. */
            [[nodiscard]] bool reads_sample_weight() const noexcept;

        private:
            /** @brief Stores a description make() has checked and lists the leaves. */
            YoloxObjective(YoloxModelFacts facts, Detect::Yolox::YoloxTask task,
                           std::int64_t batch, YoloxLossSettings settings,
                           bool reads_sample_weight);

            /// @brief Holds the levels, ports and classes of the model.
            YoloxModelFacts facts_;

            /// @brief Holds the assigner settings.
            Detect::Yolox::YoloxTask task_;

            /// @brief Holds the images per step, B.
            std::int64_t batch_ = 0;

            /// @brief Holds the factors of the loss.
            YoloxLossSettings settings_;

            /// @brief Holds every leaf the loss reads.
            std::vector<YoloxLeaf> leaves_;

            /// @brief Holds whether the loss reads 'sample_weight'.
            bool reads_sample_weight_ = false;
    };

    /** @brief Returns the loss and terms of @p losses of a step over a YoloxObjective. */
    [[nodiscard]] YoloxLossTerms yolox_loss_terms(const StepLosses& losses) noexcept;

} // namespace SushiAI::Vision::Training
