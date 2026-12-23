/**************************************************************************/
/* focal_tversky_objective.hpp                                            */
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
 * @file focal_tversky_objective.hpp
 * @brief Declares the focal Tversky objective of semantic segmentation.
 * @author Mustafa Garip
 * @see modules/vision/training/README.md
 */

#pragma once

#include <cstdint>
#include <memory>
#include <string_view>

#include <SushiRuntime/core/span.hpp>
#include <SushiAI/config/value.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/train/objective.hpp>
#include <SushiAI/train/objective_context.hpp>
#include <SushiAI/vision/segment/ignore_index.hpp>
#include <SushiAI/vision/training/pixel_extents.hpp>
#include <SushiAI/vision/training/pixel_losses.hpp>
#include <SushiAI/vision/training/segmentation_metrics.hpp>

namespace SushiAI::Vision::Training
{
    /** @brief Holds the "type" a training file states for the focal Tversky objective. */
    inline constexpr std::string_view K_FOCAL_TVERSKY_TYPE = "focal_tversky";

    /**
     * @brief Computes emit_focal_tversky() of softmax([N, H, W, C] logits) against an
     *        [N, H, W] mask, averaged over the classes a kept pixel holds.
     *
     * Its leaves are the ones DiceObjective declares, filled by fill_dice_targets().
     */
    class FocalTverskyObjective final : public Train::Objective, public Train::BatchFed
    {
        public:
            /**
             * @brief Builds the objective over the logits @p extents describe.
             * @param dtype The element type of the three real leaves, float32 or float64.
             * @return The objective, or InvalidDescription for what DiceObjective::make()
             *         refuses, a weight below 0, two weights of 0, or a gamma of at most 0.
             */
            [[nodiscard]] static Result<std::unique_ptr<FocalTverskyObjective>> make(
                const PixelExtents& extents, const TverskyWeights& weights = {},
                std::int32_t ignore_index = Segment::K_DEFAULT_IGNORE_INDEX,
                DType dtype = DType::Float32) noexcept;

            /** @brief Declares the four leaves and requires the INT32 [H, W] mask role. */
            void declare(const Graph::GraphBuilder& builder,
                         Train::ObjectiveLeaves& leaves) const override;

            /**
             * @brief Emits emit_focal_tversky() over the model's only output.
             * @pre @p outputs holds one NHWC value of the extents make() was given.
             */
            [[nodiscard]] Result<Train::LossTrace> loss(
                const Graph::GraphBuilder& builder, const Graph::Graph& graph,
                const NN::ModelOutputs& outputs,
                const Train::ObjectiveLeaves& leaves) const override;

            /** @brief Emits the class of each pixel, as DiceObjective does. */
            [[nodiscard]] Result<NN::ModelOutputs> declare_metric_values(
                const Graph::GraphBuilder& builder, const NN::ModelOutputs& outputs,
                const Train::LossTrace& trace) const override;

            /** @brief Writes the four leaves from the mask role with fill_dice_targets(). */
            [[nodiscard]] Status feed(const Data::Batch& batch,
                                      const Train::ObjectiveLeaves& leaves,
                                      Graph::TensorPool& pool) const override;

            /** @brief Appends "mean_iou" and "pixel_accuracy" with measure_segmentation(). */
            [[nodiscard]] Status measure(const Train::StepView& step,
                                         Train::Metrics& metrics) const override;

            /** @brief Returns the names measure_segmentation() appends. */
            [[nodiscard]] SushiRuntime::span<const std::string_view> metric_names()
                const noexcept override
            {
                return segmentation_metric_names();
            }

            /** @brief Returns "focal_tversky". */
            std::string_view name() const noexcept override { return K_FOCAL_TVERSKY_TYPE; }

            /** @brief Returns the weights and the focusing exponent. */
            [[nodiscard]] const TverskyWeights& weights() const noexcept { return weights_; }

        private:
            /** @brief Stores what make() has checked. */
            FocalTverskyObjective(const PixelExtents& extents, const TverskyWeights& weights,
                                  std::int32_t ignore_index, DType dtype) noexcept;

            /// @brief The extents of the logits.
            PixelExtents extents_{};

            /// @brief The weights of the index and the focusing exponent.
            TverskyWeights weights_{};

            /// @brief The mask value of a pixel that takes no part in the loss.
            std::int32_t ignore_index_ = Segment::K_DEFAULT_IGNORE_INDEX;

            /// @brief The element type of the three real leaves.
            DType dtype_ = DType::Float32;
    };

    /**
     * @brief Builds a focal Tversky objective from the one output of @p given.
     * @param attributes "ignore_index", "false_positive_weight", "false_negative_weight" and
     *        "gamma", all optional; any other key is refused.
     * @param context What to call this objective in a diagnostic.
     * @return The objective, or InvalidDescription as make_dice_objective() or make() give it.
     */
    [[nodiscard]] Result<std::unique_ptr<Train::Objective>> make_focal_tversky_objective(
        const Train::ObjectiveContext& given, const Config::Value& attributes,
        std::string_view context) noexcept;

} // namespace SushiAI::Vision::Training
