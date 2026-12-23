/**************************************************************************/
/* pixel_cross_entropy_objective.hpp                                      */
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
 * @file pixel_cross_entropy_objective.hpp
 * @brief Declares the per-pixel cross entropy: the mean over the pixels a mask does not ignore.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <memory>
#include <string_view>
#include <SushiAI/config/value.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/data/dataset.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/graph/tensor_pool.hpp>
#include <SushiAI/nn/model_outputs.hpp>
#include <SushiAI/train/batch_fed.hpp>
#include <SushiAI/train/metrics.hpp>
#include <SushiAI/train/objective.hpp>
#include <SushiAI/train/row_loss_source.hpp>
#include <SushiAI/train/objective_context.hpp>
#include <SushiAI/train/step_view.hpp>
#include <SushiAI/vision/segment/ignore_index.hpp>
#include <SushiAI/vision/training/pixel_extents.hpp>
#include <SushiAI/vision/training/segmentation_metrics.hpp>

namespace SushiAI::Vision::Training
{
    /** @brief Holds the "type" a training file states for the per-pixel cross entropy. */
    inline constexpr std::string_view K_PIXEL_CROSS_ENTROPY_TYPE = "pixel_cross_entropy";

    /** @brief Holds the role of the INT32 [R] leaf with the label of each pixel. */
    inline constexpr std::string_view K_PIXEL_TARGETS_LEAF = "targets";

    /** @brief Holds the role of the [R, 1] leaf of pixel weights. */
    inline constexpr std::string_view K_PIXEL_WEIGHTS_LEAF = "weights";

    /**
     * @brief Computes the mean cross entropy of [N, H, W, C] logits against an [N, H, W] mask,
     *        over the pixels that are not the ignore index.
     *
     * The loss reads one log-probability per pixel through K_TAKE_ALONG, so no one-hot
     * leaf is held and no product of the extents is indexed. README.md states what the two leaves cost.
     */
    class PixelCrossEntropyObjective final : public Train::Objective, public Train::BatchFed,
                                             public Train::RowLossSource
    {
        public:
            /**
             * @brief Builds the objective over the logits @p extents describe.
             * @param dtype The element type of the weight leaf, float32 or float64.
             * @return The objective, or InvalidDescription for an extent below 1, for an
             *         ignore index that names a class, or for another element type.
             */
            [[nodiscard]] static Result<std::unique_ptr<PixelCrossEntropyObjective>> make(
                const PixelExtents& extents,
                std::int32_t ignore_index = Segment::K_DEFAULT_IGNORE_INDEX,
                DType dtype = DType::Float32) noexcept;

            /** @brief Declares the two leaves and requires the INT32 [H, W] mask role. */
            void declare(const Graph::GraphBuilder& builder,
                         Train::ObjectiveLeaves& leaves) const override;

            /**
             * @brief Emits emit_pixel_cross_entropy() over the model's only output.
             * @pre @p outputs holds one NHWC value of the extents make() was given; anything
             *      else stops the process.
             */
            [[nodiscard]] Result<Train::LossTrace> loss(
                const Graph::GraphBuilder& builder, const Graph::Graph& graph,
                const NN::ModelOutputs& outputs,
                const Train::ObjectiveLeaves& leaves) const override;

            /**
             * @brief Emits the class of each pixel on the device with declare_pixel_classes(),
             *        over the rows loss() kept in @p trace, or over rows of its own when the
             *        trace holds none.
             * @pre @p outputs holds one NHWC value of the extents make() was given; anything
             *      else stops the process.
             * @return The INT64 [N * H * W] value under K_PIXEL_CLASSES_VALUE.
             */
            /** @brief Emits each pixel's loss, for a hard example miner. */
            [[nodiscard]] Result<Train::RowLosses> row_losses(
                const Graph::GraphBuilder& builder, const Graph::Graph& graph,
                const NN::ModelOutputs& outputs,
                const Train::ObjectiveLeaves& leaves) const override;

            [[nodiscard]] Result<NN::ModelOutputs> declare_metric_values(
                const Graph::GraphBuilder& builder, const NN::ModelOutputs& outputs,
                const Train::LossTrace& trace) const override;

            /**
             * @brief Writes both leaves from the mask role with fill_pixel_targets().
             * @return InvalidDescription for a batch with no mask role, or what the fill
             *         refuses.
             */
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

            /** @brief Returns "pixel_cross_entropy". */
            std::string_view name() const noexcept override
            {
                return K_PIXEL_CROSS_ENTROPY_TYPE;
            }

            /** @brief Returns the extents of the logits. */
            [[nodiscard]] const PixelExtents& extents() const noexcept { return extents_; }

            /** @brief Returns the mask value of a pixel that takes no part in the loss. */
            [[nodiscard]] std::int32_t ignore_index() const noexcept { return ignore_index_; }

        private:
            /** @brief Stores what make() has checked. */
            PixelCrossEntropyObjective(const PixelExtents& extents, std::int32_t ignore_index,
                                       DType dtype) noexcept;

            /// @brief The extents of the logits.
            PixelExtents extents_{};

            /// @brief The mask value of a pixel that takes no part in the loss.
            std::int32_t ignore_index_ = Segment::K_DEFAULT_IGNORE_INDEX;

            /// @brief The element type of the weight leaf.
            DType dtype_ = DType::Float32;
    };

    /**
     * @brief Builds a per-pixel cross entropy from the one output of @p given.
     * @param attributes The objective's own keys; it reads "ignore_index" alone.
     * @param context What to call this objective in a diagnostic.
     * @return The objective, or InvalidDescription for a key, for a model that does not
     *         publish one [N, H, W, C] output at the size of its input, for data of more
     *         classes than C, or for what PixelCrossEntropyObjective::make refuses.
     */
    [[nodiscard]] Result<std::unique_ptr<Train::Objective>> make_pixel_cross_entropy_objective(
        const Train::ObjectiveContext& given, const Config::Value& attributes,
        std::string_view context) noexcept;

} // namespace SushiAI::Vision::Training
