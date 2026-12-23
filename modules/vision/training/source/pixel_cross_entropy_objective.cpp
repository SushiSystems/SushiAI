/**************************************************************************/
/* pixel_cross_entropy_objective.cpp                                      */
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
 * @file pixel_cross_entropy_objective.cpp
 * @brief Implements the per-pixel cross entropy and the factory a training file reaches it by.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/training/pixel_cross_entropy_objective.hpp>

#include <utility>
#include <SushiAI/seam/seam.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/data/roles.hpp>
#include <SushiAI/data/target.hpp>
#include <SushiAI/train/batch_role.hpp>
#include <SushiAI/vision/training/pixel_losses.hpp>
#include <SushiAI/vision/training/pixel_targets.hpp>
#include <SushiAI/vision/training/segmentation_metrics.hpp>

#include "pixel_objective.hpp"

namespace SushiAI::Vision::Training
{
    Result<std::unique_ptr<PixelCrossEntropyObjective>> PixelCrossEntropyObjective::make(
        const PixelExtents& extents, std::int32_t ignore_index, DType dtype) noexcept
    {
        SA_TRY(Detail::validate_pixel_objective(extents, ignore_index, dtype,
                                                K_PIXEL_CROSS_ENTROPY_TYPE));

        return SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate, [&]()
        {
            return std::unique_ptr<PixelCrossEntropyObjective>(
                new PixelCrossEntropyObjective(extents, ignore_index, dtype));
        });
    }

    PixelCrossEntropyObjective::PixelCrossEntropyObjective(const PixelExtents& extents,
                                                           std::int32_t ignore_index,
                                                           DType dtype) noexcept
        : extents_(extents), ignore_index_(ignore_index), dtype_(dtype)
    {

    }

    void PixelCrossEntropyObjective::declare(const Graph::GraphBuilder& builder,
                                             Train::ObjectiveLeaves& leaves) const
    {
        const std::int64_t pixels = extents_.pixels();

        // The leaf holds each pixel's label, the ignore index included; TAKE_ALONG reads it as 0.
        leaves.add(K_PIXEL_TARGETS_LEAF,
                   builder.input(Shape{pixels}, K_PIXEL_TARGETS_LEAF, DType::Int32));
        leaves.add(K_PIXEL_WEIGHTS_LEAF,
                   builder.input(Shape{pixels, 1}, K_PIXEL_WEIGHTS_LEAF, dtype_));
        leaves.require(Detail::describe_mask_role(extents_));
    }

    Result<Train::LossTrace> PixelCrossEntropyObjective::loss(
        const Graph::GraphBuilder& builder, const Graph::Graph& graph,
        const NN::ModelOutputs& outputs, const Train::ObjectiveLeaves& leaves) const
    {
        SA_TRY_ASSIGN(const Graph::ValueID rows,
                      Detail::emit_pixel_rows(builder, outputs, extents_,
                                              K_PIXEL_CROSS_ENTROPY_TYPE));
        SA_TRY_ASSIGN(const Graph::ValueID loss,
                      emit_pixel_cross_entropy(builder, graph, rows,
                                               leaves.at(K_PIXEL_TARGETS_LEAF),
                                               leaves.at(K_PIXEL_WEIGHTS_LEAF)));

        Train::LossTrace trace(loss);
        trace.add(Detail::K_PIXEL_ROWS_VALUE, rows);

        return trace;
    }

    Result<Train::RowLosses> PixelCrossEntropyObjective::row_losses(
        const Graph::GraphBuilder& builder, const Graph::Graph&,
        const NN::ModelOutputs& outputs, const Train::ObjectiveLeaves& leaves) const
    {
        SA_TRY_ASSIGN(const Graph::ValueID rows,
                      Detail::emit_pixel_rows(builder, outputs, extents_,
                                              K_PIXEL_CROSS_ENTROPY_TYPE));

        // A label outside [0, classes), the ignore index, picks nothing and weighs nothing.
        const Graph::Traced picked = builder.take_along(builder.log_softmax(rows),
                                                        leaves.at(K_PIXEL_TARGETS_LEAF));

        Train::RowLosses result;
        SA_TRY_ASSIGN(result.values, builder.scale(picked, -1.0));
        SA_TRY_ASSIGN(result.weights, builder.reshape(leaves.at(K_PIXEL_WEIGHTS_LEAF),
                                                      Shape{extents_.pixels()}));
        result.kept.add(Detail::K_PIXEL_ROWS_VALUE, rows);

        return result;
    }

    Result<NN::ModelOutputs> PixelCrossEntropyObjective::declare_metric_values(
        const Graph::GraphBuilder& builder, const NN::ModelOutputs& outputs,
        const Train::LossTrace& trace) const
    {
        return Detail::declare_pixel_classes(builder, outputs, trace, extents_,
                                             K_PIXEL_CROSS_ENTROPY_TYPE);
    }

    Status PixelCrossEntropyObjective::feed(const Data::Batch& batch,
                                            const Train::ObjectiveLeaves& leaves,
                                            Graph::TensorPool& pool) const
    {
        SA_TRY_ASSIGN(const Data::BatchTarget* const mask,
                      Train::require_batch_role(batch, Data::K_ROLE_MASK));
        SA_TRY_ASSIGN(SushiBLAS::Tensor* const labels,
                      Train::find_leaf_tensor(leaves, K_PIXEL_TARGETS_LEAF, pool));
        SA_TRY_ASSIGN(SushiBLAS::Tensor* const weights,
                      Train::find_leaf_tensor(leaves, K_PIXEL_WEIGHTS_LEAF, pool));

        return fill_pixel_targets(mask->values, extents_.classes, ignore_index_, *labels,
                                  *weights);
    }

    Status PixelCrossEntropyObjective::measure(const Train::StepView& step,
                                               Train::Metrics& metrics) const
    {
        return measure_segmentation(step, extents_, ignore_index_, metrics);
    }

    Result<std::unique_ptr<Train::Objective>> make_pixel_cross_entropy_objective(
        const Train::ObjectiveContext& given, const Config::Value& attributes,
        std::string_view context) noexcept
    {
        SA_TRY_ASSIGN(const std::int32_t ignore_index,
                      Detail::read_ignore_index(attributes, context));
        SA_TRY_ASSIGN(const PixelExtents extents, Detail::read_pixel_extents(given, context));
        SA_TRY_ASSIGN(std::unique_ptr<PixelCrossEntropyObjective> made,
                      PixelCrossEntropyObjective::make(extents, ignore_index));
        std::unique_ptr<Train::Objective> base = std::move(made);

        return std::move(base);
    }

} // namespace SushiAI::Vision::Training
