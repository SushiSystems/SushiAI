/**************************************************************************/
/* focal_tversky_objective.cpp                                            */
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
 * @file focal_tversky_objective.cpp
 * @brief Implements the focal Tversky objective and the factory a training file reaches it by.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/training/focal_tversky_objective.hpp>

#include <cmath>
#include <utility>

#include <SushiAI/config/section_reader.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/seam/seam.hpp>

#include "pixel_objective.hpp"
#include "region_leaves.hpp"

namespace SushiAI::Vision::Training
{
    namespace
    {
        /** @brief Names the keys of the weights and the exponent. */
        constexpr std::string_view K_FALSE_POSITIVE_KEY = "false_positive_weight";
        constexpr std::string_view K_FALSE_NEGATIVE_KEY = "false_negative_weight";
        constexpr std::string_view K_GAMMA_KEY = "gamma";

        /** @brief Returns InvalidDescription unless @p weights can weigh an index. */
        [[nodiscard]] Status validate_weights(const TverskyWeights& weights) noexcept
        {
            const double alpha = weights.false_positive;
            const double beta = weights.false_negative;
            SA_FAIL_IF(!(std::isfinite(alpha) && alpha >= 0.0 && std::isfinite(beta) &&
                         beta >= 0.0 && alpha + beta > 0.0),
                       StatusCode::InvalidDescription,
                       "{} takes a {} and a {} of at least 0, not both 0; got {} and {}",
                       K_FOCAL_TVERSKY_TYPE, K_FALSE_POSITIVE_KEY, K_FALSE_NEGATIVE_KEY, alpha,
                       beta);
            SA_FAIL_IF(!(std::isfinite(weights.gamma) && weights.gamma > 0.0),
                       StatusCode::InvalidDescription, "{} takes a {} above 0; got {}",
                       K_FOCAL_TVERSKY_TYPE, K_GAMMA_KEY, weights.gamma);
            return Status();
        }
    } // namespace

    Result<std::unique_ptr<FocalTverskyObjective>> FocalTverskyObjective::make(
        const PixelExtents& extents, const TverskyWeights& weights, std::int32_t ignore_index,
        DType dtype) noexcept
    {
        SA_TRY(Detail::validate_pixel_objective(extents, ignore_index, dtype,
                                                K_FOCAL_TVERSKY_TYPE));
        SA_TRY(validate_weights(weights));

        return SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate, [&]()
        {
            return std::unique_ptr<FocalTverskyObjective>(
                new FocalTverskyObjective(extents, weights, ignore_index, dtype));
        });
    }

    FocalTverskyObjective::FocalTverskyObjective(const PixelExtents& extents,
                                                 const TverskyWeights& weights,
                                                 std::int32_t ignore_index,
                                                 DType dtype) noexcept
        : extents_(extents), weights_(weights), ignore_index_(ignore_index), dtype_(dtype)
    {

    }

    void FocalTverskyObjective::declare(const Graph::GraphBuilder& builder,
                                        Train::ObjectiveLeaves& leaves) const
    {
        Detail::declare_region_leaves(builder, leaves, extents_, dtype_);
    }

    Result<Train::LossTrace> FocalTverskyObjective::loss(
        const Graph::GraphBuilder& builder, const Graph::Graph& graph,
        const NN::ModelOutputs& outputs, const Train::ObjectiveLeaves& leaves) const
    {
        SA_TRY_ASSIGN(const Graph::ValueID rows,
                      Detail::emit_pixel_rows(builder, outputs, extents_, K_FOCAL_TVERSKY_TYPE));
        SA_TRY_ASSIGN(const Graph::ValueID loss,
                      emit_focal_tversky(builder, graph, rows, Detail::region_operands(leaves),
                                         weights_));

        Train::LossTrace trace(loss);
        trace.add(Detail::K_PIXEL_ROWS_VALUE, rows);

        return trace;
    }

    Result<NN::ModelOutputs> FocalTverskyObjective::declare_metric_values(
        const Graph::GraphBuilder& builder, const NN::ModelOutputs& outputs,
        const Train::LossTrace& trace) const
    {
        return Detail::declare_pixel_classes(builder, outputs, trace, extents_,
                                             K_FOCAL_TVERSKY_TYPE);
    }

    Status FocalTverskyObjective::feed(const Data::Batch& batch,
                                       const Train::ObjectiveLeaves& leaves,
                                       Graph::TensorPool& pool) const
    {
        return Detail::feed_region_leaves(batch, leaves, pool, extents_.classes, ignore_index_);
    }

    Status FocalTverskyObjective::measure(const Train::StepView& step,
                                          Train::Metrics& metrics) const
    {
        return measure_segmentation(step, extents_, ignore_index_, metrics);
    }

    Result<std::unique_ptr<Train::Objective>> make_focal_tversky_objective(
        const Train::ObjectiveContext& given, const Config::Value& attributes,
        std::string_view context) noexcept
    {
        const std::string_view own_keys[] = {K_FALSE_POSITIVE_KEY, K_FALSE_NEGATIVE_KEY,
                                             K_GAMMA_KEY};
        SA_TRY_ASSIGN(const std::int32_t ignore_index,
                      Detail::read_ignore_index(attributes, context, own_keys));

        TverskyWeights weights;
        const Config::SectionReader reader(attributes, context);
        SA_TRY(reader.read_optional(K_FALSE_POSITIVE_KEY, weights.false_positive));
        SA_TRY(reader.read_optional(K_FALSE_NEGATIVE_KEY, weights.false_negative));
        SA_TRY(reader.read_optional(K_GAMMA_KEY, weights.gamma));

        SA_TRY_ASSIGN(const PixelExtents extents, Detail::read_pixel_extents(given, context));
        SA_TRY_ASSIGN(std::unique_ptr<FocalTverskyObjective> made,
                      FocalTverskyObjective::make(extents, weights, ignore_index));
        std::unique_ptr<Train::Objective> base = std::move(made);

        return std::move(base);
    }

} // namespace SushiAI::Vision::Training
