/**************************************************************************/
/* pixel_objective.hpp                                                    */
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
 * @file pixel_objective.hpp
 * @brief Declares what the objectives over [N, H, W, C] logits and a mask share.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <string_view>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/config/value.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/data/target.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/nn/model_outputs.hpp>
#include <SushiAI/train/loss_trace.hpp>
#include <SushiAI/train/objective_context.hpp>
#include <SushiAI/vision/training/pixel_extents.hpp>

namespace SushiAI::Vision::Training::Detail
{
    /** @brief Names the key that holds the index of a pixel of no class. */
    inline constexpr std::string_view K_IGNORE_INDEX_KEY = "ignore_index";

    /** @brief Names the value of a LossTrace that holds the logits viewed as [R, C] rows. */
    inline constexpr std::string_view K_PIXEL_ROWS_VALUE = "pixel.rows";

    /**
     * @brief Returns InvalidDescription unless the leaves of a per-pixel objective can be made.
     * @param objective Names the objective in the message.
     * @return InvalidDescription for an extent below 1, an ignore index that names a class, or
     *         an element type that is neither float32 nor float64.
     */
    [[nodiscard]] Status validate_pixel_objective(const PixelExtents& extents,
                                                  std::int32_t ignore_index, DType dtype,
                                                  std::string_view objective);

    /** @brief Returns the description of the mask role: int32 [H, W] of any class count. */
    [[nodiscard]] Data::TargetDescription describe_mask_role(const PixelExtents& extents);

    /**
     * @brief Emits the only output of @p outputs viewed as [N * H * W, C] rows.
     *
     * A loss emits the rows once and keeps them in its LossTrace under K_PIXEL_ROWS_VALUE.
     * @pre @p outputs holds one value of the extents given; anything else stops the process,
     *      naming @p objective.
     * @return The rows; the failure of the reshape if the builder refuses it.
     */
    [[nodiscard]] Graph::Traced emit_pixel_rows(const Graph::GraphBuilder& builder,
                                                const NN::ModelOutputs& outputs,
                                                const PixelExtents& extents,
                                                std::string_view objective);

    /**
     * @brief Emits the class of each pixel as the INT64 [N * H * W] value a step's metrics read.
     * @param trace The trace of the loss; its K_PIXEL_ROWS_VALUE is read when it holds one.
     * @pre @p outputs holds one value of the extents given; else the process stops.
     * @return The value under K_PIXEL_CLASSES_VALUE, or the failure of the emission.
     */
    [[nodiscard]] Result<NN::ModelOutputs> declare_pixel_classes(
        const Graph::GraphBuilder& builder, const NN::ModelOutputs& outputs,
        const Train::LossTrace& trace, const PixelExtents& extents, std::string_view objective);

    /**
     * @brief Returns the extents of the one [N, H, W, C] output of @p given.
     * @param context What to call the objective in a diagnostic.
     * @return InvalidDescription for a model that publishes another count of outputs, one of
     *         another rank or batch, one whose H and W are not those of a [H, W, channels]
     *         input, or for data of more classes than C.
     */
    [[nodiscard]] Result<PixelExtents> read_pixel_extents(const Train::ObjectiveContext& given,
                                                          std::string_view context);

    /**
     * @brief Reads K_IGNORE_INDEX_KEY of @p attributes, or returns the default.
     * @param own_keys Keys the caller reads itself, which this function allows.
     * @return Segment::K_DEFAULT_IGNORE_INDEX when the key is absent; InvalidDescription for
     *         a key in neither list, or for a value that is not a whole number an int32 holds.
     */
    [[nodiscard]] Result<std::int32_t> read_ignore_index(
        const Config::Value& attributes, std::string_view context,
        SushiRuntime::span<const std::string_view> own_keys = {});

} // namespace SushiAI::Vision::Training::Detail
