/**************************************************************************/
/* yolox_detection_loss.cpp                                               */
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
 * @file yolox_detection_loss.cpp
 * @brief Implements the loss graph of a YOLOX head over the targets the host assigned.
 * @author Mustafa Garip
 * @see modules/vision/training/README.md
 */

#include <SushiAI/vision/training/yolox_detection_loss.hpp>

#include <array>
#include <cstdint>

#include <SushiRuntime/core/span.hpp>

#include <SushiAI/failure/check.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/train/dense_losses.hpp>
#include <SushiAI/vision/training/box_overlap_graph.hpp>

#include "loss_operands.hpp"

namespace SushiAI::Vision::Training
{
    namespace
    {
        using Graph::GraphBuilder;
        using Graph::Traced;
        using Graph::ValueID;

        /** @brief Holds the rank of an NHWC port or leaf. */
        constexpr std::int32_t K_RANK = 4;

        /** @brief Holds the values of a box. */
        constexpr std::int64_t K_BOX_VALUES = 4;

        /** @brief Holds the values of a grid position, of a box centre and of a box size. */
        constexpr std::int64_t K_PAIR = 2;

        /** @brief Holds what keeps the IoU of two boxes without area from dividing by zero. */
        constexpr double K_EPSILON = 1e-12;

        /** @brief Stops the process unless every value of @p level has its shape and type. */
        void require_level(const Detail::LossOperands& operands, const YoloxLevelLossValues& level,
                           bool has_l1)
        {
            const Shape port = operands.shape_of(level.boxes, K_RANK, "box port");
            const std::int64_t classes = operands.shape_of(level.classes, K_RANK, "class port")[3];

            operands.require_map(level.boxes, port, K_BOX_VALUES, "box port");
            operands.require_map(level.objectness, port, 1, "objectness port");
            operands.require_map(level.classes, port, classes, "class port");
            operands.require_map(level.grid, port, K_PAIR, "grid");
            operands.require_map(level.box_mask, port, K_BOX_VALUES, "box mask");
            operands.require_map(level.box_targets, port, K_BOX_VALUES, "box targets");
            operands.require_map(level.box_weights, port, 1, "box weights");
            operands.require_map(level.objectness_targets, port, 1, "objectness targets");
            operands.require_map(level.objectness_weights, port, 1, "objectness weights");
            operands.require_map(level.class_targets, port, classes, "class targets");
            operands.require_map(level.class_weights, port, classes, "class weights");
            if (has_l1)
            {
                operands.require_map(level.l1_targets, port, K_BOX_VALUES, "L1 targets");
                operands.require_map(level.l1_weights, port, K_BOX_VALUES, "L1 weights");
            }
        }

        /** @brief Returns the `[B, H, W, 4]` corners in cells of the boxes a port codes. */
        Traced decode_corners(const GraphBuilder& builder, ValueID boxes, ValueID grid)
        {
            const Traced centre = builder.add(grid, builder.slice_channels(boxes, 0, K_PAIR));
            const Traced half =
                builder.scale(builder.exp(builder.slice_channels(boxes, K_PAIR, K_PAIR)), 0.5);
            SA_TRY_ASSIGN(const ValueID low, builder.sub(centre, half));
            SA_TRY_ASSIGN(const ValueID high, builder.add(centre, half));
            const std::array<ValueID, 2> corners = {low, high};
            return builder.concat_channels(
                SushiRuntime::span<const ValueID>(corners.data(), corners.size()));
        }

        /** @brief Returns `1 - IoU^2` of every cell; 0 on a cell the mask leaves out. */
        Traced emit_box_terms(const GraphBuilder& builder, const YoloxLevelLossValues& level)
        {
            // An unmatched cell compares its target with itself, so no gradient reaches its port.
            const Traced predicted =
                builder.select(level.box_mask, decode_corners(builder, level.boxes, level.grid),
                               level.box_targets);
            const Traced iou = emit_box_overlap(builder, split_box_corners(builder, predicted),
                                                split_box_corners(builder, level.box_targets),
                                                K_EPSILON)
                                   .iou;
            return builder.sub(builder.constant_like(iou, 1.0), builder.mul(iou, iou));
        }

        /** @brief Returns the sum of @p terms times @p weights, added to @p sum when it is one. */
        Traced add_weighted(const GraphBuilder& builder, const Graph::Graph& graph, ValueID sum,
                            const Traced& terms, ValueID weights)
        {
            const Traced weighted =
                Train::emit_sum_of_elements(builder, graph, builder.mul(terms, weights));
            return sum == Graph::K_NO_VALUE ? weighted : builder.add(sum, weighted);
        }
    } // namespace

    Result<YoloxLossTermIDs> emit_yolox_detection_loss(const Graph::GraphBuilder& builder,
                                                       const Graph::Graph& graph,
                                                       const YoloxLossValues& values,
                                                       float box_gain) noexcept
    {
        SA_FATAL_IF(values.levels.empty(), "The YOLOX loss reads at least one level");
        const bool has_l1 = values.l1_switch != Graph::K_NO_VALUE;
        const Detail::LossOperands operands(graph, "YOLOX loss", values.levels.front().boxes);
        operands.require(values.foreground_count, Shape{1}, "foreground count");
        if (has_l1)
            operands.require(values.l1_switch, Shape{1}, "L1 switch");
        for (const YoloxLevelLossValues& level : values.levels)
            require_level(operands, level, has_l1);

        YoloxLossTermIDs sums;
        for (const YoloxLevelLossValues& level : values.levels)
        {
            SA_TRY_ASSIGN(sums.box, add_weighted(builder, graph, sums.box,
                                                 emit_box_terms(builder, level),
                                                 level.box_weights));
            SA_TRY_ASSIGN(sums.objectness,
                          add_weighted(builder, graph, sums.objectness,
                                       Train::emit_logistic_terms(builder, graph, level.objectness,
                                                                  level.objectness_targets),
                                       level.objectness_weights));
            SA_TRY_ASSIGN(sums.classes,
                          add_weighted(builder, graph, sums.classes,
                                       Train::emit_logistic_terms(builder, graph, level.classes,
                                                                  level.class_targets),
                                       level.class_weights));
            if (has_l1)
            {
                SA_TRY_ASSIGN(sums.l1,
                              add_weighted(builder, graph, sums.l1,
                                           builder.abs(builder.sub(level.boxes, level.l1_targets)),
                                           level.l1_weights));
            }
        }

        YoloxLossTermIDs terms;
        SA_TRY_ASSIGN(terms.box, builder.div(sums.box, values.foreground_count));
        SA_TRY_ASSIGN(terms.objectness, builder.div(sums.objectness, values.foreground_count));
        SA_TRY_ASSIGN(terms.classes, builder.div(sums.classes, values.foreground_count));

        Traced total = builder.scale(terms.box, box_gain);
        total = builder.add(total, terms.objectness);
        total = builder.add(total, terms.classes);
        if (has_l1)
        {
            SA_TRY_ASSIGN(terms.l1, builder.mul(builder.div(sums.l1, values.foreground_count),
                                                values.l1_switch));
            total = builder.add(total, terms.l1);
        }
        SA_TRY_ASSIGN(terms.total, total);

        return terms;
    }

} // namespace SushiAI::Vision::Training
