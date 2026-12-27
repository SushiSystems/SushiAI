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
#include <string_view>

#include <SushiRuntime/core/span.hpp>

#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/failure/check.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/train/dense_losses.hpp>
#include <SushiAI/vision/training/box_overlap_graph.hpp>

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

        /** @brief Holds the element type and the grid every value of one level shares. */
        struct LevelFrame
        {
            Shape shape; /**< The shape of the box port. */
            DType dtype; /**< The element type of the box port. */
        };

        /** @brief Stops the process unless @p id is a value of @p expected and @p dtype. */
        void require(const Graph::Graph& graph, ValueID id, const Shape& expected, DType dtype,
                     std::string_view what)
        {
            SA_FATAL_IF(id == Graph::K_NO_VALUE, "The YOLOX loss is missing {}", what);
            const Graph::Value& held = graph.value(id);
            SA_FATAL_IF(held.shape != expected || held.dtype != dtype,
                        "The YOLOX loss reads {} as {} {}; got {} {}", what, dtype_name(dtype),
                        expected.to_string(), dtype_name(held.dtype), held.shape.to_string());
        }

        /** @brief Returns the shape and the type of a level's box port, which has rank 4. */
        LevelFrame frame_of(const Graph::Graph& graph, const YoloxLevelLossValues& level)
        {
            SA_FATAL_IF(level.boxes == Graph::K_NO_VALUE, "The YOLOX loss has no box port");
            const Graph::Value& boxes = graph.value(level.boxes);
            SA_FATAL_IF(boxes.shape.rank() != K_RANK, "The box port is {}; the loss reads rank 4",
                        boxes.shape.to_string());
            return LevelFrame{boxes.shape, boxes.dtype};
        }

        /** @brief Stops the process unless every value of @p level has its shape and type. */
        void require_level(const Graph::Graph& graph, const YoloxLevelLossValues& level,
                           DType dtype, bool has_l1)
        {
            const Shape shape = frame_of(graph, level).shape;
            SA_FATAL_IF(level.classes == Graph::K_NO_VALUE, "The YOLOX loss has no class port");
            SA_FATAL_IF(graph.value(level.classes).shape.rank() != K_RANK,
                        "The class port is {}; the loss reads rank 4",
                        graph.value(level.classes).shape.to_string());
            const std::int64_t classes = graph.value(level.classes).shape[3];

            const auto check = [&](ValueID id, std::int64_t channels, std::string_view what)
            {
                require(graph, id, Shape{shape[0], shape[1], shape[2], channels}, dtype, what);
            };

            check(level.boxes, K_BOX_VALUES, "the box port");
            check(level.objectness, 1, "the objectness port");
            check(level.classes, classes, "the class port");
            check(level.grid, K_PAIR, "the grid");
            check(level.box_mask, K_BOX_VALUES, "the box mask");
            check(level.box_targets, K_BOX_VALUES, "the box targets");
            check(level.box_weights, 1, "the box weights");
            check(level.objectness_targets, 1, "the objectness targets");
            check(level.objectness_weights, 1, "the objectness weights");
            check(level.class_targets, classes, "the class targets");
            check(level.class_weights, classes, "the class weights");
            if (has_l1)
            {
                check(level.l1_targets, K_BOX_VALUES, "the L1 targets");
                check(level.l1_weights, K_BOX_VALUES, "the L1 weights");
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
        const DType dtype = frame_of(graph, values.levels.front()).dtype;
        require(graph, values.foreground_count, Shape{1}, dtype, "the foreground count");
        if (has_l1)
            require(graph, values.l1_switch, Shape{1}, dtype, "the L1 switch");
        for (const YoloxLevelLossValues& level : values.levels)
            require_level(graph, level, dtype, has_l1);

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
