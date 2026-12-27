/**************************************************************************/
/* yolox_detection_loss.cpp                                               */
/**************************************************************************/
/*                          This file is part of:                         */
/*                                 SushiAI                                */
/*                 https://github.com/SushiSystems/SushiAI                */
/*                         https://sushisystems.io                        */
/**************************************************************************/
/* Copyright (c) 2026-present Mustafa Garip & Sushi Systems               */
/* Adapted from YOLOX 0.3.0, yolox/models/yolo_head.py:                   */
/* Copyright (c) Megvii Inc. All rights reserved.                         */
/* YOLOX is licensed under the Apache License, Version 2.0.               */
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
 * @brief Implements the loss graph of a YOLOX head.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/training/yolox_detection_loss.hpp>

#include <SushiAI/failure/check.hpp>
#include <SushiAI/train/dense_losses.hpp>
#include <SushiAI/vision/training/box_overlap_graph.hpp>

namespace SushiAI::Vision::Training
{
    namespace
    {
        using Graph::Traced;
        using Graph::ValueID;

        /** @brief Holds the epsilon of the union, as YOLOX's IOUloss has it. */
        constexpr double K_IOU_EPSILON = 1e-16;

        /** @brief Returns `a + b`, or @p b alone when @p a is K_NO_VALUE. */
        Traced accumulate_term(const Graph::GraphBuilder& builder, ValueID a, const Traced& b)
        {
            return a == Graph::K_NO_VALUE ? b : builder.add(a, b);
        }

        /** @brief Returns the corners of the predicted boxes of @p level, in cells. */
        BoxCorners predicted_corners(const Graph::GraphBuilder& builder,
                                     const YoloxLevelLossValues& level)
        {
            // A cell off the foreground reads zeros, so no exponential of it can overflow.
            const Traced boxes = builder.select(level.box_mask, level.boxes,
                                                builder.constant_like(level.boxes, 0.0));
            const Traced x = builder.add(builder.slice_channels(boxes, 0, 1),
                                         builder.slice_channels(level.grid, 0, 1));
            const Traced y = builder.add(builder.slice_channels(boxes, 1, 1),
                                         builder.slice_channels(level.grid, 1, 1));
            const Traced half_width =
                builder.scale(builder.exp(builder.slice_channels(boxes, 2, 1)), 0.5);
            const Traced half_height =
                builder.scale(builder.exp(builder.slice_channels(boxes, 3, 1)), 0.5);

            return BoxCorners{builder.sub(x, half_width), builder.sub(y, half_height),
                              builder.add(x, half_width), builder.add(y, half_height)};
        }

        /** @brief Returns the sum of (1 - IoU^2) * weight over the cells of @p level. */
        Traced box_sum(const Graph::GraphBuilder& builder, const Graph::Graph& graph,
                       const YoloxLevelLossValues& level)
        {
            const BoxOverlap overlap = emit_box_overlap(
                builder, predicted_corners(builder, level),
                split_box_corners(builder, level.box_targets), K_IOU_EPSILON);
            const Traced squared = builder.mul(overlap.iou, overlap.iou);
            const Traced miss = builder.sub(builder.constant_like(squared, 1.0), squared);

            return Train::emit_sum_of_elements(builder, graph,
                                               builder.mul(miss, level.box_weights));
        }

        /** @brief Returns the summed, weighted cross entropy of @p logits against @p targets. */
        Traced cross_entropy_sum(const Graph::GraphBuilder& builder, const Graph::Graph& graph,
                                 ValueID logits, ValueID targets, ValueID weights)
        {
            const Traced terms = Train::emit_logistic_terms(builder, graph, logits, targets);

            return Train::emit_sum_of_elements(builder, graph, builder.mul(terms, weights));
        }

        /** @brief Returns the sum of |box - target| * weight over the cells of @p level. */
        Traced l1_sum(const Graph::GraphBuilder& builder, const Graph::Graph& graph,
                      const YoloxLevelLossValues& level)
        {
            const Traced error = builder.abs(builder.sub(level.boxes, level.l1_targets));

            return Train::emit_sum_of_elements(builder, graph,
                                               builder.mul(error, level.l1_weights));
        }
    } // namespace

    Result<YoloxLossTermIDs> emit_yolox_detection_loss(const Graph::GraphBuilder& builder,
                                                       const Graph::Graph& graph,
                                                       const YoloxLossValues& values,
                                                       float box_gain) noexcept
    {
        SA_FATAL_IF(values.levels.empty() || values.foreground_count == Graph::K_NO_VALUE,
                    "The YOLOX loss reads at least one level and a foreground count");

        const bool with_l1 = values.l1_switch != Graph::K_NO_VALUE;
        ValueID box = Graph::K_NO_VALUE;
        ValueID objectness = Graph::K_NO_VALUE;
        ValueID classes = Graph::K_NO_VALUE;
        ValueID l1 = Graph::K_NO_VALUE;
        for (const YoloxLevelLossValues& level : values.levels)
        {
            SA_TRY_ASSIGN(box, accumulate_term(builder, box, box_sum(builder, graph, level)));
            const Traced level_objectness =
                cross_entropy_sum(builder, graph, level.objectness, level.objectness_targets,
                                  level.objectness_weights);
            SA_TRY_ASSIGN(objectness, accumulate_term(builder, objectness, level_objectness));
            const Traced level_classes = cross_entropy_sum(
                builder, graph, level.classes, level.class_targets, level.class_weights);
            SA_TRY_ASSIGN(classes, accumulate_term(builder, classes, level_classes));
            if (with_l1)
            {
                SA_TRY_ASSIGN(l1, accumulate_term(builder, l1, l1_sum(builder, graph, level)));
            }
        }

        YoloxLossTermIDs terms;
        SA_TRY_ASSIGN(terms.box, builder.div(box, values.foreground_count));
        SA_TRY_ASSIGN(terms.objectness, builder.div(objectness, values.foreground_count));
        SA_TRY_ASSIGN(terms.classes, builder.div(classes, values.foreground_count));
        SA_TRY_ASSIGN(terms.total,
                      builder.add(builder.add(builder.scale(terms.box, box_gain),
                                              terms.objectness),
                                  terms.classes));
        if (with_l1)
        {
            SA_TRY_ASSIGN(terms.l1, builder.mul(builder.div(l1, values.foreground_count),
                                                values.l1_switch));
            SA_TRY_ASSIGN(terms.total, builder.add(terms.total, terms.l1));
        }

        return terms;
    }

} // namespace SushiAI::Vision::Training
