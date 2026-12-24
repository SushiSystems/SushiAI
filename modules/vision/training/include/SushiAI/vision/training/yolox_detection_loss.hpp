/**************************************************************************/
/* yolox_detection_loss.hpp                                               */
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
 * @file yolox_detection_loss.hpp
 * @brief Declares the loss graph of a YOLOX head over the targets the host assigned.
 * @author Mustafa Garip
 * @see modules/vision/training/README.md
 */

#pragma once

#include <vector>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/graph/ir.hpp>

namespace SushiAI::Vision::Training
{
    /**
     * @brief Holds the ports and the leaves of one level, each `[B, H, W, channels]`.
     *
     * Box values are in cells of the level: a predicted box has the centre (grid + offset)
     * and the size exp(log size), and every target is in the same units.
     */
    struct YoloxLevelLossValues
    {
        Graph::ValueID boxes = Graph::K_NO_VALUE;      /**< 4: offsets, log sizes. */
        Graph::ValueID objectness = Graph::K_NO_VALUE; /**< 1 logit. */
        Graph::ValueID classes = Graph::K_NO_VALUE;    /**< C logits. */

        Graph::ValueID grid = Graph::K_NO_VALUE;               /**< 2: column, row. */
        Graph::ValueID box_mask = Graph::K_NO_VALUE;           /**< 4. */
        Graph::ValueID box_targets = Graph::K_NO_VALUE;        /**< 4: corners. */
        Graph::ValueID box_weights = Graph::K_NO_VALUE;        /**< 1. */
        Graph::ValueID objectness_targets = Graph::K_NO_VALUE; /**< 1. */
        Graph::ValueID objectness_weights = Graph::K_NO_VALUE; /**< 1. */
        Graph::ValueID class_targets = Graph::K_NO_VALUE;      /**< C. */
        Graph::ValueID class_weights = Graph::K_NO_VALUE;      /**< C. */
        Graph::ValueID l1_targets = Graph::K_NO_VALUE;         /**< 4; read with L1 only. */
        Graph::ValueID l1_weights = Graph::K_NO_VALUE;         /**< 4; read with L1 only. */
    };

    /** @brief Holds every value the YOLOX loss reads. */
    struct YoloxLossValues
    {
        std::vector<YoloxLevelLossValues> levels;            /**< Finest first. */
        Graph::ValueID foreground_count = Graph::K_NO_VALUE; /**< `[1]`, at least 1. */

        /** @brief Holds the `[1]` factor of the L1 term, 0 or 1; K_NO_VALUE emits no L1. */
        Graph::ValueID l1_switch = Graph::K_NO_VALUE;
    };

    /** @brief Holds the ids of the loss and its terms, each `[1]`. */
    struct YoloxLossTermIDs
    {
        Graph::ValueID total = Graph::K_NO_VALUE;      /**< The loss. */
        Graph::ValueID box = Graph::K_NO_VALUE;        /**< Before its gain. */
        Graph::ValueID objectness = Graph::K_NO_VALUE; /**< Objectness cross entropy. */
        Graph::ValueID classes = Graph::K_NO_VALUE;    /**< Class cross entropy. */
        Graph::ValueID l1 = Graph::K_NO_VALUE;         /**< L1 times its switch; none without. */
    };

    /**
     * @brief Emits box_gain * sum(1 - IoU^2) + objectness + class cross entropy + L1, each sum
     *        over its weighted cells and divided by the foreground count, as YOLOX 0.3.0 does.
     * @pre Every value @p values names is of its level's shape; the foreground box targets have
     *      a positive height.
     * @return The ids, or the failure of an emission the builder refuses.
     */
    [[nodiscard]] Result<YoloxLossTermIDs> emit_yolox_detection_loss(
        const Graph::GraphBuilder& builder, const Graph::Graph& graph,
        const YoloxLossValues& values, float box_gain) noexcept;

} // namespace SushiAI::Vision::Training
