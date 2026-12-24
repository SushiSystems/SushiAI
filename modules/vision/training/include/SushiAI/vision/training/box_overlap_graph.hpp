/**************************************************************************/
/* box_overlap_graph.hpp                                                  */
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
 * @file box_overlap_graph.hpp
 * @brief Declares the graph of the intersection over union of two box maps.
 * @author Mustafa Garip
 * @see modules/vision/training/README.md
 */

#pragma once

#include <SushiAI/graph/builder.hpp>

namespace SushiAI::Vision::Training
{
    /** @brief Holds the four `[B, H, W, 1]` corner columns of a box map. */
    struct BoxCorners
    {
        Graph::Traced x1; /**< Left edge. */
        Graph::Traced y1; /**< Top edge. */
        Graph::Traced x2; /**< Right edge. */
        Graph::Traced y2; /**< Bottom edge. */
    };

    /** @brief Holds the overlap of two box maps and the sides it was built from. */
    struct BoxOverlap
    {
        Graph::Traced width1;  /**< Width of the first boxes. */
        Graph::Traced height1; /**< Height of the first boxes, plus epsilon. */
        Graph::Traced width2;  /**< Width of the second boxes. */
        Graph::Traced height2; /**< Height of the second boxes, plus epsilon. */
        Graph::Traced iou;     /**< Intersection over the union plus epsilon. */
    };

    /** @brief Splits a `[B, H, W, 4]` x1 y1 x2 y2 value into its corner columns. */
    [[nodiscard]] BoxCorners split_box_corners(const Graph::GraphBuilder& builder,
                                               const Graph::Traced& box) noexcept;

    /**
     * @brief Emits the IoU of @p first against @p second, adding @p epsilon to each height and
     *        to the union; a gradient is zero at an exactly closed intersection.
     * @pre Every box of both has a positive height, so no division reads a zero.
     */
    [[nodiscard]] BoxOverlap emit_box_overlap(const Graph::GraphBuilder& builder,
                                              const BoxCorners& first, const BoxCorners& second,
                                              double epsilon) noexcept;

} // namespace SushiAI::Vision::Training
