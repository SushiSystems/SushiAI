/**************************************************************************/
/* box_overlap_graph.cpp                                                  */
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
 * @file box_overlap_graph.cpp
 * @brief Implements the graph of the intersection over union of two box maps.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/training/box_overlap_graph.hpp>

namespace SushiAI::Vision::Training
{
    namespace
    {
        using Graph::Traced;

        /** @brief Returns `max(0, x)` with no gradient at exactly 0, as torch's clamp_(0). */
        Traced clamp_at_zero(const Graph::GraphBuilder& builder, const Traced& x)
        {
            return builder.maximum(builder.constant_like(x, 0.0), x);
        }

        /** @brief Returns `high - low + epsilon`. */
        Traced padded_extent(const Graph::GraphBuilder& builder, const Traced& high,
                             const Traced& low, double epsilon)
        {
            const Traced extent = builder.sub(high, low);
            return builder.add(extent, builder.constant_like(extent, epsilon));
        }
    } // namespace

    BoxCorners split_box_corners(const Graph::GraphBuilder& builder, const Traced& box) noexcept
    {
        return BoxCorners{builder.slice_channels(box, 0, 1), builder.slice_channels(box, 1, 1),
                          builder.slice_channels(box, 2, 1), builder.slice_channels(box, 3, 1)};
    }

    BoxOverlap emit_box_overlap(const Graph::GraphBuilder& builder, const BoxCorners& first,
                                const BoxCorners& second, double epsilon) noexcept
    {
        const Traced width1 = builder.sub(first.x2, first.x1);
        const Traced height1 = padded_extent(builder, first.y2, first.y1, epsilon);
        const Traced width2 = builder.sub(second.x2, second.x1);
        const Traced height2 = padded_extent(builder, second.y2, second.y1, epsilon);

        const Traced inter_w = clamp_at_zero(
            builder, builder.sub(builder.minimum(first.x2, second.x2),
                                 builder.maximum(first.x1, second.x1)));
        const Traced inter_h = clamp_at_zero(
            builder, builder.sub(builder.minimum(first.y2, second.y2),
                                 builder.maximum(first.y1, second.y1)));
        const Traced inter = builder.mul(inter_w, inter_h);
        const Traced area = builder.add(builder.mul(width1, height1),
                                        builder.mul(width2, height2));
        const Traced apart = builder.sub(area, inter);
        const Traced union_area = builder.add(apart, builder.constant_like(apart, epsilon));

        return BoxOverlap{width1, height1, width2, height2, builder.div(inter, union_area)};
    }

} // namespace SushiAI::Vision::Training
