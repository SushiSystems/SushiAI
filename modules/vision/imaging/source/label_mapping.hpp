/**************************************************************************/
/* label_mapping.hpp                                                      */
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
 * @file label_mapping.hpp
 * @brief Declares how labels follow a point map: warped vertices, clipped to the output.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>

#include <SushiAI/vision/imaging/boxes.hpp>
#include <SushiAI/vision/imaging/image.hpp>
#include <SushiAI/vision/imaging/label_set.hpp>
#include <SushiAI/vision/imaging/polygon.hpp>

#include "outline_bounds.hpp"
#include "visible_object.hpp"

namespace SushiAI::Vision::Imaging::Detail
{
    /** @brief Holds the size a map gives one source pixel. */
    struct MapScale
    {
        float x = 1.0f; /**< The width. */
        float y = 1.0f; /**< The height. */
    };

    /** @brief Returns the frame of an exact remap, which drops only objects of no area. */
    [[nodiscard]] inline OutputFrame exact_frame(ImageSize size) noexcept
    {
        const CandidateFilter keep{0.0f, 0.0f};
        return OutputFrame{size, keep, keep};
    }

    /** @brief Returns the corners of a box and the middle of each side, in order around it. */
    [[nodiscard]] inline Polygon trace_box(const PixelBox& box)
    {
        const float middle_x = 0.5f * (box.x1 + box.x2);
        const float middle_y = 0.5f * (box.y1 + box.y2);
        return Polygon{Point{box.x1, box.y1}, Point{middle_x, box.y1}, Point{box.x2, box.y1},
                       Point{box.x2, middle_y}, Point{box.x2, box.y2}, Point{middle_x, box.y2},
                       Point{box.x1, box.y2}, Point{box.x1, middle_y}};
    }

    /**
     * @brief Moves every object through @p map and keeps what add_visible_object() keeps of it.
     *
     * An object with polygons moves by its vertices, one without by the points of trace_box().
     * @tparam Map Callable as Point(Point).
     * @param scale The scale at which the filters read the area of a source box.
     */
    template <typename Map>
    [[nodiscard]] Labels map_labels(const Labels& labels, Map&& map, const OutputFrame& frame,
                                    MapScale scale = {})
    {
        const auto to_mapped = [&map](Polygon polygon)
        {
            for (Point& point : polygon)
                point = map(point);

            return polygon;
        };

        Labels kept;
        kept.reserve(labels.size());

        for (std::size_t i = 0; i < labels.size(); ++i)
        {
            const PixelBox& box = labels.boxes()[i];
            WarpedObject object;
            object.class_id = labels.classes()[i];
            object.reference = scale_box(box, scale.x, scale.y);
            for (const Polygon& part : labels.outlines()[i])
                object.outline.push_back(to_mapped(part));
            if (object.outline.empty())
                object.box = bounds_of(to_mapped(trace_box(box)));

            add_visible_object(kept, object, frame);
        }

        return kept;
    }
} // namespace SushiAI::Vision::Imaging::Detail
