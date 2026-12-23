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

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>
#include <utility>

#include <SushiAI/vision/imaging/boxes.hpp>
#include <SushiAI/vision/imaging/image.hpp>
#include <SushiAI/vision/imaging/label_set.hpp>
#include <SushiAI/vision/imaging/polygon.hpp>

namespace SushiAI::Vision::Imaging::Detail
{
    /** @brief Holds what decides whether a mapped object is kept. */
    struct MappedFilter
    {
        float scale_x = 1.0f;           /**< Width the map gives one source pixel. */
        float scale_y = 1.0f;           /**< Height the map gives one source pixel. */
        CandidateFilter box{};          /**< For an object without polygon. */
        CandidateFilter polygon = make_polygon_filter(); /**< For an object with one. */
    };

    /** @brief Returns the filter of an exact remap, which drops only objects of no area. */
    [[nodiscard]] inline MappedFilter exact_remap_filter() noexcept
    {
        const CandidateFilter keep{0.0f, std::numeric_limits<float>::max(), 0.0f, 1e-16f};
        MappedFilter filter;
        filter.box = keep;
        filter.polygon = keep;
        return filter;
    }

    /** @brief Cuts a polygon to the rectangle [0, width] by [0, height] (Sutherland-Hodgman). */
    void clip_polygon_to(Polygon& polygon, ImageSize size) noexcept;

    /** @brief Returns the box around every vertex of an outline; four zeros for none. */
    [[nodiscard]] PixelBox bounds_of(const Outline& outline) noexcept;

    /**
     * @brief Moves every object through @p map, clips it to @p output and filters it.
     *
     * An object with polygons takes its box from the mapped, clipped polygons; one without
     * takes it from its mapped corners and edge midpoints. An object the filter refuses, or
     * that leaves the output, is dropped.
     * @tparam Map Callable as Point(Point).
     */
    template <typename Map>
    [[nodiscard]] Labels map_labels(const Labels& labels, Map&& map, ImageSize output,
                                    const MappedFilter& filter)
    {
        Labels kept;
        kept.reserve(labels.size());

        for (std::size_t i = 0; i < labels.size(); ++i)
        {
            const PixelBox& box = labels.boxes()[i];
            const Outline& outline = labels.outlines()[i];
            Outline mapped;
            PixelBox result{};

            if (!outline.empty())
            {
                for (const Polygon& polygon : outline)
                {
                    Polygon moved;
                    moved.reserve(polygon.size());
                    for (const Point& point : polygon)
                        moved.push_back(map(point));

                    clip_polygon_to(moved, output);
                    if (!moved.empty())
                        mapped.push_back(std::move(moved));
                }
                result = bounds_of(mapped);
            }
            else
            {
                const float middle_x = 0.5f * (box.x1 + box.x2);
                const float middle_y = 0.5f * (box.y1 + box.y2);
                const std::array<Point, 8> edge = {
                    Point{box.x1, box.y1}, Point{middle_x, box.y1}, Point{box.x2, box.y1},
                    Point{box.x2, middle_y}, Point{box.x2, box.y2}, Point{middle_x, box.y2},
                    Point{box.x1, box.y2}, Point{box.x1, middle_y}};

                const Point first = map(edge[0]);
                PixelBox bounds{first.x, first.y, first.x, first.y};
                for (std::size_t k = 1; k < edge.size(); ++k)
                {
                    const Point point = map(edge[k]);
                    bounds.x1 = std::min(bounds.x1, point.x);
                    bounds.y1 = std::min(bounds.y1, point.y);
                    bounds.x2 = std::max(bounds.x2, point.x);
                    bounds.y2 = std::max(bounds.y2, point.y);
                }
                result = clip_box(bounds, output);
            }

            const CandidateFilter& candidate = outline.empty() ? filter.box : filter.polygon;
            if (!is_box_candidate(scale_box(box, filter.scale_x, filter.scale_y), result,
                                  candidate))
                continue;

            kept.add(labels.classes()[i], result, std::move(mapped));
        }

        return kept;
    }
} // namespace SushiAI::Vision::Imaging::Detail
