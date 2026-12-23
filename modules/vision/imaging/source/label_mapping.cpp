/**************************************************************************/
/* label_mapping.cpp                                                      */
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
 * @file label_mapping.cpp
 * @brief Implements the Sutherland-Hodgman clip of a polygon and the bounds of an outline.
 * @author Mustafa Garip
 */

#include "label_mapping.hpp"

namespace SushiAI::Vision::Imaging::Detail
{
    namespace
    {
        /** @brief Cuts a polygon by one half plane: inside(point) keeps, cross() meets it. */
        template <typename Inside, typename Cross>
        void clip_side(Polygon& polygon, Inside&& inside, Cross&& cross)
        {
            Polygon output;
            output.reserve(polygon.size() + 4);

            for (std::size_t i = 0; i < polygon.size(); ++i)
            {
                const Point& current = polygon[i];
                const Point& previous = polygon[(i + polygon.size() - 1) % polygon.size()];
                const bool current_in = inside(current);
                const bool previous_in = inside(previous);

                if (current_in != previous_in)
                    output.push_back(cross(previous, current));
                if (current_in)
                    output.push_back(current);
            }

            polygon = std::move(output);
        }

        /** @brief Returns where the segment a to b crosses the vertical line x. */
        [[nodiscard]] Point at_x(const Point& a, const Point& b, float x) noexcept
        {
            return Point{x, a.y + (b.y - a.y) * ((x - a.x) / (b.x - a.x))};
        }

        /** @brief Returns where the segment a to b crosses the horizontal line y. */
        [[nodiscard]] Point at_y(const Point& a, const Point& b, float y) noexcept
        {
            return Point{a.x + (b.x - a.x) * ((y - a.y) / (b.y - a.y)), y};
        }
    } // namespace

    void clip_polygon_to(Polygon& polygon, ImageSize size) noexcept
    {
        const auto width = static_cast<float>(size.width);
        const auto height = static_cast<float>(size.height);

        clip_side(polygon, [](const Point& p) { return p.x >= 0.0f; },
                  [](const Point& a, const Point& b) { return at_x(a, b, 0.0f); });
        clip_side(polygon, [width](const Point& p) { return p.x <= width; },
                  [width](const Point& a, const Point& b) { return at_x(a, b, width); });
        clip_side(polygon, [](const Point& p) { return p.y >= 0.0f; },
                  [](const Point& a, const Point& b) { return at_y(a, b, 0.0f); });
        clip_side(polygon, [height](const Point& p) { return p.y <= height; },
                  [height](const Point& a, const Point& b) { return at_y(a, b, height); });
    }

    PixelBox bounds_of(const Outline& outline) noexcept
    {
        bool is_first = true;
        PixelBox box{};

        for (const Polygon& polygon : outline)
        {
            for (const Point& point : polygon)
            {
                if (is_first)
                {
                    box = PixelBox{point.x, point.y, point.x, point.y};
                    is_first = false;
                    continue;
                }

                box.x1 = std::min(box.x1, point.x);
                box.y1 = std::min(box.y1, point.y);
                box.x2 = std::max(box.x2, point.x);
                box.y2 = std::max(box.y2, point.y);
            }
        }

        return box;
    }
} // namespace SushiAI::Vision::Imaging::Detail
