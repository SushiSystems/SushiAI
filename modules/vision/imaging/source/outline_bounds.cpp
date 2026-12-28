/**************************************************************************/
/* outline_bounds.cpp                                                     */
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
 * @file outline_bounds.cpp
 * @brief Implements the box around the vertices of a polygon or of an outline.
 * @author Mustafa Garip
 */

#include "outline_bounds.hpp"

#include <algorithm>

namespace SushiAI::Vision::Imaging::Detail
{
    namespace
    {
        /** @brief Grows a box over the vertices of a polygon; the first vertex of all starts it. */
        void widen(PixelBox& box, bool& has_vertex, const Polygon& polygon) noexcept
        {
            for (const Point& point : polygon)
            {
                if (!has_vertex)
                    box = PixelBox{point.x, point.y, point.x, point.y};

                has_vertex = true;
                box.x1 = std::min(box.x1, point.x);
                box.y1 = std::min(box.y1, point.y);
                box.x2 = std::max(box.x2, point.x);
                box.y2 = std::max(box.y2, point.y);
            }
        }
    } // namespace

    PixelBox bounds_of(const Polygon& polygon) noexcept
    {
        PixelBox box;
        bool has_vertex = false;
        widen(box, has_vertex, polygon);
        return box;
    }

    PixelBox bounds_of(const Outline& outline) noexcept
    {
        PixelBox box;
        bool has_vertex = false;
        for (const Polygon& part : outline)
            widen(box, has_vertex, part);

        return box;
    }
} // namespace SushiAI::Vision::Imaging::Detail
