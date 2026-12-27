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
 * @brief Implements the bounds of an outline.
 * @author Mustafa Garip
 */

#include "label_mapping.hpp"

namespace SushiAI::Vision::Imaging::Detail
{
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
