/**************************************************************************/
/* visible_object.cpp                                                     */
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
 * @file visible_object.cpp
 * @brief Implements the clip, the new box and the filter of a warped object.
 * @author Mustafa Garip
 */

#include "visible_object.hpp"

#include <utility>

#include "outline_bounds.hpp"

namespace SushiAI::Vision::Imaging::Detail
{
    void add_visible_object(Labels& labels, const WarpedObject& object, const OutputFrame& output)
    {
        const bool has_polygon = !object.outline.empty();
        Outline visible = clip_outline(object.outline, output.size);
        const PixelBox box =
            has_polygon ? bounds_of(visible) : clip_box(object.box, output.size);

        if (is_box_candidate(object.reference, box,
                             has_polygon ? output.polygon_filter : output.box_filter))
            labels.add(object.class_id, box, std::move(visible));
    }
} // namespace SushiAI::Vision::Imaging::Detail
