/**************************************************************************/
/* visible_object.hpp                                                     */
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
 * @file visible_object.hpp
 * @brief Declares the step that ends every warp of a label: the clip, the new box, the filter.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>

#include <SushiAI/vision/imaging/boxes.hpp>
#include <SushiAI/vision/imaging/image.hpp>
#include <SushiAI/vision/imaging/label_set.hpp>
#include <SushiAI/vision/imaging/polygon.hpp>

/** @brief Holds the units of the imaging module that no caller names. */
namespace SushiAI::Vision::Imaging::Detail
{
    /** @brief Holds one object after a warp and before the clip to the output. */
    struct WarpedObject
    {
        std::int32_t class_id = 0; /**< The class. */
        PixelBox reference{};      /**< The source box at the output's scale. */
        PixelBox box{};            /**< The bounds of the warped box; unread beside polygons. */
        Outline outline;           /**< The warped polygons; no part for an object without one. */
    };

    /** @brief Holds the output a warp fills and what an object must pass to stay a label. */
    struct OutputFrame
    {
        ImageSize size{};             /**< The size of the output. */
        CandidateFilter box_filter{}; /**< For an object without a polygon. */
        CandidateFilter polygon_filter = make_polygon_filter(); /**< For an object with one. */
    };

    /**
     * @brief Appends the part of an object the output shows, when its filter keeps it.
     *
     * An object with polygons is clipped by clip_outline and takes the bounds of what is left as
     * its box; one without has its box clipped by clip_box. The filter holds either against the
     * reference.
     */
    void add_visible_object(Labels& labels, const WarpedObject& object, const OutputFrame& output);
} // namespace SushiAI::Vision::Imaging::Detail
