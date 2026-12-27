/**************************************************************************/
/* polygon.hpp                                                            */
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
 * @file polygon.hpp
 * @brief Declares the outline a label may carry beside its box, and the rules that move it.
 * @author Mustafa Garip
 */

#pragma once

#include <vector>

#include <SushiAI/vision/imaging/boxes.hpp>
#include <SushiAI/vision/imaging/image.hpp>

/** @brief Holds the host-side 8-bit image transforms of the detection data pipeline. */
namespace SushiAI::Vision::Imaging
{
    /** @brief Holds one vertex, in fractions of the image or in pixels as its owner states. */
    struct Point
    {
        /** @brief Holds the horizontal coordinate. */
        float x = 0.0f;

        /** @brief Holds the vertical coordinate. */
        float y = 0.0f;
    };

    /**
     * @brief Names the outline of one object: its vertices in order, closed implicitly.
     *
     * The last vertex joins the first. A polygon of no vertex means the object has none.
     */
    using Polygon = std::vector<Point>;

    /**
     * @brief Names the outline of one object: its polygons, one per part.
     *
     * An object whose region falls in several pieces holds one polygon per piece. An outline of
     * no polygon means the object has none; no part is empty.
     */
    using Outline = std::vector<Polygon>;

    /**
     * @brief Moves every vertex: x becomes x * scale_x + offset_x, y likewise, in float.
     *
     * The multiply is made first. Every transform of the module moves a polygon through
     * this function, with the numbers it uses for a box edge.
     */
    void map_polygon(Polygon& polygon, float scale_x, float scale_y, float offset_x,
                     float offset_y) noexcept;

    /** @brief Applies map_polygon to every part of @p outline. */
    void map_outline(Outline& outline, float scale_x, float scale_y, float offset_x,
                     float offset_y) noexcept;

    /**
     * @brief Returns the part of a polygon inside [0, size.width] by [0, size.height].
     *
     * The clip of Sutherland and Hodgman against x >= 0, x <= width, y >= 0 and y <= height, in
     * that order. A vertex on the border is inside, and a crossing lies on the border exactly.
     * @return The clipped polygon; no vertex when fewer than three are left.
     */
    [[nodiscard]] Polygon clip_polygon(const Polygon& polygon, ImageSize size) noexcept;

    /** @brief Applies clip_polygon to every part of @p outline and drops the parts it empties. */
    [[nodiscard]] Outline clip_outline(const Outline& outline, ImageSize size) noexcept;

    /**
     * @brief Splits every edge, the closing one included, into the fewest equal pieces.
     *
     * Every vertex stays, in order; the points that split an edge lie between its two ends.
     * @param longest_edge The largest length of a piece, finite and above zero; otherwise fatal.
     */
    [[nodiscard]] Polygon subdivide_polygon(const Polygon& polygon, float longest_edge) noexcept;

    /**
     * @brief Returns the box around the part of a polygon an image shows.
     *
     * The bounds of clip_polygon; four zeros when nothing is left.
     */
    [[nodiscard]] PixelBox visible_polygon_box(const Polygon& polygon, ImageSize size) noexcept;

    /**
     * @brief Returns the box around the part of an outline an image shows.
     *
     * The bounds of every part of clip_outline together; four zeros when no part is left.
     */
    [[nodiscard]] PixelBox visible_outline_box(const Outline& outline, ImageSize size) noexcept;
} // namespace SushiAI::Vision::Imaging
