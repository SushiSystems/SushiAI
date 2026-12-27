/**************************************************************************/
/* boxes.hpp                                                              */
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
 * @file boxes.hpp
 * @brief Declares the two box formats, their conversions and the box rules of the transforms.
 * @author Mustafa Garip
 */

#pragma once

#include <SushiAI/vision/imaging/image.hpp>

/** @brief Holds the host-side 8-bit image transforms of the detection data pipeline. */
namespace SushiAI::Vision::Imaging
{
    /**
     * @brief Holds a box as a label file states it: centre and extent as fractions of the image.
     *
     * A value of 1 is the full width for x_center and width, and the full height for
     * y_center and height.
     */
    struct NormalizedBox
    {
        /** @brief Holds the centre's x as a fraction of the image width. */
        float x_center = 0.0f;

        /** @brief Holds the centre's y as a fraction of the image height. */
        float y_center = 0.0f;

        /** @brief Holds the box width as a fraction of the image width. */
        float width = 0.0f;

        /** @brief Holds the box height as a fraction of the image height. */
        float height = 0.0f;
    };

    /**
     * @brief Holds a box as the transforms move it: two corners in pixels.
     *
     * Coordinates are continuous. Pixel (x, y) of an image is the point (x, y), the image
     * spans [0, width] by [0, height], and x1 <= x2 and y1 <= y2 hold for every box a
     * function of this module returns.
     */
    struct PixelBox
    {
        /** @brief Holds the left edge. */
        float x1 = 0.0f;

        /** @brief Holds the top edge. */
        float y1 = 0.0f;

        /** @brief Holds the right edge. */
        float x2 = 0.0f;

        /** @brief Holds the bottom edge. */
        float y2 = 0.0f;
    };

    /**
     * @brief Holds the thresholds that decide whether a warped box is still a label.
     *
     * The default area ratio is the one of an object without a polygon.
     */
    struct CandidateFilter
    {
        /** @brief Holds the side length, in pixels, that both sides must exceed. */
        float min_side = 2.0f;

        /** @brief Holds the fraction of its area before the clip that the box must exceed. */
        float min_area_ratio = 0.10f;
    };

    /** @brief Holds the area ratio of an object that has a polygon. */
    inline constexpr float K_POLYGON_MIN_AREA_RATIO = 0.01f;

    /** @brief Returns the default filter with min_area_ratio at K_POLYGON_MIN_AREA_RATIO. */
    [[nodiscard]] constexpr CandidateFilter make_polygon_filter() noexcept
    {
        CandidateFilter filter;
        filter.min_area_ratio = K_POLYGON_MIN_AREA_RATIO;
        return filter;
    }

    /**
     * @brief Converts a file box to pixel corners on an image of the given size.
     *
     * In float, in this order: x1 = (x_center - width / 2) * size.width and
     * x2 = (x_center + width / 2) * size.width; y1 and y2 likewise with the heights. Nothing
     * is clipped.
     */
    [[nodiscard]] PixelBox to_pixel_box(const NormalizedBox& box, ImageSize size) noexcept;

    /**
     * @brief Converts pixel corners to a file box on an image of the given size.
     *
     * In float, in this order: x_center = ((x1 + x2) / 2) / size.width and
     * width = (x2 - x1) / size.width; y_center and height likewise with size.height.
     */
    [[nodiscard]] NormalizedBox to_normalized_box(const PixelBox& box, ImageSize size) noexcept;

    /** @brief Multiplies x1 and x2 by scale_x and y1 and y2 by scale_y, in float. */
    [[nodiscard]] PixelBox scale_box(const PixelBox& box, float scale_x, float scale_y) noexcept;

    /** @brief Adds offset_x to x1 and x2 and offset_y to y1 and y2, in float. */
    [[nodiscard]] PixelBox translate_box(const PixelBox& box, float offset_x,
                                         float offset_y) noexcept;

    /** @brief Clamps x1 and x2 to [0, size.width] and y1 and y2 to [0, size.height]. */
    [[nodiscard]] PixelBox clip_box(const PixelBox& box, ImageSize size) noexcept;

    /** @brief Returns (x2 - x1) * (y2 - y1) in float. */
    [[nodiscard]] float box_area(const PixelBox& box) noexcept;

    /**
     * @brief Reports whether a warped and clipped box is still a label.
     *
     * All hold, in float: both sides of after exceed min_side, box_area(before) is above zero,
     * and box_area(after) exceeds min_area_ratio * box_area(before).
     * @param before The box after the warp and before the clip.
     * @param after The part of it the image shows.
     */
    [[nodiscard]] bool is_box_candidate(const PixelBox& before, const PixelBox& after,
                                        const CandidateFilter& filter) noexcept;
} // namespace SushiAI::Vision::Imaging
